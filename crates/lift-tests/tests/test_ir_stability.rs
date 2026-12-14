//! Regression cases found while checking whether the IR can safely cross
//! frontend, optimization and export boundaries.
use lift_ast::{IrBuilder, Lexer, Parser};
use lift_core::attributes::{Attribute, Attributes};
use lift_core::location::Location;
use lift_core::pass::{AnalysisCache, Pass, PassManager, PassResult};
use lift_core::{verifier, Context};

fn build_into(ctx: &mut Context, source: &str) -> Result<(), String> {
    let mut lexer = Lexer::new(source);
    let tokens = lexer.tokenize().to_vec();
    if !lexer.errors().is_empty() {
        return Err(format!("{:?}", lexer.errors()));
    }
    let program = Parser::new(tokens).parse().map_err(|e| format!("{e:?}"))?;
    IrBuilder::new().build_program(ctx, &program)
}

fn parsed(source: &str) -> Context {
    let mut ctx = Context::new();
    build_into(&mut ctx, source).unwrap();
    ctx
}

#[test]
fn function_without_a_terminator_is_rejected() {
    let ctx = parsed("module @m { func @f(%x: f32) -> f32 { } }");
    assert!(verifier::verify(&ctx).is_err());
}

#[test]
fn operation_after_return_is_rejected() {
    let mut ctx = parsed("module @m { func @f(%x: f32) -> f32 { return %x } }");
    let block = ctx.blocks.keys().next().unwrap();
    let ty = ctx.make_float_type(32);
    let (op, _) = ctx.create_op(
        "core.constant",
        "core",
        vec![],
        vec![ty],
        Attributes::new(),
        Location::unknown(),
    );
    ctx.add_op_to_block(block, op);
    assert!(verifier::verify(&ctx).is_err());
}

#[test]
fn result_names_must_match_result_types() {
    let mut ctx = Context::new();
    assert!(build_into(
        &mut ctx,
        r#"module @m { func @f(%x: f32) -> f32 {
        %a, %b = "custom.identity"(%x) : (f32) -> f32
        return %a
    } }"#
    )
    .is_err());
}

#[test]
fn operand_type_annotations_must_match_the_actual_values() {
    let mut ctx = Context::new();
    assert!(build_into(
        &mut ctx,
        r#"module @m { func @f(%x: f32) -> f32 {
        %a = "custom.identity"(%x) : (f64) -> f32
        return %a
    } }"#
    )
    .is_err());
}

#[test]
fn a_failed_build_preserves_the_existing_context() {
    let mut ctx = parsed("module @m { func @f(%x: f32) -> f32 { return %x } }");
    let before = lift_core::printer::print_ir(&ctx);
    assert!(build_into(
        &mut ctx,
        "module @bad { func @g() -> f32 { return %unknown } }"
    )
    .is_err());
    assert_eq!(lift_core::printer::print_ir(&ctx), before);
    verifier::verify(&ctx).unwrap();
}

#[derive(Debug)]
struct FailingPass;
impl Pass for FailingPass {
    fn name(&self) -> &str {
        "failing-pass"
    }
    fn run(&self, ctx: &mut Context, cache: &mut AnalysisCache) -> PassResult {
        ctx.modules.clear();
        ctx.make_float_type(17);
        cache.insert("stale", true);
        PassResult::Error("injected failure".into())
    }
}

#[test]
fn a_failed_pass_restores_the_complete_ir() {
    let mut ctx = parsed("module @m { func @f(%x: f32) -> f32 { return %x } }");
    let before = lift_core::printer::print_ir(&ctx);
    let type_count = ctx.types.len();
    let mut manager = PassManager::new();
    manager.add_pass(Box::new(FailingPass));
    let result = manager.run_all(&mut ctx);
    assert!(matches!(result[0].1, PassResult::Error(_)));
    assert_eq!(lift_core::printer::print_ir(&ctx), before);
    assert_eq!(ctx.types.len(), type_count);
}

#[derive(Debug)]
struct PanickingPass;
impl Pass for PanickingPass {
    fn name(&self) -> &str {
        "panicking-pass"
    }
    fn run(&self, ctx: &mut Context, _: &mut AnalysisCache) -> PassResult {
        ctx.ops.clear();
        panic!("injected panic")
    }
}

#[test]
fn a_panicking_pass_is_rolled_back_and_stops_the_pipeline() {
    let mut ctx = parsed("module @m { func @f(%x: f32) -> f32 { return %x } }");
    let before = lift_core::printer::print_ir(&ctx);
    let mut manager = PassManager::new();
    manager.add_pass(Box::new(PanickingPass));
    manager.add_pass(Box::new(FailingPass));
    let results = manager.run_all(&mut ctx);
    assert_eq!(results.len(), 1);
    assert!(matches!(results[0].1, PassResult::Error(_)));
    assert_eq!(lift_core::printer::print_ir(&ctx), before);
    verifier::verify(&ctx).unwrap();
}

#[test]
fn non_finite_rotations_preserve_the_state() {
    let mut state = lift_quantum::StateVector::new(2).unwrap();
    let before = state.amplitudes().to_vec();
    for angle in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(state.rz(0, angle).is_err());
        assert_eq!(state.amplitudes(), before);
    }
}

#[derive(Debug)]
struct InvalidPass;
impl Pass for InvalidPass {
    fn name(&self) -> &str {
        "invalid-pass"
    }
    fn run(&self, ctx: &mut Context, _: &mut AnalysisCache) -> PassResult {
        ctx.values.clear();
        PassResult::Changed
    }
}

#[test]
fn a_pass_cannot_commit_dangling_ssa_references() {
    let mut ctx = parsed("module @m { func @f(%x: f32) -> f32 { return %x } }");
    let before = lift_core::printer::print_ir(&ctx);
    let mut manager = PassManager::new();
    manager.add_pass(Box::new(InvalidPass));
    let result = manager.run_all(&mut ctx);
    assert!(matches!(
        result[0].1,
        PassResult::Error(_) | PassResult::RolledBack
    ));
    assert_eq!(lift_core::printer::print_ir(&ctx), before);
    verifier::verify(&ctx).unwrap();
}

#[test]
fn dce_preserves_operations_with_unknown_effects() {
    let mut ctx = parsed(
        r#"module @m { func @f(%x: f32) -> f32 {
        %y = "custom.send_payment"(%x) : (f32) -> f32
        return %x
    } }"#,
    );
    let count = ctx.ops.len();
    lift_opt::DeadCodeElimination.run(&mut ctx, &mut AnalysisCache::new());
    assert_eq!(ctx.ops.len(), count);
}

#[test]
fn integer_constant_overflow_is_reported_without_panicking() {
    let mut ctx = Context::new();
    let ty = ctx.make_integer_type(64, true);
    let block = ctx.create_block();
    let mut values = Vec::new();
    for value in [i64::MAX, 1] {
        let mut attrs = Attributes::new();
        attrs.set("value", Attribute::Integer(value));
        let (op, result) = ctx.create_op(
            "core.constant",
            "core",
            vec![],
            vec![ty],
            attrs,
            Location::unknown(),
        );
        ctx.add_op_to_block(block, op);
        values.push(result[0]);
    }
    let (op, _) = ctx.create_op(
        "tensor.add",
        "tensor",
        values,
        vec![ty],
        Attributes::new(),
        Location::unknown(),
    );
    ctx.add_op_to_block(block, op);
    let result = lift_opt::ConstantFolding.run(&mut ctx, &mut AnalysisCache::new());
    assert!(matches!(
        result,
        PassResult::Error(_) | PassResult::Unchanged
    ));
}

#[test]
fn routing_preserves_valid_ssa_for_a_non_adjacent_gate() {
    let mut ctx = parsed(
        r#"module @m { func @f(%a: qubit, %b: qubit, %c: qubit, %d: qubit) -> (qubit, qubit, qubit, qubit) {
        %e, %f = "quantum.cx"(%a, %d) {qubit0 = 0, qubit1 = 3} : (qubit, qubit) -> (qubit, qubit)
        return %e, %b, %c, %f
    } }"#,
    );
    verifier::verify(&ctx).unwrap();
    let result = lift_opt::RealRouting::new(lift_quantum::DeviceTopology::linear(4))
        .run(&mut ctx, &mut AnalysisCache::new());
    assert!(!matches!(result, PassResult::Error(_)), "{result:?}");
    verifier::verify(&ctx).unwrap();
}

#[test]
fn routing_preserves_amplitudes_and_output_placement() {
    use lift_quantum::statevector::StateVector;
    use std::collections::HashMap;
    let source = r#"module @m { func @f(%a: qubit, %b: qubit, %c: qubit, %d: qubit) -> (qubit, qubit, qubit, qubit) {
        %e, %f = "quantum.cx"(%a, %d) : (qubit, qubit) -> (qubit, qubit)
        %g = "quantum.h"(%b) : (qubit) -> qubit
        %h, %i = "quantum.cx"(%f, %g) : (qubit, qubit) -> (qubit, qubit)
        return %e, %i, %c, %h
    } }"#;
    let original = parsed(source);
    let mut routed = original.clone();
    assert_eq!(
        lift_opt::RealRouting::new(lift_quantum::DeviceTopology::linear(4))
            .run(&mut routed, &mut AnalysisCache::new()),
        PassResult::Changed
    );
    // Independent small evaluator: physical wire identity follows result
    // position, while SWAP exchanges the states through three controlled Xs.
    let evaluate = |ctx: &Context, basis: usize, routed: bool| {
        let block = ctx.blocks.values().next().unwrap();
        let mut wires: HashMap<_, _> = block
            .args
            .iter()
            .copied()
            .enumerate()
            .map(|(i, v)| (v, i))
            .collect();
        let mut state = StateVector::new(4).unwrap();
        for wire in 0..4 {
            if basis & (1 << wire) != 0 {
                state.x(wire).unwrap();
            }
            state.h(wire).unwrap();
            state.rz(wire, 0.31 * (wire + 1) as f64).unwrap();
        }
        for &key in &block.ops {
            let op = &ctx.ops[key];
            let inputs: Vec<_> = op.inputs.iter().map(|v| wires[v]).collect();
            match ctx.op_name(key) {
                "quantum.h" => state.h(inputs[0]).unwrap(),
                "quantum.cx" => {
                    if routed {
                        assert_eq!(inputs[0].abs_diff(inputs[1]), 1);
                    }
                    state.cx(inputs[0], inputs[1]).unwrap();
                }
                "quantum.swap" => {
                    assert_eq!(inputs[0].abs_diff(inputs[1]), 1);
                    state.cx(inputs[0], inputs[1]).unwrap();
                    state.cx(inputs[1], inputs[0]).unwrap();
                    state.cx(inputs[0], inputs[1]).unwrap();
                }
                "core.return" => {
                    assert_eq!(inputs, vec![0, 1, 2, 3]);
                    continue;
                }
                name => panic!("unexpected operation: {name}"),
            }
            for (&value, &wire) in op.results.iter().zip(&inputs) {
                wires.insert(value, wire);
            }
        }
        state
    };
    for basis in 0..16 {
        let expected = evaluate(&original, basis, false);
        let actual = evaluate(&routed, basis, true);
        for (a, b) in expected.amplitudes().iter().zip(actual.amplitudes()) {
            assert!((a.re - b.re).abs() < 1e-12 && (a.im - b.im).abs() < 1e-12);
        }
    }
}

#[test]
fn fusion_preserves_parameterized_chains_and_batchnorm_statistics() {
    for (attrs, stats) in [("{stride = 2}", ""), ("", ", %scale, %bias")] {
        let types = if stats.is_empty() {
            "f32, f32, f32"
        } else {
            "f32, f32, f32, f32, f32"
        };
        let source = format!(
            r#"module @m {{ func @f(%x: f32, %w: f32, %scale: f32, %bias: f32) -> f32 {{
            %c = "tensor.conv2d"(%x, %w) {attrs} : (f32, f32) -> f32
            %b = "tensor.batchnorm"(%c, %scale, %bias{stats}) : ({types}) -> f32
            %r = "tensor.relu"(%b) : (f32) -> f32
            return %r
        }} }}"#
        );
        let mut ctx = parsed(&source);
        let before = lift_core::printer::print_ir(&ctx);
        assert_eq!(
            lift_opt::TensorFusion.run(&mut ctx, &mut AnalysisCache::new()),
            PassResult::Unchanged
        );
        assert_eq!(lift_core::printer::print_ir(&ctx), before);
    }
}
