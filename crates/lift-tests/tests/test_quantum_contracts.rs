use lift_ast::{parse_source, IrBuilder};
use lift_core::{Context, DialectRegistry, PassManager, PassResult};
use lift_quantum::{ComplexMatrix, KrausChannel, NoiseModel, Provider};

fn build(source: &str) -> Context {
    let mut ctx = Context::new();
    IrBuilder::new()
        .build_program(&mut ctx, &parse_source(source).unwrap())
        .unwrap();
    ctx
}
fn registry() -> DialectRegistry {
    let mut r = DialectRegistry::new();
    lift_core::dialect::register_builtin_dialects(&mut r);
    lift_quantum::dialect::register_quantum_dialect(&mut r);
    lift_tensor::dialect::register_tensor_dialect(&mut r);
    lift_hybrid::dialect::register_hybrid_dialect(&mut r);
    r
}
const BELL: &str = r#"module @m {func @f(%a:qubit,%b:qubit)->(qubit,qubit){
%h = "quantum.h"(%a):(qubit)->qubit
%c,%d = "quantum.cx"(%h,%b):(qubit,qubit)->(qubit,qubit)
return %c,%d
}}"#;

#[test]
fn quantum_contracts_reject_wrong_types_results_and_missing_angles() {
    for source in [
        r#"module @m {func @f(%a:f32)->qubit{%q="quantum.h"(%a):(f32)->qubit return %q}}"#,
        r#"module @m {func @f(%a:qubit,%b:qubit)->qubit{%q="quantum.cx"(%a,%b):(qubit,qubit)->qubit return %q}}"#,
        r#"module @m {func @f(%a:qubit)->qubit{%q="quantum.rz"(%a):(qubit)->qubit return %q}}"#,
        r#"module @m {func @f(%a:qubit)->qubit{%q="quantum.measure"(%a):(qubit)->qubit return %q}}"#,
        r#"module @m {func @f(%a:qubit)->qubit{%q="hybrid.encode"(%a):(qubit)->qubit return %q}}"#,
    ] {
        assert!(
            lift_core::verifier::verify_with_dialects(&build(source), &registry()).is_err(),
            "{source}"
        );
    }
}

#[test]
fn allocation_and_measurement_have_explicit_contracts() {
    let ctx = build(
        r#"module @m {func @f()->bit{
        %q="quantum.init"():()->qubit
        %b="quantum.measure"(%q):(qubit)->bit
        return %b
    }}"#,
    );
    lift_core::verifier::verify_with_dialects(&ctx, &registry()).unwrap();
}

#[test]
fn model_builder_preserves_multiwire_results_and_returns() {
    use lift_core::model_builder::{ModelBuilder, ModelType};
    let q = ModelType::Qubit;
    let builder = ModelBuilder::new("bell")
        .dialect("quantum")
        .function("f")
        .param("a", q.clone())
        .param("b", q.clone())
        .op("quantum.h", &["a"], "h", q.clone())
        .op_multi("quantum.cx", &["h", "b"], vec![("c", q.clone()), ("d", q)])
        .returns_many(&["c", "d"])
        .done();
    for ctx in [builder.build_context(), build(&builder.build_lif())] {
        lift_core::verifier::verify_with_dialects(&ctx, &registry()).unwrap();
        let state = lift_quantum::simulate_function(&ctx, 0, 0).unwrap();
        assert!((state.probabilities()[0] - 0.5).abs() < 1e-10);
        assert!((state.probabilities()[3] - 0.5).abs() < 1e-10);
    }
}

#[test]
fn depolarizing_preserves_trace_and_has_the_documented_action() {
    for n in 1..=3 {
        for p in [0.0, 0.2, 1.0] {
            let ch = KrausChannel::try_depolarizing(p, n).unwrap();
            let d = ch.dimension;
            assert!(KrausChannel::new(ch.operators.clone()).is_some());
            // Apply the channel to |0><0|, independently of its constructor.
            for r in 0..d {
                for c in 0..d {
                    let mut actual = (0.0, 0.0);
                    for k in &ch.operators {
                        let (a, b) = k.get(r, 0);
                        let (x, y) = k.get(c, 0);
                        actual.0 += a * x + b * y;
                        actual.1 += b * x - a * y;
                    }
                    let expected = if r == c {
                        p / d as f64 + if r == 0 { 1.0 - p } else { 0.0 }
                    } else {
                        0.0
                    };
                    assert!((actual.0 - expected).abs() < 1e-10 && actual.1.abs() < 1e-10);
                }
            }
            assert!((ch.average_gate_fidelity() - (1.0 - p + p / d as f64)).abs() < 1e-10);
        }
    }
}

#[test]
fn malformed_channels_and_unbounded_parameters_are_rejected() {
    for p in [f64::NAN, -0.1, 1.1] {
        assert!(KrausChannel::try_depolarizing(p, 1).is_err());
    }
    for n in [0, 5, 64] {
        assert!(KrausChannel::try_depolarizing(0.2, n).is_err());
    }
    assert!(KrausChannel::new(vec![ComplexMatrix::new(2, 2)]).is_none());
    assert!(KrausChannel::new(vec![ComplexMatrix {
        rows: 2,
        cols: 2,
        data: vec![(1.0, 0.0)]
    }])
    .is_none());
    let mut m = ComplexMatrix::identity(2);
    m.data[0].0 = f64::NAN;
    assert!(KrausChannel::new(vec![m]).is_none());
}

#[test]
fn kraus_fidelity_uses_operators_instead_of_a_constant() {
    let identity = NoiseModel::Kraus {
        operators: vec![vec![(1., 0.), (0., 0.), (0., 0.), (1., 0.)]],
    };
    let x = NoiseModel::Kraus {
        operators: vec![vec![(0., 0.), (1., 0.), (1., 0.), (0., 0.)]],
    };
    assert!((identity.fidelity() - 1.0).abs() < 1e-12);
    assert!((x.fidelity() - 1.0 / 3.0).abs() < 1e-12);
    assert!(NoiseModel::Kraus { operators: vec![] }.fidelity().is_nan());
    assert!(NoiseModel::Kraus { operators: vec![] }
        .try_fidelity()
        .is_err());
}

#[test]
fn depth_tracks_dependencies_and_parallel_wires() {
    let bell = lift_sim::analyze_quantum_ops(&build(BELL));
    assert_eq!(bell.circuit_depth, 2);
    assert_eq!(bell.noise.circuit_depth, 2);
    let independent = build(
        r#"module @m {func @f(%a:qubit,%b:qubit)->(qubit,qubit){
    %c="quantum.h"(%a):(qubit)->qubit
    %d="quantum.x"(%b):(qubit)->qubit
    return %c,%d
    }}"#,
    );
    assert_eq!(lift_sim::analyze_quantum_ops(&independent).circuit_depth, 1);
}

#[test]
fn optimized_cpu_mlp_keeps_complete_budget_estimates() {
    let mut ctx = build(include_str!("../../../examples/tensor_mlp.lif"));
    let mut pm = PassManager::new();
    pm.add_pass(Box::new(lift_opt::TensorFusion));
    pm.add_pass(Box::new(lift_opt::DeadCodeElimination));
    assert!(pm
        .run_all_with_dialects(&mut ctx, &registry())
        .iter()
        .all(|(_, r)| !matches!(r, PassResult::Error(_) | PassResult::RolledBack)));
    let report = lift_sim::analyze_module(&ctx);
    assert!(report.estimates_complete, "{:?}", report.warnings);
    assert_eq!(report.total_flops, 407100);
}

#[test]
fn unsupported_provider_lowering_is_transactional_and_explicit() {
    let mut ctx = build(BELL);
    let original = lift_core::printer::print_ir(&ctx);
    let mut pm = PassManager::new();
    pm.add_pass(Box::new(lift_opt::GateDecomposition::new(Provider::IonQ)));
    let result = pm.run_all_with_dialects(&mut ctx, &registry());
    assert!(result
        .iter()
        .any(|(_, r)| matches!(r, PassResult::Error(_) | PassResult::RolledBack)));
    assert_eq!(lift_core::printer::print_ir(&ctx), original);
}

#[test]
fn rz_ir_simulation_matches_the_statevector_api() {
    let ctx = build(
        r#"module @m {func @f(%a:qubit)->qubit{
    %b="quantum.h"(%a):(qubit)->qubit
    %c="quantum.rz"(%b){angle=0.7}:(qubit)->qubit
    return %c
    }}"#,
    );
    let actual = lift_quantum::simulate_function(&ctx, 0, 0).unwrap();
    let mut expected = lift_quantum::StateVector::new(1).unwrap();
    expected.h(0).unwrap();
    expected.rz(0, 0.7).unwrap();
    assert_eq!(actual.amplitudes(), expected.amplitudes());
}

#[test]
fn qasm_includes_standard_library_and_rejects_undefined_provider_gates() {
    let qasm = lift_export::QasmExporter::new()
        .export(&build(BELL))
        .unwrap();
    assert!(qasm.contains("include \"stdgates.inc\";"));
    let ctx = build(
        r#"module @m {func @f(%a:qubit)->qubit{
    %b="quantum.gpi"(%a){angle=0.7}:(qubit)->qubit return %b
    }}"#,
    );
    assert!(lift_export::QasmExporter::new().export(&ctx).is_err());
}
