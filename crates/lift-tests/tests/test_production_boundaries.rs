use lift_ast::{parse_source, IrBuilder};
use lift_core::{verifier, Context};

fn build(source: &str) -> Context {
    let mut ctx = Context::new();
    IrBuilder::new()
        .build_program(&mut ctx, &parse_source(source).unwrap())
        .unwrap();
    ctx
}

#[test]
fn unsigned_tensor_types_survive_print_and_parse() {
    for dtype in ["u8", "ui8"] {
        let source = format!(
            "module @m {{ func @f(%x: tensor<2x{dtype}>) -> tensor<2x{dtype}> {{ return %x }} }}"
        );
        let ctx = build(&source);
        let ty = ctx.modules[0].functions[0].params[0];
        assert_eq!(
            ctx.get_tensor_info(ty).unwrap().dtype,
            lift_core::types::DataType::UINT8
        );
        let next = build(&lift_core::printer::print_ir(&ctx));
        assert_eq!(
            next.get_tensor_info(next.modules[0].functions[0].params[0])
                .unwrap()
                .dtype,
            lift_core::types::DataType::UINT8
        );
    }
}

#[test]
fn malformed_tensor_types_and_deep_attributes_fail() {
    for ty in ["tensor<-1xf32>", "tensor<2xTYPO>", "tensor<2x3>"] {
        let source = format!("module @m {{ func @f(%x: {ty}) -> {ty} {{ return %x }} }}");
        assert!(parse_source(&source).is_err(), "{ty}");
    }
    let source=format!("module @m {{ func @f(%x: f32) -> f32 {{ %y = \"custom.op\"(%x) {{a = {}1{}}} : (f32) -> f32 return %y }} }}","[".repeat(1000),"]".repeat(1000));
    assert!(parse_source(&source).is_err());
}

#[test]
fn forged_interner_handles_are_errors_not_panics() {
    let mut ctx = build("module @m { func @f(%x: f32) -> f32 { return %x } }");
    let key = ctx.ops.keys().next().unwrap();
    ctx.ops[key].name = lift_core::interning::StringId(u32::MAX);
    assert!(verifier::verify(&ctx).is_err());
    let mut ctx = build("module @m { func @f(%x: f32) -> f32 { return %x } }");
    let key = ctx.values.keys().next().unwrap();
    ctx.values[key].ty = lift_core::types::TypeId(lift_core::interning::TypeInternId(u32::MAX));
    assert!(verifier::verify(&ctx).is_err());
}

#[test]
fn unconsumed_qubits_in_functions_are_rejected() {
    let ctx = build("module @m { func @f(%x: qubit, %y: qubit) -> qubit { return %x } }");
    assert!(verifier::verify(&ctx)
        .unwrap_err()
        .iter()
        .any(|e| matches!(e, verifier::VerifyError::QubitLeaked(_))));
}

#[test]
fn sibling_block_values_cannot_bypass_dominance() {
    let mut ctx = build("module @m { func @f(%x: f32) -> f32 { return %x } }");
    let region = ctx.modules[0].functions[0].body.unwrap();
    let original = ctx.blocks.keys().next().unwrap();
    let value = ctx.blocks[original].args[0];
    let other = ctx.create_block();
    ctx.add_block_to_region(region, other);
    let (key, _) = ctx.create_op(
        "core.return",
        "core",
        vec![value],
        vec![],
        Default::default(),
        lift_core::Location::unknown(),
    );
    ctx.add_op_to_block(other, key);
    assert!(verifier::verify(&ctx)
        .unwrap_err()
        .iter()
        .any(|e| matches!(e, verifier::VerifyError::DominanceViolation(..))));
}

#[test]
fn deterministic_malformed_source_corpus_does_not_panic() {
    let alphabet = b"{}()[]<>%x@\"=-0123,. :\nabcdefghijklmnop";
    let mut seed = 17u64;
    for _ in 0..2048 {
        let mut text = String::new();
        for _ in 0..256 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            text.push(alphabet[(seed >> 32) as usize % alphabet.len()] as char);
        }
        if let Ok(ast) = parse_source(&text) {
            let mut ctx = Context::new();
            if IrBuilder::new().build_program(&mut ctx, &ast).is_ok() {
                let _ = verifier::verify(&ctx);
            }
        }
    }
}

#[test]
fn unsupported_onnx_types_and_fused_semantics_fail_closed() {
    let ctx = build("module @m { func @f(%x: tensor<2xi2>) -> tensor<2xi2> { return %x } }");
    let exporter = lift_export::OnnxExporter::new();
    assert!(exporter.export(&ctx).is_err());
    assert!(exporter.export_json(&ctx).is_err());
    assert!(exporter.export_binary(&ctx).is_err());
    assert!(lift_export::LlvmExporter::new().export(&ctx).is_err());
    let scalar = build(
        r#"module @m { func @f(%x: tensor<f32>) -> tensor<f32> {
        %y = "tensor.softmax"(%x) : (tensor<f32>) -> tensor<f32>
        return %y
    } }"#,
    );
    assert!(lift_export::LlvmExporter::new().export(&scalar).is_err());
    assert!(lift_export::OnnxExporter::new().export(&scalar).is_err());
}

#[test]
fn qasm_does_not_turn_control_flow_or_generic_gates_into_comments() {
    for name in ["quantum.if_else", "quantum.param_gate"] {
        let ctx = build(&format!(
            r#"module @m {{ func @f(%x: qubit) -> qubit {{
            %y = "{name}"(%x) : (qubit) -> qubit
            return %y
        }} }}"#
        ));
        assert!(lift_export::QasmExporter::new().export(&ctx).is_err());
    }
}

#[test]
fn float_attributes_and_codegen_parameters_roundtrip_exactly() {
    use lift_core::{
        attributes::Attribute,
        model_builder::{tensor_4d, ModelBuilder},
        types::DataType,
    };
    let source = r#"module @m { func @f(%x: f32) -> f32 {
        %y = "custom.op"(%x) {small = 1e-14, exact = 0.12345678912345678} : (f32) -> f32
        return %y
    } }"#;
    let ctx = build(source);
    let printed = lift_core::printer::print_ir(&ctx);
    let parsed = build(&printed);
    let attrs = &parsed
        .ops
        .values()
        .find(|op| parsed.strings.resolve(op.name) == "custom.op")
        .unwrap()
        .attrs;
    assert_eq!(attrs.get_float("small"), Some(1e-14));
    assert_eq!(attrs.get_float("exact"), Some(0.12345678912345678));
    let builder = ModelBuilder::new("conv")
        .function("f")
        .param("x", tensor_4d(1, 1, 4, 4, DataType::FP32))
        .param("w", tensor_4d(1, 1, 3, 3, DataType::FP32))
        .op_with_attrs(
            "tensor.conv2d",
            &["x", "w"],
            "y",
            tensor_4d(1, 1, 4, 4, DataType::FP32),
            vec![("padding", Attribute::Integer(1))],
        )
        .returns("y")
        .done();
    let ctx = build(&builder.build_lif());
    let conv = ctx
        .ops
        .values()
        .find(|op| ctx.strings.resolve(op.name) == "tensor.conv2d")
        .unwrap();
    assert_eq!(conv.attrs.get_integer("padding"), Some(1));
}

#[test]
fn live_memory_accounts_for_last_uses_and_marks_unknowns() {
    let ctx = build(
        r#"module @m { func @f(%x: tensor<4xf32>) -> tensor<4xf32> {
        %a = "tensor.relu"(%x) : (tensor<4xf32>) -> tensor<4xf32>
        %b = "tensor.relu"(%a) : (tensor<4xf32>) -> tensor<4xf32>
        %c = "tensor.relu"(%b) : (tensor<4xf32>) -> tensor<4xf32>
        return %c
    } }"#,
    );
    let report = lift_sim::analyze_module(&ctx);
    assert_eq!(report.total_tensor_storage_bytes, 64);
    assert_eq!(report.peak_memory_bytes, 48); // retained input + two active buffers
    assert!(report.estimates_complete);
    let dynamic = build(
        r#"module @m { func @f(%x: tensor<*xf32>) -> tensor<*xf32> {
        %a = "tensor.relu"(%x) : (tensor<*xf32>) -> tensor<*xf32>
        return %a
    } }"#,
    );
    let report = lift_sim::analyze_module(&dynamic);
    assert!(!report.estimates_complete);
    assert!(!report.warnings.is_empty());
}
