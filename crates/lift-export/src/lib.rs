//! LIFT Export: Backend code generators for LIFT compiler framework.
//!
//! Checked CPU LLVM/ONNX subset and experimental OpenQASM circuit formatting.
//! See docs/PRODUCTION-SUBSET.md for supported operations and qualification limits.

pub mod llvm;
pub mod onnx;
pub mod qasm_export;

pub use llvm::LlvmExporter;
pub use onnx::{OnnxExportError, OnnxExporter};
pub use qasm_export::QasmExporter;

fn validate_tensor_context(ctx: &lift_core::Context) -> Result<(), String> {
    let mut registry = lift_core::DialectRegistry::new();
    lift_core::dialect::register_builtin_dialects(&mut registry);
    lift_tensor::dialect::register_tensor_dialect(&mut registry);
    lift_core::verifier::verify_with_dialects(ctx, &registry)
        .map_err(|e| format!("invalid input IR: {e:?}"))
}

// Lower the precise fused matmul+bias contracts to standard operations before
// either serializer. Do not map activations to vendor operators with defaults.
fn expand_tensor_fusions(input: &lift_core::Context) -> Result<lift_core::Context, String> {
    lift_core::verifier::verify(input).map_err(|e| format!("invalid input IR: {e:?}"))?;
    let mut ctx = input.clone();
    let blocks: Vec<_> = ctx.blocks.keys().collect();
    for block in blocks {
        let original = ctx.blocks[block].ops.clone();
        let mut rewritten = Vec::new();
        for key in original {
            let name = ctx.op_name(key).to_string();
            if matches!(
                name.as_str(),
                "tensor.fused_matmul_bias" | "tensor.fused_matmul_bias_relu"
            ) {
                let op = &ctx.ops[key];
                if op.inputs.len() != 3 || op.results.len() != 1 || !op.attrs.is_empty() {
                    return Err("unsupported fused matmul signature/attributes".into());
                }
                let inputs = op.inputs.clone();
                let result_ty = ctx.values[op.results[0]].ty;
                let infos = inputs[..2]
                    .iter()
                    .map(|v| {
                        ctx.get_tensor_info(ctx.values[*v].ty)
                            .ok_or("fused matmul requires tensor operands")
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let shape = lift_tensor::ShapeInference::infer_output_shape(
                    &lift_tensor::TensorOp::MatMul,
                    &infos,
                    None,
                )?;
                let ty =
                    ctx.make_tensor_type(shape[0].shape.clone(), shape[0].dtype, shape[0].layout);
                let (mm, values) = ctx.create_op(
                    "tensor.matmul",
                    "tensor",
                    inputs[..2].to_vec(),
                    vec![ty],
                    Default::default(),
                    lift_core::Location::unknown(),
                );
                ctx.ops[mm].parent_block = Some(block);
                rewritten.push(mm);
                let mut args = vec![values[0], inputs[2]];
                let replacement = if name.ends_with("_relu") {
                    let (add, values) = ctx.create_op(
                        "tensor.add",
                        "tensor",
                        args,
                        vec![result_ty],
                        Default::default(),
                        lift_core::Location::unknown(),
                    );
                    ctx.ops[add].parent_block = Some(block);
                    rewritten.push(add);
                    args = values;
                    "tensor.relu"
                } else {
                    "tensor.add"
                };
                let new_name = ctx.intern_string(replacement);
                ctx.ops[key].name = new_name;
                ctx.ops[key].inputs = args;
            }
            rewritten.push(key);
        }
        ctx.blocks[block].ops = rewritten;
    }
    Ok(ctx)
}
