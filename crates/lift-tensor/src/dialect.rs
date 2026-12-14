use crate::ops::TensorOp;
use lift_core::dialect::Dialect;

#[derive(Debug)]
pub struct TensorDialect;

impl Dialect for TensorDialect {
    fn name(&self) -> &str {
        "tensor"
    }

    fn verify_op(
        &self,
        op_name: &str,
        num_inputs: usize,
        num_results: usize,
    ) -> Result<(), String> {
        let full_name = if op_name.starts_with("tensor.") {
            op_name.to_string()
        } else {
            format!("tensor.{}", op_name)
        };

        match TensorOp::from_name(&full_name) {
            Some(op) => {
                let (min_inputs, max_inputs) = op.num_inputs();
                if num_inputs < min_inputs || num_inputs > max_inputs {
                    return Err(format!(
                        "Operation {} expects {}-{} inputs, got {}",
                        full_name, min_inputs, max_inputs, num_inputs
                    ));
                }
                if has_shape_contract(&op) && num_results != 1 {
                    return Err(format!("{full_name} expects exactly one result"));
                }
                Ok(())
            }
            None => Err(format!("Unknown tensor operation: {}", full_name)),
        }
    }

    fn verify_op_types(
        &self,
        ctx: &lift_core::Context,
        op: &lift_core::operations::OperationData,
    ) -> Result<(), String> {
        use lift_core::types::{CoreType, TypeData};
        let name = ctx.strings.resolve(op.name);
        let Some(kind) = TensorOp::from_name(name) else {
            return Ok(());
        };
        // Other operations require their own shape and type semantics.
        if !has_shape_contract(&kind) {
            return Ok(());
        }
        if op.results.len() != 1 {
            return Err(format!("{} expects exactly one result", name));
        }
        let tensor = |key| {
            let value = ctx
                .values
                .get(key)
                .ok_or_else(|| format!("{} has an invalid value", name))?;
            match ctx.resolve_type(value.ty) {
                CoreType::Opaque {
                    data: TypeData::Tensor(info),
                    ..
                } => Ok(info),
                _ => Err(format!("{} expects tensor operands and result", name)),
            }
        };
        let inputs = op
            .inputs
            .iter()
            .map(|&v| tensor(v))
            .collect::<Result<Vec<_>, _>>()?;
        let output = tensor(op.results[0])?;
        if inputs.is_empty() {
            return Err(format!("{name} requires an input"));
        }
        if matches!(
            kind,
            TensorOp::Conv1D | TensorOp::Conv2D | TensorOp::Conv3D | TensorOp::DilatedConv2D
        ) {
            let x = &inputs[0].shape;
            let w = &inputs[1].shape;
            if let (Some(a), Some(b)) = (
                x.get(1).and_then(|d| d.static_value()),
                w.get(1).and_then(|d| d.static_value()),
            ) {
                let groups = op.attrs.get_integer("groups").unwrap_or(1);
                if groups <= 0 || b.checked_mul(groups as usize) != Some(a) {
                    return Err(format!("{name} input channels do not match kernel/groups"));
                }
            }
        }
        if inputs.iter().any(|input| input.dtype != inputs[0].dtype)
            || output.dtype != inputs[0].dtype
        {
            return Err(format!("{} requires matching element types", name));
        }
        let inferred =
            crate::shape::ShapeInference::infer_output_shape(&kind, &inputs, Some(&op.attrs))?;
        let expected = &inferred[0].shape;
        if expected.len() != output.shape.len() || expected.iter().zip(&output.shape).any(|(a, b)| {
            matches!((a.static_value(), b.static_value()), (Some(x), Some(y)) if x != y)
        }) {
            return Err(format!("{} result shape does not match inferred shape", name));
        }
        Ok(())
    }
}

pub fn register_tensor_dialect(registry: &mut lift_core::dialect::DialectRegistry) {
    registry.register(Box::new(TensorDialect));
}

fn has_shape_contract(kind: &TensorOp) -> bool {
    matches!(
        kind,
        TensorOp::MatMul
            | TensorOp::Add
            | TensorOp::Sub
            | TensorOp::Mul
            | TensorOp::Div
            | TensorOp::Neg
            | TensorOp::ReLU
            | TensorOp::GeLU
            | TensorOp::SiLU
            | TensorOp::Sigmoid
            | TensorOp::Tanh
            | TensorOp::Softmax
            | TensorOp::Conv1D
            | TensorOp::Conv2D
            | TensorOp::Conv3D
            | TensorOp::DilatedConv2D
    )
}
