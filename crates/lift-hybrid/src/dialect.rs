use crate::ops::HybridOp;
use lift_core::dialect::Dialect;

#[derive(Debug)]
pub struct HybridDialect;

impl Dialect for HybridDialect {
    fn name(&self) -> &str {
        "hybrid"
    }

    fn verify_op(
        &self,
        op_name: &str,
        num_inputs: usize,
        num_results: usize,
    ) -> Result<(), String> {
        let full_name = if op_name.starts_with("hybrid.") {
            op_name.to_string()
        } else {
            format!("hybrid.{}", op_name)
        };

        match HybridOp::from_name(&full_name) {
            Some(kind) => {
                let expected_inputs =
                    if matches!(kind, HybridOp::CoExecute | HybridOp::QuantumKernel) {
                        2
                    } else {
                        1
                    };
                if num_inputs != expected_inputs || num_results != 1 {
                    return Err(format!(
                        "{full_name} expects {expected_inputs} operand(s) and one result"
                    ));
                }
                Ok(())
            }
            None => Err(format!("Unknown hybrid operation: {}", full_name)),
        }
    }

    fn verify_op_types(
        &self,
        ctx: &lift_core::Context,
        op: &lift_core::operations::OperationData,
    ) -> Result<(), String> {
        use lift_core::types::{CoreType, TypeData};
        let name = ctx.strings.resolve(op.name);
        let kind =
            HybridOp::from_name(name).ok_or_else(|| format!("Unknown hybrid operation: {name}"))?;
        self.verify_op(name, op.inputs.len(), op.results.len())?;
        if !op.regions.is_empty() {
            return Err(format!("{name}: nested execution is not supported"));
        }
        let tensor = |v| {
            ctx.values.get(v).is_some_and(|v| {
                matches!(
                    ctx.resolve_type(v.ty),
                    CoreType::Opaque {
                        data: TypeData::Tensor(_),
                        ..
                    }
                )
            })
        };
        let qubit = |v| ctx.values.get(v).is_some_and(|v| ctx.is_qubit_type(v.ty));
        let input = op.inputs[0];
        let output = op.results[0];
        use HybridOp::*;
        let valid = match kind {
            Encode | GpuToQpu => tensor(input) && qubit(output),
            Decode | QpuToGpu | MeasureExpectation | MeasureSamples => {
                qubit(input) && tensor(output)
            }
            VqcLayer | VqeAnsatz | QaoaLayer => qubit(input) && qubit(output),
            QuantumKernel => op.inputs.iter().all(|&v| qubit(v)) && tensor(output),
            CoExecute => tensor(input) && qubit(op.inputs[1]) && tensor(output),
            _ => tensor(input) && tensor(output),
        };
        if !valid {
            return Err(format!(
                "{name}: invalid tensor/qubit operand or result types"
            ));
        }
        if let Some(shots) = op.attrs.get_integer("shots") {
            if shots <= 0 {
                return Err(format!("{name}: shots must be positive"));
            }
        }
        Ok(())
    }
}

pub fn register_hybrid_dialect(registry: &mut lift_core::dialect::DialectRegistry) {
    registry.register(Box::new(HybridDialect));
}
