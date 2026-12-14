use crate::gates::QuantumGate;
use lift_core::dialect::Dialect;

#[derive(Debug)]
pub struct QuantumDialect;

impl Dialect for QuantumDialect {
    fn name(&self) -> &str {
        "quantum"
    }

    fn verify_op(
        &self,
        op_name: &str,
        num_inputs: usize,
        num_results: usize,
    ) -> Result<(), String> {
        let full_name = if op_name.starts_with("quantum.") {
            op_name.to_string()
        } else {
            format!("quantum.{}", op_name)
        };

        match QuantumGate::from_name(&full_name) {
            Some(gate) => {
                use QuantumGate::*;
                let valid = match gate {
                    Init => num_inputs == 0 && num_results == 1,
                    Measure => num_inputs == 1 && num_results == 1,
                    MeasureAll => num_inputs > 0 && num_results == num_inputs,
                    Barrier | Delay => num_inputs > 0 && num_results == num_inputs,
                    GlobalPhase => num_inputs == num_results,
                    MCX | MCZ => num_inputs >= 2 && num_results == num_inputs,
                    IfElse | ParamGate => {
                        return Err(format!("{full_name} has no supported semantic contract"))
                    }
                    _ => num_inputs == gate.num_qubits() && num_results == num_inputs,
                };
                if !valid {
                    return Err(format!(
                        "{full_name} has invalid operand/result counts: {num_inputs}/{num_results}"
                    ));
                }
                Ok(())
            }
            None => Err(format!("Unknown quantum operation: {}", full_name)),
        }
    }

    fn verify_op_types(
        &self,
        ctx: &lift_core::Context,
        op: &lift_core::operations::OperationData,
    ) -> Result<(), String> {
        use lift_core::types::{CoreType, TypeData};
        let name = ctx.strings.resolve(op.name);
        let gate = QuantumGate::from_name(name)
            .ok_or_else(|| format!("Unknown quantum operation: {name}"))?;
        self.verify_op(name, op.inputs.len(), op.results.len())?;
        if !op.regions.is_empty() {
            return Err(format!("{name} does not support nested regions"));
        }
        if op
            .inputs
            .iter()
            .any(|&v| !ctx.values.get(v).is_some_and(|v| ctx.is_qubit_type(v.ty)))
        {
            return Err(format!("{name} requires qubit operands"));
        }
        for &result in &op.results {
            let value = ctx
                .values
                .get(result)
                .ok_or_else(|| format!("{name}: missing result"))?;
            let valid = if gate.is_measurement() {
                matches!(
                    ctx.resolve_type(value.ty),
                    CoreType::Boolean
                        | CoreType::Opaque {
                            data: TypeData::ClassicalBit,
                            ..
                        }
                )
            } else {
                ctx.is_qubit_type(value.ty)
            };
            if !valid {
                return Err(format!("{name} has an invalid result type"));
            }
        }
        let params: &[&str] = match gate {
            QuantumGate::U2 => &["phi", "lambda"],
            QuantumGate::U3 => &["theta", "phi", "lambda"],
            QuantumGate::ParamGate => &[],
            _ if gate.is_parametric() => &["angle"],
            _ => &[],
        };
        for &key in params {
            if !op.attrs.get_float(key).is_some_and(f64::is_finite) {
                return Err(format!("{name} requires a finite float {key} attribute"));
            }
        }
        Ok(())
    }
}

pub fn register_quantum_dialect(registry: &mut lift_core::dialect::DialectRegistry) {
    registry.register(Box::new(QuantumDialect));
}
