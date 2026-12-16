use lift_core::context::Context;
use lift_quantum::gates::QuantumGate;
use lift_quantum::noise::{CircuitNoise, GateNoise};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct QuantumAnalysis {
    pub num_qubits_used: usize,
    pub gate_count: usize,
    pub one_qubit_gates: usize,
    pub two_qubit_gates: usize,
    pub three_qubit_gates: usize,
    pub measurements: usize,
    pub circuit_depth: usize,
    pub estimated_fidelity: f64,
    pub noise: CircuitNoise,
}

pub fn analyze_quantum_ops(ctx: &Context) -> QuantumAnalysis {
    let mut analysis = QuantumAnalysis {
        estimated_fidelity: 1.0,
        noise: CircuitNoise::new(),
        ..Default::default()
    };

    let mut depths = std::collections::HashMap::new();
    for op_key in ctx.blocks.values().flat_map(|block| block.ops.iter()) {
        let Some(op) = ctx.ops.get(*op_key) else {
            continue;
        };
        let op_name = ctx.strings.resolve(op.name).to_string();

        if let Some(gate) = QuantumGate::from_name(&op_name) {
            analysis.gate_count += 1;
            let input_depth = op
                .inputs
                .iter()
                .filter_map(|v| depths.get(v))
                .copied()
                .max()
                .unwrap_or(0usize);
            let depth = input_depth.saturating_add(1);
            for &value in &op.results {
                depths.insert(value, depth);
            }
            analysis.circuit_depth = analysis.circuit_depth.max(depth);
            match gate.num_qubits() {
                1 => {
                    analysis.one_qubit_gates += 1;
                    let noise = GateNoise::with_depolarizing(0.999, 0.02);
                    analysis.noise.add_gate(&noise, false);
                }
                2 => {
                    analysis.two_qubit_gates += 1;
                    let noise = GateNoise::with_depolarizing(0.99, 0.3);
                    analysis.noise.add_gate(&noise, true);
                }
                3 => {
                    analysis.three_qubit_gates += 1;
                    let noise = GateNoise::with_depolarizing(0.98, 0.6);
                    analysis.noise.add_gate(&noise, false);
                }
                _ => {}
            }

            if matches!(gate, QuantumGate::Measure | QuantumGate::MeasureAll) {
                analysis.measurements += 1;
            }
        }
    }

    // Count wires at their introduction, not every SSA gate result.
    analysis.num_qubits_used = ctx
        .blocks
        .values()
        .flat_map(|b| &b.args)
        .filter(|v| ctx.values.get(**v).is_some_and(|v| ctx.is_qubit_type(v.ty)))
        .count();
    analysis.num_qubits_used += ctx
        .ops
        .values()
        .filter(|op| {
            matches!(
                ctx.strings.resolve(op.name),
                "quantum.init" | "hybrid.encode" | "hybrid.gpu_to_qpu"
            )
        })
        .flat_map(|op| &op.results)
        .filter(|v| ctx.values.get(**v).is_some_and(|v| ctx.is_qubit_type(v.ty)))
        .count();

    analysis.noise.circuit_depth = analysis.circuit_depth;
    analysis.estimated_fidelity = analysis.noise.total_fidelity;
    analysis
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty_quantum_analysis() {
        let ctx = Context::new();
        let analysis = analyze_quantum_ops(&ctx);
        assert_eq!(analysis.gate_count, 0);
        assert_eq!(analysis.estimated_fidelity, 1.0);
    }
}
