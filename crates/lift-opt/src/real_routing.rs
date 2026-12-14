use lift_core::attributes::{Attribute, Attributes};
use lift_core::context::Context;
use lift_core::location::Location;
use lift_core::operations::OpKey;
use lift_core::pass::{AnalysisCache, Pass, PassResult};
use lift_core::values::ValueKey;
use lift_quantum::gates::QuantumGate;
use lift_quantum::topology::DeviceTopology;
use std::collections::HashMap;

/// Route two-qubit gates through explicitly declared physical wires.
/// SWAPs are reversed after each routed gate, preserving the function's
/// original logical placement and output ordering. This conservative route
/// costs more gates than dynamic placement, but needs no hidden ancillas or
/// unexpressed final-placement contract.
#[derive(Debug)]
pub struct RealRouting {
    topology: DeviceTopology,
}

impl RealRouting {
    pub fn new(topology: DeviceTopology) -> Self {
        Self { topology }
    }

    fn route(&self, ctx: &mut Context) -> Result<usize, String> {
        let mut inserted = 0;
        let blocks: Vec<_> = ctx.blocks.keys().collect();
        for block_key in blocks {
            let original = ctx.blocks[block_key].ops.clone();
            let mut current: Vec<ValueKey> = ctx.blocks[block_key]
                .args
                .iter()
                .copied()
                .filter(|key| ctx.value_type(*key).is_some_and(|ty| ctx.is_qubit_type(ty)))
                .collect();
            if current.len() > self.topology.num_qubits {
                return Err("function needs more qubits than the target topology provides".into());
            }
            let mut origins: HashMap<ValueKey, usize> = current
                .iter()
                .copied()
                .enumerate()
                .map(|(i, v)| (v, i))
                .collect();
            let mut aliases = HashMap::new();
            let mut rewritten = Vec::new();
            for key in original {
                let mut inputs = ctx.ops[key].inputs.clone();
                for value in &mut inputs {
                    *value = resolve_alias(*value, &aliases);
                }
                ctx.ops[key].inputs = inputs.clone();
                let name = ctx.op_name(key).to_string();
                let gate = QuantumGate::from_name(&name);
                let quantum_inputs: Vec<_> = inputs
                    .iter()
                    .filter_map(|v| origins.get(v).copied())
                    .collect();
                let mut route_edges = Vec::new();
                if gate.as_ref().is_some_and(|g| g.num_qubits() == 2) {
                    if inputs.len() != 2
                        || quantum_inputs.len() != 2
                        || ctx.ops[key].results.len() != 2
                    {
                        return Err(format!("{name} has unsupported routing operands/results"));
                    }
                    let (a, b) = (quantum_inputs[0], quantum_inputs[1]);
                    if a == b {
                        return Err("two-qubit gate aliases the same physical wire".into());
                    }
                    for (attr, wire) in [("qubit0", a), ("qubit1", b)] {
                        if ctx.ops[key]
                            .attrs
                            .get_integer(attr)
                            .is_some_and(|v| v < 0 || v as usize != wire)
                        {
                            return Err(format!("{name}: {attr} disagrees with SSA wire {wire}"));
                        }
                    }
                    if !self.topology.are_connected(a, b) {
                        let path = self
                            .topology
                            .shortest_path(a, b)
                            .ok_or("no route in target topology")?;
                        // Stop before the target: the control only needs to be
                        // adjacent, not swapped into the target's position.
                        route_edges = path[..path.len() - 1]
                            .windows(2)
                            .map(|w| (w[0], w[1]))
                            .collect();
                        for &(from, to) in &route_edges {
                            emit_swap(
                                ctx,
                                block_key,
                                from,
                                to,
                                &mut current,
                                &mut origins,
                                &mut aliases,
                                &mut rewritten,
                            )?;
                            inserted += 1;
                        }
                        let moved = path[path.len() - 2];
                        ctx.ops[key].inputs = vec![current[moved], current[b]];
                        ctx.ops[key]
                            .attrs
                            .set("qubit0", Attribute::Integer(moved as i64));
                        ctx.ops[key]
                            .attrs
                            .set("qubit1", Attribute::Integer(b as i64));
                    }
                }
                rewritten.push(key);
                let results = ctx.ops[key].results.clone();
                let gate_inputs = ctx.ops[key].inputs.clone();
                for (index, &result) in results.iter().enumerate() {
                    if ctx
                        .value_type(result)
                        .is_some_and(|ty| ctx.is_qubit_type(ty))
                    {
                        let wire = gate_inputs
                            .get(index)
                            .and_then(|input| origins.get(input))
                            .copied()
                            .ok_or_else(|| format!("cannot determine output wire for {name}"))?;
                        origins.insert(result, wire);
                        current[wire] = result;
                    }
                }
                if !route_edges.is_empty() {
                    for &(from, to) in route_edges.iter().rev() {
                        emit_swap(
                            ctx,
                            block_key,
                            from,
                            to,
                            &mut current,
                            &mut origins,
                            &mut aliases,
                            &mut rewritten,
                        )?;
                        inserted += 1;
                    }
                    // Original results denote the original logical operands,
                    // not the temporary physical placement at the routed gate.
                    for (&result, &wire) in results.iter().zip(&quantum_inputs) {
                        if result != current[wire] {
                            aliases.insert(result, current[wire]);
                        }
                    }
                }
            }
            ctx.blocks[block_key].ops = rewritten;
        }
        Ok(inserted)
    }
}

fn resolve_alias(mut value: ValueKey, aliases: &HashMap<ValueKey, ValueKey>) -> ValueKey {
    while let Some(&next) = aliases.get(&value) {
        value = next;
    }
    value
}

#[allow(clippy::too_many_arguments)]
fn emit_swap(
    ctx: &mut Context,
    block: lift_core::blocks::BlockKey,
    a: usize,
    b: usize,
    current: &mut [ValueKey],
    origins: &mut HashMap<ValueKey, usize>,
    aliases: &mut HashMap<ValueKey, ValueKey>,
    rewritten: &mut Vec<OpKey>,
) -> Result<(), String> {
    let inputs = vec![
        *current
            .get(a)
            .ok_or("routing needs an undeclared intermediate qubit")?,
        *current
            .get(b)
            .ok_or("routing needs an undeclared intermediate qubit")?,
    ];
    let types = inputs.iter().map(|key| ctx.values[*key].ty).collect();
    let mut attrs = Attributes::new();
    attrs.set("qubit0", Attribute::Integer(a as i64));
    attrs.set("qubit1", Attribute::Integer(b as i64));
    let (key, results) = ctx.create_op(
        "quantum.swap",
        "quantum",
        inputs.clone(),
        types,
        attrs,
        Location::unknown(),
    );
    ctx.ops[key].parent_block = Some(block);
    rewritten.push(key);
    for (index, wire) in [a, b].into_iter().enumerate() {
        // SSA results identify physical wires; future logical uses of the
        // input state follow the opposite SWAP output.
        aliases.insert(inputs[index], results[1 - index]);
        origins.insert(results[index], wire);
        current[wire] = results[index];
    }
    Ok(())
}

impl Default for RealRouting {
    fn default() -> Self {
        Self::new(DeviceTopology::linear(8))
    }
}

impl Pass for RealRouting {
    fn name(&self) -> &str {
        "real-routing"
    }
    fn run(&self, ctx: &mut Context, _cache: &mut AnalysisCache) -> PassResult {
        let before = ctx.clone();
        let result = self.route(ctx).and_then(|count| {
            lift_core::verifier::verify(ctx)
                .map_err(|errors| format!("invalid routed IR: {errors:?}"))?;
            Ok(count)
        });
        match result {
            Ok(0) => PassResult::Unchanged,
            Ok(_) => PassResult::Changed,
            Err(error) => {
                *ctx = before;
                PassResult::Error(error)
            }
        }
    }
    fn invalidates(&self) -> Vec<&str> {
        vec!["analysis", "quantum_analysis"]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lift_core::attributes::{Attribute, Attributes};
    use lift_core::values::ValueKey;

    fn build_ctx() -> (Context, lift_core::blocks::BlockKey, Vec<ValueKey>) {
        let mut ctx = Context::new();
        let qubit = ctx.make_qubit_type();
        let block = ctx.create_block();
        let q0 = ctx.create_block_arg(block, qubit);
        let _q1 = ctx.create_block_arg(block, qubit);
        let _q2 = ctx.create_block_arg(block, qubit);
        let q1 = ctx.create_block_arg(block, qubit);
        (ctx, block, vec![q0, q1])
    }

    /// CX between logical 0 and 3 on a 4-qubit linear topology (0-1-2-3).
    /// Distance 3 -> two forward SWAPs and two to restore output placement.
    #[test]
    fn test_inserts_swaps_for_distant_gate() {
        let (mut ctx, block, qubits) = build_ctx();
        let qty = ctx.make_qubit_type();
        let mut attrs = Attributes::new();
        attrs.set("qubit0", Attribute::Integer(0));
        attrs.set("qubit1", Attribute::Integer(3));
        let (cx, _) = ctx.create_op(
            "quantum.cx",
            "quantum",
            qubits,
            vec![qty, qty],
            attrs,
            Location::unknown(),
        );
        ctx.add_op_to_block(block, cx);

        let topology = DeviceTopology::linear(4);
        let pass = RealRouting::new(topology);
        let result = pass.run(&mut ctx, &mut AnalysisCache::new());
        assert!(result.changed());

        let swap_count = ctx
            .ops
            .values()
            .filter(|op| ctx.strings.resolve(op.name) == "quantum.swap")
            .count();
        assert_eq!(swap_count, 4);
    }

    /// All-to-all connectivity requires no SWAPs.
    #[test]
    fn test_no_swaps_for_connected_gate() {
        let (mut ctx, block, qubits) = build_ctx();
        let qty = ctx.make_qubit_type();
        let mut attrs = Attributes::new();
        attrs.set("qubit0", Attribute::Integer(0));
        attrs.set("qubit1", Attribute::Integer(3));
        let (cx, _) = ctx.create_op(
            "quantum.cx",
            "quantum",
            qubits,
            vec![qty, qty],
            attrs,
            Location::unknown(),
        );
        ctx.add_op_to_block(block, cx);

        let topology = DeviceTopology::all_to_all(4);
        let pass = RealRouting::new(topology);
        let result = pass.run(&mut ctx, &mut AnalysisCache::new());
        assert_eq!(result, PassResult::Unchanged);
    }
}
