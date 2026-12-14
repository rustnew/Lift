use lift_core::context::Context;
use lift_core::pass::{AnalysisCache, Pass, PassResult};
use std::collections::HashMap;

/// Common Subexpression Elimination (CSE): detects identical operations
/// with the same inputs and attributes, replacing duplicates with
/// references to the first occurrence.
#[derive(Debug)]
pub struct CommonSubexprElimination;

/// A fingerprint for an operation used to detect duplicates.
#[derive(Hash, PartialEq, Eq, Clone, Debug)]
struct OpFingerprint {
    name: String,
    inputs: Vec<lift_core::values::ValueKey>,
    result_types: Vec<lift_core::types::TypeId>,
    attrs_hash: String,
}

// In the absence of an effect interface, only explicitly known pure operations
// may be merged. Unknown, stateful, quantum and hybrid operations are barriers.
pub(crate) fn is_known_pure(name: &str) -> bool {
    matches!(
        name,
        "core.constant"
            | "tensor.constant"
            | "tensor.add"
            | "tensor.sub"
            | "tensor.mul"
            | "tensor.div"
            | "tensor.neg"
            | "tensor.matmul"
            | "tensor.fused_matmul_bias"
            | "tensor.fused_matmul_bias_relu"
            | "tensor.relu"
            | "tensor.gelu"
            | "tensor.silu"
            | "tensor.sigmoid"
            | "tensor.tanh"
    )
}

impl Pass for CommonSubexprElimination {
    fn name(&self) -> &str {
        "common-subexpr-elimination"
    }

    fn run(&self, ctx: &mut Context, _cache: &mut AnalysisCache) -> PassResult {
        let mut eliminated = 0usize;
        let mut ops_to_remove = Vec::new();

        let block_keys: Vec<_> = ctx.blocks.keys().collect();

        for block_key in block_keys {
            let op_list = match ctx.blocks.get(block_key) {
                Some(b) => b.ops.clone(),
                None => continue,
            };

            // Map from fingerprint -> first op's result values
            let mut seen: HashMap<OpFingerprint, Vec<lift_core::values::ValueKey>> = HashMap::new();

            for &op_key in &op_list {
                let fingerprint = match ctx.ops.get(op_key) {
                    Some(op) => {
                        let name_str = ctx.strings.resolve(op.name).to_string();
                        if !is_known_pure(&name_str) || !op.regions.is_empty() {
                            seen.clear();
                            continue;
                        }

                        // Skip ops with no results (nothing to deduplicate)
                        if op.results.is_empty() {
                            continue;
                        }

                        let Some(result_types) = op
                            .results
                            .iter()
                            .map(|r| ctx.values.get(*r).map(|v| v.ty))
                            .collect::<Option<Vec<_>>>()
                        else {
                            continue;
                        };

                        let attrs_str = format!("{:?}", op.attrs);
                        OpFingerprint {
                            name: name_str,
                            inputs: op.inputs.clone(),
                            result_types,
                            attrs_hash: attrs_str,
                        }
                    }
                    None => continue,
                };

                if let Some(existing_results) = seen.get(&fingerprint) {
                    // Found a duplicate - rewire users
                    let dup_results = match ctx.ops.get(op_key) {
                        Some(op) => op.results.clone(),
                        None => continue,
                    };

                    if dup_results.len() != existing_results.len() {
                        continue;
                    }

                    // Rewire all users of dup_results to use existing_results
                    let all_ops: Vec<_> = ctx.ops.keys().collect();
                    for &ok in &all_ops {
                        if ok == op_key {
                            continue;
                        }
                        if let Some(other) = ctx.ops.get_mut(ok) {
                            for inp in &mut other.inputs {
                                for (idx, dup_r) in dup_results.iter().enumerate() {
                                    if *inp == *dup_r {
                                        *inp = existing_results[idx];
                                    }
                                }
                            }
                        }
                    }

                    ops_to_remove.push(op_key);
                    eliminated += 1;
                } else {
                    let results = match ctx.ops.get(op_key) {
                        Some(op) => op.results.clone(),
                        None => continue,
                    };
                    seen.insert(fingerprint, results);
                }
            }

            // Remove from block
            if !ops_to_remove.is_empty() {
                if let Some(block) = ctx.blocks.get_mut(block_key) {
                    block.ops.retain(|op| !ops_to_remove.contains(op));
                }
            }
        }

        // Remove from slotmap
        for op_key in &ops_to_remove {
            if let Some(op) = ctx.ops.remove(*op_key) {
                for result in &op.results {
                    ctx.values.remove(*result);
                }
            }
        }

        if eliminated > 0 {
            tracing::info!(
                pass = "cse",
                eliminated = eliminated,
                "Common subexpression elimination applied"
            );
            PassResult::Changed
        } else {
            PassResult::Unchanged
        }
    }

    fn invalidates(&self) -> Vec<&str> {
        vec!["analysis"]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lift_core::attributes::Attributes;
    use lift_core::location::Location;

    fn op(
        ctx: &mut Context,
        block: lift_core::blocks::BlockKey,
        name: &str,
        inputs: Vec<lift_core::values::ValueKey>,
        ty: lift_core::types::TypeId,
    ) -> lift_core::values::ValueKey {
        let dialect = name.split('.').next().unwrap();
        let (key, results) = ctx.create_op(
            name,
            dialect,
            inputs,
            vec![ty],
            Attributes::new(),
            Location::unknown(),
        );
        ctx.add_op_to_block(block, key);
        results[0]
    }

    #[test]
    fn cse_keeps_operations_with_different_result_types() {
        let mut ctx = Context::new();
        let f32_ty = ctx.make_float_type(32);
        let f64_ty = ctx.make_float_type(64);
        let block = ctx.create_block();
        let arg = ctx.create_block_arg(block, f32_ty);
        let a = op(&mut ctx, block, "tensor.relu", vec![arg], f32_ty);
        let b = op(&mut ctx, block, "tensor.relu", vec![arg], f64_ty);
        assert_eq!(
            CommonSubexprElimination.run(&mut ctx, &mut AnalysisCache::new()),
            PassResult::Unchanged
        );
        assert!(ctx.values.contains_key(a) && ctx.values.contains_key(b));
    }

    #[test]
    fn cse_never_eliminates_calls_or_unknown_operations() {
        let mut ctx = Context::new();
        let ty = ctx.make_float_type(32);
        let block = ctx.create_block();
        for name in ["core.call", "custom.random"] {
            op(&mut ctx, block, name, vec![], ty);
            op(&mut ctx, block, name, vec![], ty);
        }
        assert_eq!(
            CommonSubexprElimination.run(&mut ctx, &mut AnalysisCache::new()),
            PassResult::Unchanged
        );
        assert_eq!(ctx.blocks[block].ops.len(), 4);
    }

    #[test]
    fn cse_still_eliminates_identical_pure_expressions() {
        let mut ctx = Context::new();
        let ty = ctx.make_float_type(32);
        let block = ctx.create_block();
        let arg = ctx.create_block_arg(block, ty);
        let a = op(&mut ctx, block, "tensor.relu", vec![arg], ty);
        let b = op(&mut ctx, block, "tensor.relu", vec![arg], ty);
        let user = op(&mut ctx, block, "tensor.add", vec![a, b], ty);
        assert_eq!(
            CommonSubexprElimination.run(&mut ctx, &mut AnalysisCache::new()),
            PassResult::Changed
        );
        assert!(!ctx.values.contains_key(b));
        let lift_core::values::DefSite::OpResult { op: user_op, .. } = ctx.values[user].def else {
            panic!("expected operation result")
        };
        assert_eq!(ctx.ops[user_op].inputs, vec![a, a]);
    }
}
