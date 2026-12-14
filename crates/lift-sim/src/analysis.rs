use lift_core::blocks::BlockKey;
use lift_core::context::Context;
use lift_core::types::{CoreType, TensorTypeInfo, TypeData};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AnalysisReport {
    pub total_flops: u64,
    pub total_memory_bytes: u64,
    pub peak_memory_bytes: u64,
    /// Sum of all tensor values, independent of overlapping lifetimes.
    pub total_tensor_storage_bytes: u64,
    /// False if any metric is partial, dynamic, overflowing or unsupported.
    pub estimates_complete: bool,
    pub num_ops: usize,
    pub num_tensor_ops: usize,
    pub num_quantum_ops: usize,
    pub num_hybrid_ops: usize,
    pub op_breakdown: std::collections::HashMap<String, usize>,
    pub warnings: Vec<String>,
}

pub fn analyze_module(ctx: &Context) -> AnalysisReport {
    let mut report = AnalysisReport::default();

    for (_op_key, op) in &ctx.ops {
        report.num_ops += 1;
        let op_name = ctx.strings.resolve(op.name).to_string();
        let dialect = ctx.strings.resolve(op.dialect).to_string();

        *report.op_breakdown.entry(op_name.clone()).or_insert(0) += 1;

        match dialect.as_str() {
            "tensor" => {
                report.num_tensor_ops += 1;
                // Compute FLOPS for tensor ops
                let input_infos: Vec<&TensorTypeInfo> = op
                    .inputs
                    .iter()
                    .filter_map(|&v| ctx.get_value(v))
                    .filter_map(|v| ctx.get_tensor_info(v.ty))
                    .collect();

                if let Some(tensor_op) = lift_tensor::TensorOp::from_name(&op_name) {
                    let input_refs: Vec<&TensorTypeInfo> = input_infos.to_vec();
                    if let Some(flops) = lift_tensor::ShapeInference::compute_flops(
                        &tensor_op,
                        &input_refs,
                        Some(&op.attrs),
                    ) {
                        report.total_flops =
                            add_estimate(report.total_flops, flops, "FLOPs", &mut report.warnings);
                    } else {
                        report.warnings.push(format!("FLOPs unavailable for {op_name}: unsupported, dynamic or overflowing dimensions"));
                    }
                    if let Some(mem) = lift_tensor::ShapeInference::compute_memory_bytes(
                        &tensor_op,
                        &input_refs,
                        Some(&op.attrs),
                    ) {
                        report.total_memory_bytes = add_estimate(
                            report.total_memory_bytes,
                            mem,
                            "memory traffic",
                            &mut report.warnings,
                        );
                    } else {
                        report.warnings.push(format!("Memory traffic unavailable for {op_name}: unsupported, dynamic or overflowing dimensions"));
                    }
                }
            }
            "quantum" => {
                report.num_quantum_ops += 1;
            }
            "hybrid" => {
                report.num_hybrid_ops += 1;
            }
            _ => {}
        }
    }

    report.total_tensor_storage_bytes = estimate_peak_memory(ctx, &mut report.warnings);
    report.peak_memory_bytes =
        estimate_live_peak(ctx, report.total_tensor_storage_bytes, &mut report.warnings);
    report.estimates_complete = report.warnings.is_empty();
    report
}

fn add_estimate(total: u64, next: u64, label: &str, warnings: &mut Vec<String>) -> u64 {
    total.checked_add(next).unwrap_or_else(|| {
        warnings.push(format!(
            "{label} total overflowed; reported value is saturated"
        ));
        u64::MAX
    })
}

fn estimate_peak_memory(ctx: &Context, warnings: &mut Vec<String>) -> u64 {
    let mut total: u64 = 0;
    for (_val_key, val) in &ctx.values {
        if let CoreType::Opaque {
            data: TypeData::Tensor(info),
            ..
        } = ctx.resolve_type(val.ty)
        {
            if let Some(bytes) = tensor_size_bytes(info) {
                total = add_estimate(total, bytes as u64, "tensor storage", warnings);
            } else {
                warnings
                    .push("Tensor storage unavailable: dynamic or overflowing dimensions".into());
            }
        }
    }
    total
}

fn tensor_size_bytes(info: &TensorTypeInfo) -> Option<usize> {
    let mut count = 1usize;
    for dim in &info.shape {
        count = count.checked_mul(dim.static_value()?)?;
    }
    count.checked_mul(info.dtype.byte_size())
}

/// Materialized-value model: caller-owned inputs remain resident, produced
/// buffers are freed after their last use, and each function runs separately.
fn estimate_live_peak(ctx: &Context, fallback: u64, warnings: &mut Vec<String>) -> u64 {
    use std::collections::{HashMap, HashSet};
    let mut peak = 0;
    let mut seen = 0;
    for function in ctx.modules.iter().flat_map(|m| &m.functions) {
        let Some(region) = function.body.and_then(|r| ctx.regions.get(r)) else {
            continue;
        };
        if region.blocks.len() != 1 {
            warnings.push("Live-memory estimate unavailable for multi-block functions; using total storage upper bound".into());
            return fallback;
        }
        let block = &ctx.blocks[region.blocks[0]];
        seen += block.ops.len();
        let size = |key| {
            ctx.values
                .get(key)
                .and_then(|v| ctx.get_tensor_info(v.ty))
                .and_then(tensor_size_bytes)
                .unwrap_or(0) as u64
        };
        let mut last = HashMap::new();
        for (index, &key) in block.ops.iter().enumerate() {
            for &input in &ctx.ops[key].inputs {
                last.insert(input, index);
            }
        }
        let args: HashSet<_> = block.args.iter().copied().collect();
        let mut live = 0;
        for &arg in &block.args {
            live = add_estimate(live, size(arg), "live tensor storage", warnings);
        }
        peak = peak.max(live);
        for (index, &key) in block.ops.iter().enumerate() {
            let op = &ctx.ops[key];
            if !op.regions.is_empty() {
                warnings.push("Live-memory estimate unavailable for nested regions; using total storage upper bound".into());
                return fallback;
            }
            for &value in &op.results {
                live = add_estimate(live, size(value), "live tensor storage", warnings);
            }
            peak = peak.max(live);
            let expired: HashSet<_> = op
                .inputs
                .iter()
                .filter(|v| !args.contains(v) && last.get(v) == Some(&index))
                .chain(op.results.iter().filter(|v| !last.contains_key(v)))
                .copied()
                .collect();
            for value in expired {
                live = live.saturating_sub(size(value));
            }
        }
    }
    if seen != ctx.ops.len() {
        warnings.push("Live-memory estimate unavailable for detached operations; using total storage upper bound".into());
        fallback
    } else {
        peak
    }
}

pub fn analyze_block(ctx: &Context, block_key: BlockKey) -> AnalysisReport {
    let mut report = AnalysisReport::default();

    if let Some(block) = ctx.get_block(block_key) {
        for &op_key in &block.ops {
            report.num_ops += 1;
            if let Some(op) = ctx.get_op(op_key) {
                let op_name = ctx.strings.resolve(op.name).to_string();
                *report.op_breakdown.entry(op_name).or_insert(0) += 1;
            }
        }
    }

    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty_analysis() {
        let ctx = Context::new();
        let report = analyze_module(&ctx);
        assert_eq!(report.num_ops, 0);
        assert_eq!(report.total_flops, 0);
    }
}
