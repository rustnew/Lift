//! Executable CPU lowering for a checked static, contiguous f32/f64 subset.
//! C ABI: int function(const void *inputs..., void *output). Zero is success;
//! one is allocation failure. Output must not alias inputs. Link cpu_runtime.c.
use lift_core::{
    types::{DataType, MemoryLayout, TensorTypeInfo},
    values::ValueKey,
    Context,
};
use std::{
    collections::{HashMap, HashSet},
    fmt::Write,
};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum LlvmExportError {
    #[error("Unsupported LLVM lowering: {0}")]
    UnsupportedOp(String),
    #[error("LLVM export: {0}")]
    General(String),
}
#[derive(Debug, Default)]
pub struct LlvmExporter;
impl LlvmExporter {
    pub fn new() -> Self {
        Self
    }
    pub fn export(&self, ctx: &Context) -> Result<String, LlvmExportError> {
        let normalized = crate::expand_tensor_fusions(ctx).map_err(LlvmExportError::General)?;
        let ctx = &normalized;
        crate::validate_tensor_context(ctx).map_err(LlvmExportError::General)?;
        let fail = |s: &str| LlvmExportError::UnsupportedOp(s.into());
        if ctx.modules.len() != 1 || ctx.modules[0].functions.is_empty() {
            return Err(fail("one nonempty module required"));
        }
        let mut out=String::from("; LIFT checked CPU tensor lowering; link crates/lift-export/runtime/cpu_runtime.c\n; ABI: i32 function(input pointers..., output pointer), 0=success, 1=allocation failure\ndeclare ptr @malloc(i64)\ndeclare void @free(ptr)\ndeclare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1 immarg)\n");
        for suffix in ["f32", "f64"] {
            writeln!(out,"declare void @lift_rt_binary_{suffix}(ptr, ptr, ptr, i64, i64, i32)\ndeclare void @lift_rt_unary_{suffix}(ptr, ptr, i64, i64, i32)\ndeclare void @lift_rt_matmul_{suffix}(ptr, ptr, ptr, i64, i64, i64)").unwrap();
        }
        let mut symbols = HashSet::new();
        let mut visited = 0;
        for func in &ctx.modules[0].functions {
            let name = ctx.strings.resolve(func.name);
            if name.is_empty()
                || !name.bytes().enumerate().all(|(i, b)| {
                    b.is_ascii_alphabetic() || b == b'_' || (i > 0 && b.is_ascii_digit())
                })
                || !symbols.insert(name)
                || [
                    "malloc", "calloc", "realloc", "free", "memcpy", "memmove", "memset", "exp",
                    "expf", "tanh", "tanhf",
                ]
                .contains(&name)
                || name.starts_with("lift_rt_")
            {
                return Err(fail("invalid, duplicate or reserved function name"));
            }
            let region = func
                .body
                .and_then(|r| ctx.regions.get(r))
                .ok_or_else(|| fail("function body required"))?;
            if region.blocks.len() != 1 || func.returns.len() != 1 {
                return Err(fail("single block and single tensor return required"));
            }
            let block = &ctx.blocks[region.blocks[0]];
            visited += block.ops.len();
            let info = |key: ValueKey| -> Result<&TensorTypeInfo, LlvmExportError> {
                let t = ctx
                    .get_tensor_info(ctx.values[key].ty)
                    .ok_or_else(|| fail("tensor value required"))?;
                if !matches!(t.dtype, DataType::FP32 | DataType::FP64)
                    || t.layout != MemoryLayout::Contiguous
                {
                    return Err(fail("contiguous f32/f64 tensor required"));
                }
                count(t)?
                    .checked_mul(t.dtype.byte_size() as u64)
                    .filter(|bytes| *bytes <= i64::MAX as u64)
                    .ok_or_else(|| fail("tensor byte size exceeds the 64-bit pointer range"))?;
                Ok(t)
            };
            let mut pointers = HashMap::new();
            for (i, &arg) in block.args.iter().enumerate() {
                info(arg)?;
                pointers.insert(arg, format!("%arg{i}"));
            }
            let mut size = 0u64;
            let mut offsets = HashMap::new();
            for &key in &block.ops {
                let op = &ctx.ops[key];
                if !op.regions.is_empty() {
                    return Err(fail("nested regions"));
                }
                if ctx.op_name(key) == "core.return" {
                    continue;
                }
                if op.results.len() != 1 {
                    return Err(fail("one result per tensor operation required"));
                }
                let t = info(op.results[0])?;
                offsets.insert(key, size);
                size = size
                    .checked_add(
                        count(t)?
                            .checked_mul(t.dtype.byte_size() as u64)
                            .ok_or_else(|| fail("buffer size overflow"))?,
                    )
                    .ok_or_else(|| fail("scratch size overflow"))?;
                if size > i64::MAX as u64 {
                    return Err(fail("scratch size exceeds pointer range"));
                }
            }
            write!(out, "\ndefine i32 @{name}(").unwrap();
            for i in 0..func.params.len() {
                write!(out, "ptr %arg{i}, ").unwrap();
            }
            writeln!(out,"ptr %output) {{\nentry:\n  %arena = call ptr @malloc(i64 {})\n  %oom = icmp eq ptr %arena, null\n  br i1 %oom, label %failure, label %compute\nfailure:\n  ret i32 1\ncompute:",size.max(1)).unwrap();
            for (i, &key) in block.ops.iter().enumerate() {
                let op = &ctx.ops[key];
                let name = ctx.op_name(key);
                let args = op
                    .inputs
                    .iter()
                    .map(|v| {
                        pointers
                            .get(v)
                            .cloned()
                            .ok_or_else(|| fail("unresolved SSA producer"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if name == "core.return" {
                    let bytes = count(info(op.inputs[0])?)?
                        .checked_mul(info(op.inputs[0])?.dtype.byte_size() as u64)
                        .unwrap();
                    writeln!(out,"  call void @llvm.memcpy.p0.p0.i64(ptr %output, ptr {}, i64 {bytes}, i1 false)\n  call void @free(ptr %arena)\n  ret i32 0",args[0]).unwrap();
                    continue;
                }
                if !op.attrs.is_empty() {
                    return Err(fail(&format!("unhandled attributes on {name}")));
                }
                let t = info(op.results[0])?;
                let n = count(t)?;
                let suffix = if t.dtype == DataType::FP32 {
                    "f32"
                } else {
                    "f64"
                };
                for &input in &op.inputs {
                    if info(input)?.dtype != t.dtype {
                        return Err(fail("mixed element types"));
                    }
                }
                let dst = format!("%r{i}");
                writeln!(
                    out,
                    "  {dst} = getelementptr i8, ptr %arena, i64 {}",
                    offsets[&key]
                )
                .unwrap();
                match name {
                    "tensor.add" | "tensor.sub" | "tensor.mul" | "tensor.div" => {
                        let a = info(op.inputs[0])?;
                        let b = info(op.inputs[1])?;
                        if a.shape != t.shape
                            || (b.shape != t.shape
                                && !(b.shape.len() == 1 && b.shape.last() == t.shape.last()))
                        {
                            return Err(fail(
                                "binary broadcast supports equal shapes or a last-axis RHS vector",
                            ));
                        }
                        let opcode = match name {
                            "tensor.add" => 0,
                            "tensor.sub" => 1,
                            "tensor.mul" => 2,
                            _ => 3,
                        };
                        writeln!(out,"  call void @lift_rt_binary_{suffix}(ptr {}, ptr {}, ptr {dst}, i64 {n}, i64 {}, i32 {opcode})",args[0],args[1],count(b)?).unwrap();
                    }
                    "tensor.matmul" => {
                        let a = info(op.inputs[0])?;
                        let b = info(op.inputs[1])?;
                        if a.shape.len() != 2 || b.shape.len() != 2 {
                            return Err(fail("matmul lowering supports rank two"));
                        }
                        writeln!(out,"  call void @lift_rt_matmul_{suffix}(ptr {}, ptr {}, ptr {dst}, i64 {}, i64 {}, i64 {})",args[0],args[1],a.shape[0].static_value().unwrap(),b.shape[1].static_value().unwrap(),a.shape[1].static_value().unwrap()).unwrap();
                    }
                    "tensor.relu" | "tensor.neg" | "tensor.sigmoid" | "tensor.tanh"
                    | "tensor.silu" | "tensor.softmax" => {
                        if name == "tensor.softmax" && t.shape.is_empty() {
                            return Err(fail("softmax requires a tensor axis"));
                        }
                        if info(op.inputs[0])?.shape != t.shape {
                            return Err(fail("unary result shape mismatch"));
                        }
                        let opcode = match name {
                            "tensor.relu" => 0,
                            "tensor.neg" => 1,
                            "tensor.sigmoid" => 2,
                            "tensor.tanh" => 3,
                            "tensor.silu" => 4,
                            _ => 5,
                        };
                        let width = t.shape.last().and_then(|d| d.static_value()).unwrap_or(1);
                        writeln!(out,"  call void @lift_rt_unary_{suffix}(ptr {}, ptr {dst}, i64 {n}, i64 {width}, i32 {opcode})",args[0]).unwrap();
                    }
                    _ => return Err(fail(name)),
                }
                pointers.insert(op.results[0], dst);
            }
            writeln!(out, "}}").unwrap();
        }
        if visited != ctx.ops.len() {
            return Err(fail("detached operations are unsupported"));
        }
        Ok(out)
    }
}
fn count(t: &TensorTypeInfo) -> Result<u64, LlvmExportError> {
    t.shape.iter().try_fold(1u64, |a, d| {
        let n = d.static_value().filter(|n| *n > 0).ok_or_else(|| {
            LlvmExportError::UnsupportedOp("positive static dimensions required".into())
        })?;
        a.checked_mul(n as u64)
            .ok_or_else(|| LlvmExportError::General("tensor element count overflow".into()))
    })
}
