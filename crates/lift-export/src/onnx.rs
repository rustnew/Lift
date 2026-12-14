//! Checked, single-function ONNX interchange. Unsupported semantics are errors.
use lift_core::{
    attributes::{Attribute, Attributes},
    types::{DataType, Dimension, MemoryLayout, TypeId},
    Context,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum OnnxExportError {
    #[error("Unsupported ONNX operation or semantics: {0}")]
    UnsupportedOp(String),
    #[error("ONNX export: {0}")]
    General(String),
}

#[derive(Debug)]
pub struct OnnxExporter {
    opset_version: i64,
}
impl Default for OnnxExporter {
    fn default() -> Self {
        Self::new()
    }
}
impl OnnxExporter {
    pub fn new() -> Self {
        Self { opset_version: 21 }
    }
    pub fn with_opset(mut self, version: i64) -> Self {
        self.opset_version = version;
        self
    }
    pub fn export(&self, ctx: &Context) -> Result<String, OnnxExportError> {
        Ok(text_message(&self.model(ctx)?, 0))
    }
    pub fn export_json(&self, ctx: &Context) -> Result<String, OnnxExportError> {
        serde_json::to_string_pretty(&self.model(ctx)?)
            .map_err(|e| OnnxExportError::General(e.to_string()))
    }
    /// Standard binary ModelProto, loadable directly by ONNX Runtime.
    pub fn export_binary(&self, ctx: &Context) -> Result<Vec<u8>, OnnxExportError> {
        Ok(encode(&self.model(ctx)?, Message::Model))
    }
    fn model(&self, ctx: &Context) -> Result<Value, OnnxExportError> {
        let normalized = crate::expand_tensor_fusions(ctx).map_err(OnnxExportError::General)?;
        let ctx = &normalized;
        let fail = |s: &str| OnnxExportError::General(s.into());
        if self.opset_version != 21 {
            return Err(fail("only the validated opset 21 contract is supported"));
        }
        crate::validate_tensor_context(ctx).map_err(OnnxExportError::General)?;
        if ctx.modules.len() != 1 || ctx.modules[0].functions.len() != 1 {
            return Err(OnnxExportError::UnsupportedOp(
                "export requires exactly one module and one function".into(),
            ));
        }
        let func = &ctx.modules[0].functions[0];
        let region = func
            .body
            .and_then(|r| ctx.regions.get(r))
            .ok_or_else(|| fail("function body required"))?;
        if region.blocks.len() != 1 {
            return Err(fail("multi-block graphs are unsupported"));
        }
        let block = &ctx.blocks[region.blocks[0]];
        if block.ops.len() != ctx.ops.len() || ctx.regions.len() != 1 || ctx.blocks.len() != 1 {
            return Err(fail("detached or nested graph contents are unsupported"));
        }
        let fname = ctx.strings.resolve(func.name);
        let mut names = HashMap::new();
        let mut inputs = Vec::new();
        for (i, (&arg, &ty)) in block.args.iter().zip(&func.params).enumerate() {
            let name = format!("{fname}_input{i}");
            inputs.push(value_info(ctx, &name, ty)?);
            names.insert(arg, name);
        }
        let mut nodes = Vec::new();
        let mut outputs = Vec::new();
        let mut infos = Vec::new();
        for (i, &key) in block.ops.iter().enumerate() {
            let op = &ctx.ops[key];
            let name = ctx.op_name(key);
            let args = op
                .inputs
                .iter()
                .map(|v| {
                    names
                        .get(v)
                        .cloned()
                        .ok_or_else(|| fail("unresolved SSA producer"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            if name == "core.return" {
                for (&v, n) in op.inputs.iter().zip(&args) {
                    outputs.push(value_info(ctx, n, ctx.values[v].ty)?);
                }
                continue;
            }
            if op.results.len() != 1 {
                return Err(fail("tensor operation must have one result"));
            }
            let result = format!("{fname}_{i}_r0");
            infos.push(value_info(ctx, &result, ctx.values[op.results[0]].ty)?);
            let mut attrs = Vec::new();
            let kind = match name {
                "tensor.matmul" => "MatMul",
                "tensor.add" => "Add",
                "tensor.sub" => "Sub",
                "tensor.mul" => "Mul",
                "tensor.div" => "Div",
                "tensor.neg" => "Neg",
                "tensor.relu" => "Relu",
                "tensor.sigmoid" => "Sigmoid",
                "tensor.tanh" => "Tanh",
                "tensor.silu" => "SiLU",
                "tensor.softmax" => "Softmax",
                "tensor.conv2d" => "Conv",
                _ => return Err(OnnxExportError::UnsupportedOp(name.into())),
            };
            let allowed: &[&str] = match kind {
                "Conv" => &["stride", "padding", "dilation", "groups"],
                "Softmax" => &["axis"],
                _ => &[],
            };
            if op.attrs.iter().any(|(k, _)| !allowed.contains(&k.as_str())) {
                return Err(OnnxExportError::UnsupportedOp(format!(
                    "unhandled attributes on {name}"
                )));
            }
            // Operator support is qualified for floating tensors. Identity
            // graphs still preserve every representable element type exactly.
            for &v in op.inputs.iter().chain(&op.results) {
                if ctx
                    .get_tensor_info(ctx.values[v].ty)
                    .is_some_and(|t| t.shape.iter().any(|d| d.static_value().is_none()))
                {
                    return Err(OnnxExportError::UnsupportedOp(
                        "computational export currently requires static shapes".into(),
                    ));
                }
                if !matches!(
                    ctx.get_tensor_info(ctx.values[v].ty).map(|t| t.dtype),
                    Some(DataType::FP32 | DataType::FP64)
                ) {
                    return Err(OnnxExportError::UnsupportedOp(format!(
                        "{name} requires f32/f64"
                    )));
                }
            }
            if kind == "Conv" {
                for (src, dst, default, count) in [
                    ("stride", "strides", 1, 2),
                    ("padding", "pads", 0, 4),
                    ("dilation", "dilations", 1, 2),
                ] {
                    let n = integer(&op.attrs, src, default)?;
                    if n < 0 || (src != "padding" && n == 0) {
                        return Err(fail("invalid convolution parameter"));
                    }
                    attrs.push(json!({"name":dst,"type":7,"ints":vec![n.to_string();count]}));
                }
                let groups = integer(&op.attrs, "groups", 1)?;
                if groups != 1 {
                    return Err(OnnxExportError::UnsupportedOp("grouped convolution".into()));
                }
                attrs.push(json!({"name":"group","type":2,"i":groups.to_string()}));
            }
            if kind == "Softmax" {
                let axis = integer(&op.attrs, "axis", -1)?;
                let rank = ctx
                    .get_tensor_info(ctx.values[op.inputs[0]].ty)
                    .unwrap()
                    .shape
                    .len() as i64;
                if axis < -rank || axis >= rank {
                    return Err(fail("softmax axis is out of range"));
                }
                attrs.push(json!({"name":"axis","type":2,"i":axis.to_string()}));
            }
            let node_name = format!("{fname}_{i}");
            if kind == "SiLU" {
                let tmp = format!("{node_name}_sigmoid");
                nodes.push(json!({"name":format!("{node_name}_sigmoid"),"opType":"Sigmoid","input":args,"output":[tmp]}));
                nodes.push(json!({"name":node_name,"opType":"Mul","input":[args[0],tmp],"output":[result]}));
            } else {
                nodes.push(json!({"name":node_name,"opType":kind,"input":args,"output":[result],"attribute":attrs}));
            }
            names.insert(op.results[0], result);
        }
        if outputs.is_empty() {
            return Err(fail("at least one graph output is required"));
        }
        Ok(
            json!({"irVersion":"10","producerName":"LIFT","producerVersion":env!("CARGO_PKG_VERSION"),
            "opsetImport":[{"domain":"","version":self.opset_version.to_string()}],
            "graph":{"name":ctx.strings.resolve(ctx.modules[0].name),"node":nodes,"input":inputs,"output":outputs,"valueInfo":infos}}),
        )
    }
}
fn integer(attrs: &Attributes, key: &str, default: i64) -> Result<i64, OnnxExportError> {
    match attrs.get(key) {
        None => Ok(default),
        Some(Attribute::Integer(n)) => Ok(*n),
        _ => Err(OnnxExportError::General(format!(
            "{key} must be an integer"
        ))),
    }
}
fn value_info(ctx: &Context, name: &str, ty: TypeId) -> Result<Value, OnnxExportError> {
    let info = ctx
        .get_tensor_info(ty)
        .ok_or_else(|| OnnxExportError::UnsupportedOp("tensor type required".into()))?;
    if !matches!(info.layout, MemoryLayout::Contiguous | MemoryLayout::NCHW) {
        return Err(OnnxExportError::UnsupportedOp(
            "non-contiguous/NCHW tensor layout".into(),
        ));
    }
    let dtype = match info.dtype {
        DataType::FP32 => 1,
        DataType::UINT8 => 2,
        DataType::INT8 => 3,
        DataType::INT16 => 5,
        DataType::INT32 => 6,
        DataType::INT64 | DataType::Index => 7,
        DataType::Bool => 9,
        DataType::FP16 => 10,
        DataType::FP64 => 11,
        DataType::BF16 => 16,
        DataType::FP8E4M3 => 17,
        DataType::FP8E5M2 => 19,
        DataType::INT4 => 22,
        DataType::INT2 => {
            return Err(OnnxExportError::UnsupportedOp(
                "ONNX opset 21 has no INT2 tensor type".into(),
            ))
        }
    };
    let dims = info
        .shape
        .iter()
        .map(|d| match d {
            Dimension::Constant(n) => i64::try_from(*n)
                .map(|n| json!({"dimValue":n.to_string()}))
                .map_err(|_| OnnxExportError::General("dimension exceeds i64".into())),
            Dimension::Symbolic(s) => Ok(json!({"dimParam":s})),
            Dimension::Product(_) => {
                Err(OnnxExportError::UnsupportedOp("product dimension".into()))
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(json!({"name":name,"type":{"tensorType":{"elemType":dtype,"shape":{"dim":dims}}}}))
}

fn field_name(key: &str) -> &str {
    match key {
        "irVersion" => "ir_version",
        "producerName" => "producer_name",
        "producerVersion" => "producer_version",
        "opsetImport" => "opset_import",
        "opType" => "op_type",
        "valueInfo" => "value_info",
        "tensorType" => "tensor_type",
        "elemType" => "elem_type",
        "dimValue" => "dim_value",
        "dimParam" => "dim_param",
        _ => key,
    }
}
fn text_message(value: &Value, level: usize) -> String {
    let mut out = String::new();
    for (key, value) in value.as_object().unwrap() {
        let values = if let Value::Array(a) = value {
            a.clone()
        } else {
            vec![value.clone()]
        };
        for v in values {
            let pad = " ".repeat(level);
            let field = field_name(key);
            if v.is_object() {
                out.push_str(&format!(
                    "{pad}{field} {{\n{}{pad}}}\n",
                    text_message(&v, level + 2)
                ));
            } else {
                let scalar = if matches!(
                    key.as_str(),
                    "irVersion" | "version" | "dimValue" | "i" | "ints"
                ) {
                    v.as_str().unwrap().to_string()
                } else {
                    v.to_string()
                };
                out.push_str(&format!("{pad}{field}: {scalar}\n"));
            }
        }
    }
    out
}

// Minimal ModelProto wire encoder. Field numbers are ONNX's published protobuf
// schema; the external checker/runtime tests validate the emitted wire format.
#[derive(Clone, Copy)]
enum Message {
    Model,
    Graph,
    Node,
    Attribute,
    Info,
    Type,
    TensorType,
    Shape,
    Dim,
    Opset,
}
fn encode(value: &Value, kind: Message) -> Vec<u8> {
    let mut out = Vec::new();
    for (key, v) in value.as_object().unwrap() {
        let (number, child, integer) = match (kind, key.as_str()) {
            (Message::Model, "irVersion") => (1, None, true),
            (Message::Model, "producerName") => (2, None, false),
            (Message::Model, "producerVersion") => (3, None, false),
            (Message::Model, "graph") => (7, Some(Message::Graph), false),
            (Message::Model, "opsetImport") => (8, Some(Message::Opset), false),
            (Message::Graph, "node") => (1, Some(Message::Node), false),
            (Message::Graph, "name") => (2, None, false),
            (Message::Graph, "input") => (11, Some(Message::Info), false),
            (Message::Graph, "output") => (12, Some(Message::Info), false),
            (Message::Graph, "valueInfo") => (13, Some(Message::Info), false),
            (Message::Node, "input") => (1, None, false),
            (Message::Node, "output") => (2, None, false),
            (Message::Node, "name") => (3, None, false),
            (Message::Node, "opType") => (4, None, false),
            (Message::Node, "attribute") => (5, Some(Message::Attribute), false),
            (Message::Attribute, "name") => (1, None, false),
            (Message::Attribute, "i") => (3, None, true),
            (Message::Attribute, "ints") => (8, None, true),
            (Message::Attribute, "type") => (20, None, true),
            (Message::Info, "name") => (1, None, false),
            (Message::Info, "type") => (2, Some(Message::Type), false),
            (Message::Type, "tensorType") => (1, Some(Message::TensorType), false),
            (Message::TensorType, "elemType") => (1, None, true),
            (Message::TensorType, "shape") => (2, Some(Message::Shape), false),
            (Message::Shape, "dim") => (1, Some(Message::Dim), false),
            (Message::Dim, "dimValue") => (1, None, true),
            (Message::Dim, "dimParam") => (2, None, false),
            (Message::Opset, "domain") => (1, None, false),
            (Message::Opset, "version") => (2, None, true),
            _ => unreachable!("internal ONNX field {key}"),
        };
        let list = if let Value::Array(a) = v {
            a.clone()
        } else {
            vec![v.clone()]
        };
        for v in list {
            varint((number << 3) | if integer { 0 } else { 2 }, &mut out);
            if integer {
                let n = v
                    .as_i64()
                    .unwrap_or_else(|| v.as_str().unwrap().parse().unwrap());
                varint(n as u64, &mut out);
            } else {
                let bytes = if let Some(child) = child {
                    encode(&v, child)
                } else {
                    v.as_str().unwrap().as_bytes().to_vec()
                };
                varint(bytes.len() as u64, &mut out);
                out.extend(bytes);
            }
        }
    }
    out
}
fn varint(mut n: u64, out: &mut Vec<u8>) {
    while n >= 128 {
        out.push((n as u8 & 127) | 128);
        n >>= 7;
    }
    out.push(n as u8);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_onnx_export_empty() {
        let ctx = Context::new();
        let exporter = OnnxExporter::new();
        let result = exporter.export(&ctx);
        assert!(result.is_err());
    }

    #[test]
    fn test_onnx_json_export_empty() {
        let ctx = Context::new();
        let exporter = OnnxExporter::new();
        let result = exporter.export_json(&ctx);
        assert!(result.is_err());
    }

    #[test]
    fn test_onnx_with_context() {
        let model = lift_core::model_builder::ModelBuilder::new("test_onnx")
            .function("forward")
            .param(
                "x",
                lift_core::model_builder::tensor(&[1, 784], DataType::FP32),
            )
            .param(
                "w",
                lift_core::model_builder::tensor_2d(784, 10, DataType::FP32),
            )
            .op(
                "tensor.matmul",
                &["x", "w"],
                "out",
                lift_core::model_builder::tensor(&[1, 10], DataType::FP32),
            )
            .returns("out")
            .done();

        let ctx = model.build_context();
        let exporter = OnnxExporter::new();

        let pbtxt = exporter.export(&ctx).unwrap();
        assert!(pbtxt.contains("MatMul"));
        assert!(pbtxt.contains("test_onnx"));
        assert!(pbtxt.contains("opset_import"));
        assert!(
            pbtxt.contains("output {\n    name: \"forward_0_r0\""),
            "{pbtxt}"
        );
        assert!(
            pbtxt.contains("value_info {\n    name: \"forward_0_r0\""),
            "{pbtxt}"
        );

        let json = exporter.export_json(&ctx).unwrap();
        assert!(json.contains("MatMul"));
        assert!(json.contains("test_onnx"));
        assert!(json.contains("\"name\": \"forward_0_r0\""), "{json}");
        assert!(!json.contains("\"name\": \"forward_output0\""), "{json}");
    }

    /// Regression test: `tensor.silu` used to export as a bare `Sigmoid`
    /// node, computing sigmoid(x) instead of SiLU(x) = x*sigmoid(x) — a
    /// different function at every input (e.g. silu(0)=0 vs sigmoid(0)=0.5).
    /// It must now expand to a Sigmoid node feeding a Mul node.
    #[test]
    fn test_silu_expands_to_sigmoid_and_mul() {
        let model = lift_core::model_builder::ModelBuilder::new("silu_test")
            .function("forward")
            .param(
                "x",
                lift_core::model_builder::tensor(&[1, 10], DataType::FP32),
            )
            .op(
                "tensor.silu",
                &["x"],
                "out",
                lift_core::model_builder::tensor(&[1, 10], DataType::FP32),
            )
            .returns("out")
            .done();

        let ctx = model.build_context();
        let exporter = OnnxExporter::new();

        let pbtxt = exporter.export(&ctx).unwrap();
        assert!(
            pbtxt.contains("op_type: \"Sigmoid\""),
            "SiLU must emit a Sigmoid node: {pbtxt}"
        );
        assert!(
            pbtxt.contains("op_type: \"Mul\""),
            "SiLU must emit a Mul node to compute x * sigmoid(x): {pbtxt}"
        );

        let json = exporter.export_json(&ctx).unwrap();
        assert!(json.contains("\"opType\": \"Sigmoid\""), "{json}");
        assert!(json.contains("\"opType\": \"Mul\""), "{json}");
    }
}
