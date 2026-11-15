use std::collections::HashMap;

use lift_core::attributes::Attributes;
use lift_core::context::Context;
use lift_core::functions::FunctionData;
use lift_core::location::Location;
use lift_core::types::{CoreType, DataType, Dimension, MemoryLayout, TensorTypeInfo, TypeData};
use lift_tensor::{ShapeInference, TensorOp};
use serde_json::Value;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum OnnxImportError {
    #[error("Unsupported ONNX opset version: {0}")]
    UnsupportedOpset(i64),
    #[error("Unknown ONNX op: {0}")]
    UnknownOp(String),
    #[error("Import error: {0}")]
    General(String),
}

#[derive(Debug)]
pub struct OnnxImporter;

impl OnnxImporter {
    pub fn new() -> Self {
        Self
    }

    /// Import a restricted ONNX protobuf-JSON graph (FP32 MatMul, Add, Relu).
    /// Initializers, attributes and unsupported operators are rejected explicitly.
    /// The graph is validated in a temporary context before changing `ctx`.
    pub fn import_from_json(&self, ctx: &mut Context, json: &Value) -> Result<(), OnnxImportError> {
        let mut trial = Context::new();
        Self::build(&mut trial, json)?;
        Self::build(ctx, json)
    }

    fn build(ctx: &mut Context, json: &Value) -> Result<(), OnnxImportError> {
        let fail = |msg: &str| OnnxImportError::General(msg.to_string());
        if let Some(imports) = json.get("opsetImport") {
            let imports = imports
                .as_array()
                .ok_or_else(|| fail("Invalid opsetImport"))?;
            for import in imports {
                let domain = import.get("domain").and_then(Value::as_str).unwrap_or("");
                if domain.is_empty() || domain == "ai.onnx" {
                    let value = import
                        .get("version")
                        .ok_or_else(|| fail("Missing ONNX opset version"))?;
                    let version = value
                        .as_i64()
                        .or_else(|| value.as_str().and_then(|s| s.parse().ok()))
                        .ok_or_else(|| fail("Invalid ONNX opset version"))?;
                    if !(7..=21).contains(&version) {
                        return Err(OnnxImportError::UnsupportedOpset(version));
                    }
                }
            }
        }
        let graph = json
            .get("graph")
            .ok_or_else(|| fail("Missing 'graph' field"))?;
        let nodes = graph
            .get("node")
            .and_then(Value::as_array)
            .ok_or_else(|| fail("Missing 'node' array"))?;
        if graph
            .get("initializer")
            .and_then(Value::as_array)
            .is_some_and(|v| !v.is_empty())
        {
            return Err(fail("ONNX initializers are not supported"));
        }
        let inputs = graph
            .get("input")
            .and_then(Value::as_array)
            .ok_or_else(|| fail("Missing graph inputs"))?;
        let outputs = graph
            .get("output")
            .and_then(Value::as_array)
            .ok_or_else(|| fail("Missing graph outputs"))?;
        let module_name = graph.get("name").and_then(Value::as_str).unwrap_or("onnx");
        let module = ctx.create_module(module_name);
        let func_name = ctx.intern_string("forward");
        let region = ctx.create_region();
        let block = ctx.create_block();
        ctx.add_block_to_region(region, block);
        let mut values = HashMap::new();
        let mut param_types = Vec::new();
        for input in inputs {
            let name = input
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| fail("Invalid input name"))?;
            let info = parse_tensor(input)?;
            let ty = ctx.make_tensor_type(info.shape, info.dtype, info.layout);
            let arg = ctx.create_block_arg(block, ty);
            if values.insert(name.to_string(), arg).is_some() {
                return Err(fail("Duplicate input name"));
            }
            param_types.push(ty);
        }
        for node in nodes {
            if node
                .get("domain")
                .and_then(Value::as_str)
                .is_some_and(|d| !d.is_empty() && d != "ai.onnx")
            {
                return Err(fail("Non-standard ONNX domains are not supported"));
            }
            if node
                .get("attribute")
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty())
            {
                return Err(fail("ONNX node attributes are not supported"));
            }
            let op_name = node
                .get("opType")
                .and_then(Value::as_str)
                .ok_or_else(|| fail("Missing opType"))?;
            let kind = match op_name {
                "MatMul" => TensorOp::MatMul,
                "Add" => TensorOp::Add,
                "Relu" => TensorOp::ReLU,
                _ => return Err(OnnxImportError::UnknownOp(op_name.into())),
            };
            let input_names = node
                .get("input")
                .and_then(Value::as_array)
                .ok_or_else(|| fail("Missing node input"))?;
            let expected = if kind == TensorOp::ReLU { 1 } else { 2 };
            if input_names.len() != expected {
                return Err(fail("Invalid node input count"));
            }
            let operands = input_names
                .iter()
                .map(|n| {
                    n.as_str()
                        .and_then(|s| values.get(s))
                        .copied()
                        .ok_or_else(|| fail("Unknown node input"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let result_names = node
                .get("output")
                .and_then(Value::as_array)
                .ok_or_else(|| fail("Missing node output"))?;
            if result_names.len() != 1 {
                return Err(fail("Node must have exactly one output"));
            }
            let output_name = result_names[0]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| fail("Invalid node output name"))?;
            if values.contains_key(output_name) {
                return Err(fail("Duplicate value name"));
            }
            let infos = operands
                .iter()
                .map(|key| match ctx.resolve_type(ctx.values[*key].ty) {
                    CoreType::Opaque {
                        data: TypeData::Tensor(info),
                        ..
                    } => Ok(info),
                    _ => Err(fail("Node input is not a tensor")),
                })
                .collect::<Result<Vec<_>, _>>()?;
            let shape = ShapeInference::infer_output_shape(&kind, &infos, None)
                .map_err(OnnxImportError::General)?;
            let out_ty =
                ctx.make_tensor_type(shape[0].shape.clone(), shape[0].dtype, shape[0].layout);
            let (key, results) = ctx.create_op(
                kind.name(),
                "tensor",
                operands,
                vec![out_ty],
                Attributes::new(),
                Location::unknown(),
            );
            ctx.add_op_to_block(block, key);
            values.insert(output_name.to_string(), results[0]);
        }
        let mut result_types = Vec::new();
        let mut return_values = Vec::new();
        for output in outputs {
            let name = output
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| fail("Invalid output name"))?;
            let key = values
                .get(name)
                .copied()
                .ok_or_else(|| fail("Unknown graph output"))?;
            let info = parse_tensor(output)?;
            let expected = ctx.make_tensor_type(info.shape, info.dtype, info.layout);
            if ctx.values[key].ty != expected {
                return Err(fail("Graph output type does not match inferred type"));
            }
            return_values.push(key);
            result_types.push(expected);
        }
        let (ret, _) = ctx.create_op(
            "core.return",
            "core",
            return_values,
            vec![],
            Attributes::new(),
            Location::unknown(),
        );
        ctx.add_op_to_block(block, ret);
        let mut function = FunctionData::new(func_name, param_types, result_types);
        function.body = Some(region);
        ctx.add_function_to_module(module, function);
        Ok(())
    }
}

fn parse_tensor(value: &Value) -> Result<TensorTypeInfo, OnnxImportError> {
    let fail = || OnnxImportError::General("Expected a static FP32 tensor type".into());
    let tensor = value
        .get("type")
        .and_then(|v| v.get("tensorType"))
        .ok_or_else(fail)?;
    let dtype = tensor
        .get("elemType")
        .and_then(Value::as_i64)
        .ok_or_else(fail)?;
    if dtype != 1 {
        return Err(fail());
    }
    let dims = tensor
        .get("shape")
        .and_then(|s| s.get("dim"))
        .and_then(Value::as_array)
        .ok_or_else(fail)?;
    let shape = dims
        .iter()
        .map(|d| {
            let val = d.get("dimValue").ok_or_else(fail)?;
            let n = val
                .as_u64()
                .or_else(|| val.as_str().and_then(|s| s.parse().ok()))
                .ok_or_else(fail)?;
            let n = usize::try_from(n).map_err(|_| fail())?;
            Ok(Dimension::Constant(n))
        })
        .collect::<Result<Vec<_>, OnnxImportError>>()?;
    Ok(TensorTypeInfo {
        shape,
        dtype: DataType::FP32,
        layout: MemoryLayout::Contiguous,
    })
}

impl Default for OnnxImporter {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_import_fails_loudly_instead_of_silently_discarding_nodes() {
        let mut ctx = Context::new();
        let json = serde_json::json!({"graph": {"name":"test", "node":[{"opType":"Relu", "input":["x"], "output":["y"]}]}});
        assert!(OnnxImporter::new()
            .import_from_json(&mut ctx, &json)
            .is_err());
        assert!(ctx.modules.is_empty());
    }

    #[test]
    fn imports_a_connected_matmul_add_relu_graph() {
        let ty = |shape: &[usize]| serde_json::json!({"tensorType":{"elemType":1,"shape":{"dim":shape.iter().map(|n| serde_json::json!({"dimValue":n.to_string()})).collect::<Vec<_>>()}}});
        let json = serde_json::json!({"graph":{"name":"mlp", "input":[{"name":"x","type":ty(&[2,3])},{"name":"w","type":ty(&[3,4])},{"name":"b","type":ty(&[4])}], "output":[{"name":"y","type":ty(&[2,4])}], "node":[{"opType":"MatMul","input":["x","w"],"output":["m"]},{"opType":"Add","input":["m","b"],"output":["z"]},{"opType":"Relu","input":["z"],"output":["y"]}]}});
        let mut ctx = Context::new();
        OnnxImporter::new()
            .import_from_json(&mut ctx, &json)
            .unwrap();
        assert_eq!(ctx.ops.len(), 4);
        assert!(lift_core::verifier::verify(&ctx).is_ok());
        let names: Vec<_> = ctx
            .ops
            .values()
            .map(|op| ctx.resolve_string(op.name))
            .collect();
        assert_eq!(
            names,
            ["tensor.matmul", "tensor.add", "tensor.relu", "core.return"]
        );

        let exported = lift_export::OnnxExporter::new().export_json(&ctx).unwrap();
        let exported: Value = serde_json::from_str(&exported).unwrap();
        let mut roundtrip = Context::new();
        OnnxImporter::new()
            .import_from_json(&mut roundtrip, &exported)
            .unwrap();
        assert_eq!(roundtrip.ops.len(), 4);
        assert!(lift_core::verifier::verify(&roundtrip).is_ok());

        let before = (ctx.modules.len(), ctx.ops.len(), ctx.values.len());
        let mut unsupported = json.clone();
        unsupported["graph"]["node"][2]["opType"] = Value::String("Softmax".into());
        assert!(matches!(
            OnnxImporter::new().import_from_json(&mut ctx, &unsupported),
            Err(OnnxImportError::UnknownOp(_))
        ));
        assert_eq!((ctx.modules.len(), ctx.ops.len(), ctx.values.len()), before);
        let mut initializers = json.clone();
        initializers["graph"]["initializer"] = serde_json::json!([{"name":"weights"}]);
        assert!(OnnxImporter::new()
            .import_from_json(&mut ctx, &initializers)
            .is_err());
        assert_eq!((ctx.modules.len(), ctx.ops.len(), ctx.values.len()), before);
    }
}
