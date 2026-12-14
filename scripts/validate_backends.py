#!/usr/bin/env python3
"""Compile and execute the qualified export subset against independent references.

LIFT_BIN=target/debug/lift python scripts/validate_backends.py
Requires clang and tests/backend-requirements.txt. No dependency is installed here.
"""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import onnx
import onnxruntime as ort
import openqasm3
from google.protobuf import json_format, text_format

ROOT = Path(__file__).resolve().parents[1]
LIFT = Path(os.environ.get("LIFT_BIN", ROOT / "target/debug/lift")).resolve()
RUNTIME = ROOT / "crates/lift-export/runtime/cpu_runtime.c"


class Backends(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="lift-execution-")
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)

    def export(self, source, backend, fmt=None, success=True):
        src = self.path / "input.lif"
        src.write_text(source)
        if getattr(self, "optimized", False):
            optimized = self.path / "optimized.lif"
            subprocess.run([str(LIFT), "optimise", str(src), "--output", str(optimized)], check=True, capture_output=True, timeout=20)
            src = optimized
        out = self.path / {"llvm": "model.ll", "onnx": "model.onnx", "qasm": "model.qasm"}[backend]
        args = [str(LIFT), "export", str(src), "--backend", backend, "--output", str(out)]
        if fmt:
            args += ["--format", fmt]
        result = subprocess.run(args, capture_output=True, text=True, timeout=20)
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout)
        return out

    def execute_llvm(self, source, inputs, expected):
        model = self.export(source, "llvm")
        self.library_count = getattr(self, "library_count", 0) + 1
        lib = self.path / f"model-{self.library_count}.so"
        extras = []
        if getattr(self, "fail_allocation", False):
            wrapper = self.path / "allocation_failure.c"
            wrapper.write_text("#include <stddef.h>\nvoid *__wrap_malloc(size_t n) { (void)n; return NULL; }\n")
            extras = [str(wrapper), "-Wl,--wrap=malloc"]
        subprocess.run(["clang", "-shared", "-fPIC", "-O2", str(model), str(RUNTIME), *extras, "-lm", "-o", str(lib)], check=True, capture_output=True, timeout=30)
        # Every test has a unique directory, so dlopen cannot reuse an old library.
        function = ctypes.CDLL(str(lib)).forward
        function.argtypes = [ctypes.c_void_p] * (len(inputs) + 1)
        function.restype = ctypes.c_int32
        actual = np.full_like(expected, 1.25)
        for _ in range(100):
            self.assertEqual(function(*(x.ctypes.data for x in inputs), actual.ctypes.data), 1 if getattr(self, "fail_allocation", False) else 0)
        if getattr(self, "fail_allocation", False):
            np.testing.assert_array_equal(actual, np.full_like(expected, 1.25))
            return
        tolerance = 2e-5 if expected.dtype == np.float32 else 1e-12
        np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)

    def execute_onnx(self, source, inputs, expected):
        model = self.export(source, "onnx")
        parsed = onnx.load(str(model))
        onnx.checker.check_model(parsed, full_check=True)
        session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        result = session.run(None, {x.name: data for x, data in zip(session.get_inputs(), inputs)})
        np.testing.assert_allclose(result[0], expected, rtol=2e-5, atol=2e-6)
        # All three encodings carry the same standard ModelProto semantics.
        for fmt, parser in [("text", text_format.Parse), ("json", json_format.Parse)]:
            out = self.export(source, "onnx", fmt=fmt)
            message = parser(out.read_text(), onnx.ModelProto())
            onnx.checker.check_model(message, full_check=True)
            self.assertEqual(message, parsed)

    def test_llvm_mlp_f32(self):
        self.mlp("f32", self.execute_llvm)

    def test_qasm_standard_subset_parses_independently(self):
        programs = [
            '''module @bell {func @forward(%a:qubit,%b:qubit)->(bit,bit){
            %h="quantum.h"(%a):(qubit)->qubit
            %c,%d="quantum.cx"(%h,%b):(qubit,qubit)->(qubit,qubit)
            %x="quantum.measure"(%c):(qubit)->bit
            %y="quantum.measure"(%d):(qubit)->bit return %x,%y }}''',
            '''module @u {func @forward(%a:qubit)->qubit{
            %b="quantum.u1"(%a){angle=0.2}:(qubit)->qubit
            %c="quantum.u2"(%b){phi=0.3,lambda=0.4}:(qubit)->qubit
            %d="quantum.u3"(%c){theta=0.2,phi=0.3,lambda=0.4}:(qubit)->qubit return %d }}''',
            '''module @mcx {func @forward(%a:qubit,%b:qubit,%c:qubit,%d:qubit,%e:qubit)->(qubit,qubit,qubit,qubit,qubit){
            %f,%g,%h,%i,%j="quantum.mcx"(%a,%b,%c,%d,%e):(qubit,qubit,qubit,qubit,qubit)->(qubit,qubit,qubit,qubit,qubit)
            return %f,%g,%h,%i,%j }}''',
            '''module @timing {func @forward(%a:qubit)->qubit{
            %b="quantum.delay"(%a){duration_ns=1.5}:(qubit)->qubit
            %c="quantum.barrier"(%b):(qubit)->qubit return %c }}''',
        ]
        for source in programs:
            with self.subTest(source=source):
                qasm = self.export(source,"qasm").read_text()
                self.assertIn('include "stdgates.inc";',qasm)
                self.assertTrue(openqasm3.parse(qasm).statements)

    def test_llvm_mlp_f64(self):
        self.mlp("f64", self.execute_llvm)

    def test_onnx_mlp_f32(self):
        self.mlp("f32", self.execute_onnx)

    def test_onnx_mlp_f64(self):
        self.mlp("f64", self.execute_onnx)

    def test_llvm_optimized_mlp(self):
        self.optimized = True
        self.mlp("f32", self.execute_llvm)

    def test_onnx_optimized_mlp(self):
        self.optimized = True
        self.mlp("f32", self.execute_onnx)

    def mlp(self, dtype, execute):
        source = f'''module @mlp {{ func @forward(%x: tensor<2x3x{dtype}>, %w: tensor<3x2x{dtype}>, %b: tensor<2x{dtype}>) -> tensor<2x2x{dtype}> {{
            %a = "tensor.matmul"(%x, %w) : (tensor<2x3x{dtype}>, tensor<3x2x{dtype}>) -> tensor<2x2x{dtype}>
            %c = "tensor.add"(%a, %b) : (tensor<2x2x{dtype}>, tensor<2x{dtype}>) -> tensor<2x2x{dtype}>
            %out = "tensor.relu"(%c) : (tensor<2x2x{dtype}>) -> tensor<2x2x{dtype}>
            %unused = "tensor.neg"(%out) : (tensor<2x2x{dtype}>) -> tensor<2x2x{dtype}>
            return %out
        }} }}'''
        dt = np.float32 if dtype == "f32" else np.float64
        x = np.array([[-2, 1, 4], [3, -5, 2]], dtype=dt)
        w = np.array([[1, 2], [-3, 1], [0.5, -2]], dtype=dt)
        b = np.array([0.25, -1.5], dtype=dt)
        execute(source, [x, w, b], np.maximum(x @ w + b, 0))

    def test_llvm_actual_returned_argument(self):
        source = '''module @identity { func @forward(%x: tensor<2xf64>) -> tensor<2xf64> {
            %unused = "tensor.neg"(%x) : (tensor<2xf64>) -> tensor<2xf64>
            return %x
        } }'''
        x = np.array([-3.25, 1.125], dtype=np.float64)
        self.execute_llvm(source, [x], x)

    def test_llvm_allocation_failure_preserves_output(self):
        self.fail_allocation = True
        # The arena must escape to a kernel call; LLVM can legally eliminate
        # malloc/free for an identity function that never uses scratch memory.
        source = '''module @negate { func @forward(%x: tensor<2xf64>) -> tensor<2xf64> {
            %y = "tensor.neg"(%x) : (tensor<2xf64>) -> tensor<2xf64>
            return %y
        } }'''
        x = np.array([-3.25, 1.125], dtype=np.float64)
        self.execute_llvm(source, [x], x)

    def test_onnx_conv_attributes(self):
        source = '''module @conv { func @forward(%x: tensor<1x1x4x4xf32>, %w: tensor<1x1x2x2xf32>) -> tensor<1x1x3x3xf32> {
          %out = "tensor.conv2d"(%x, %w) {stride = 2, padding = 1, dilation = 1} : (tensor<1x1x4x4xf32>, tensor<1x1x2x2xf32>) -> tensor<1x1x3x3xf32>
          return %out
        } }'''
        x = np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)
        w = np.array([1, -2, 3, 0.5], dtype=np.float32).reshape(1, 1, 2, 2)
        padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
        expected = np.array([[np.sum(padded[0, 0, 2*i:2*i+2, 2*j:2*j+2] * w[0, 0]) for j in range(3)] for i in range(3)], dtype=np.float32).reshape(1, 1, 3, 3)
        self.execute_onnx(source, [x, w], expected)

    def test_onnx_dtype_preservation(self):
        for spelling, expected in [("u8", onnx.TensorProto.UINT8), ("fp8e4m3", onnx.TensorProto.FLOAT8E4M3FN), ("fp8e5m2", onnx.TensorProto.FLOAT8E5M2), ("i4", onnx.TensorProto.INT4)]:
            with self.subTest(dtype=spelling):
                source = f"module @identity {{ func @forward(%x: tensor<2x{spelling}>) -> tensor<2x{spelling}> {{ return %x }} }}"
                model = onnx.load(str(self.export(source, "onnx")))
                onnx.checker.check_model(model, full_check=True)
                self.assertEqual(model.graph.input[0].type.tensor_type.elem_type, expected)

    def test_rejects_unsupported_instead_of_replacing_output(self):
        source = '''module @custom { func @forward(%x: tensor<2xf32>) -> tensor<2xf32> {
            %out = "tensor.relu"(%x) {unknown_parameter = 1} : (tensor<2xf32>) -> tensor<2xf32>
            return %out
        } }'''
        for backend, filename in [("onnx", "model.onnx"), ("llvm", "model.ll")]:
            out = self.path / filename
            out.write_text("existing output")
            self.export(source, backend, success=False)
            self.assertEqual(out.read_text(), "existing output")

    def test_llvm_elementwise_primitives(self):
        self.primitives(self.execute_llvm)

    def test_onnx_elementwise_primitives(self):
        self.primitives(self.execute_onnx)

    def primitives(self, execute):
        rng = np.random.default_rng(20261214)
        for dtype in ["f32", "f64"]:
            dt = np.float32 if dtype == "f32" else np.float64
            x = rng.normal(size=(2, 3)).astype(dt)
            y = rng.uniform(0.2, 1.5, size=(2, 3)).astype(dt)
            softmax = np.exp(x - x.max(axis=-1, keepdims=True))
            softmax /= softmax.sum(axis=-1, keepdims=True)
            expected = {"add": x+y, "sub": x-y, "mul": x*y, "div": x/y, "neg": -x, "relu": np.maximum(x, 0), "sigmoid": 1/(1+np.exp(-x)), "tanh": np.tanh(x), "silu": x/(1+np.exp(-x)), "softmax": softmax}
            for op, output in expected.items():
                with self.subTest(dtype=dtype, op=op):
                    tensor = f"tensor<2x3x{dtype}>"
                    binary = op in ["add", "sub", "mul", "div"]
                    operands, types = ("%x, %y", f"{tensor}, {tensor}") if binary else ("%x", tensor)
                    source = f'''module @primitive {{ func @forward(%x: {tensor}, %y: {tensor}) -> {tensor} {{
                        %out = "tensor.{op}"({operands}) : ({types}) -> {tensor}
                        return %out
                    }} }}'''
                    execute(source, [x, y], output)


if __name__ == "__main__":
    print(json.dumps({"onnx": onnx.__version__, "onnxruntime": ort.__version__, "numpy": np.__version__, "lift": str(LIFT)}), flush=True)
    unittest.main(verbosity=2)
