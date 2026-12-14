#!/usr/bin/env bash
# IR smoke tests plus explicit exporter capability boundaries. Execution
# equivalence is checked separately by scripts/validate_backends.py.
set -euo pipefail
LIFT_TMP=$(mktemp -d -t lift-validation.XXXXXX)
trap 'rm -rf "$LIFT_TMP"' EXIT
PASS=0
FAIL=0
check() {
    local name="$1"
    shift
    if "$@" > "$LIFT_TMP/check.log" 2>&1; then
        PASS=$((PASS + 1))
        echo "PASS $name"
    else
        FAIL=$((FAIL + 1))
        echo "FAIL $name"
        cat "$LIFT_TMP/check.log"
    fi
}
reject() {
    local name="$1"
    shift
    if "$@" > "$LIFT_TMP/check.log" 2>&1; then
        FAIL=$((FAIL + 1))
        echo "FAIL $name: unsupported export unexpectedly succeeded"
    else
        PASS=$((PASS + 1))
        echo "PASS $name (explicit refusal)"
    fi
}
run_lift() { cargo run --locked --quiet --bin lift -- "$@"; }
check codegen cargo run --locked --quiet --bin lift-codegen
for name in phi3_mini llama2_7b mistral_7b bert_base tensor_mlp quantum_bell phi3_generated mlp_generated resnet_generated vqe_generated; do
    file="examples/$name.lif"
    check "$name verify" run_lift verify "$file"
    check "$name analyse" run_lift analyse "$file"
    check "$name analyse JSON" run_lift analyse "$file" --format json
    check "$name print" run_lift print "$file"
    check "$name optimise" run_lift optimise "$file"
    # These are static estimates, with incompleteness explicitly acknowledged.
    check "$name predict A100" run_lift predict "$file" --device a100 --allow-incomplete
    check "$name predict H100" run_lift predict "$file" --device h100 --allow-incomplete
done
for name in tensor_mlp mlp_generated; do
    check "$name LLVM" run_lift export "examples/$name.lif" --backend llvm --output "$LIFT_TMP/$name.ll"
    check "$name ONNX binary" run_lift export "examples/$name.lif" --backend onnx --output "$LIFT_TMP/$name.onnx"
done
check "Bell QASM" run_lift export examples/quantum_bell.lif --backend qasm
reject "unsupported LLVM graph" run_lift export examples/phi3_mini.lif --backend llvm
reject "unsupported ONNX graph" run_lift export examples/phi3_mini.lif --backend onnx
reject "partial estimates without opt-in" run_lift predict examples/phi3_mini.lif
reject "incomplete Phi3 budget estimates" run_lift optimise examples/phi3_mini.lif --config examples/phi3_optimize.lith
check "checked CPU budget pipeline" run_lift optimise examples/tensor_mlp.lif --config examples/cpu_checked.lith
check "write optimised IR" run_lift optimise examples/phi3_mini.lif --output "$LIFT_TMP/phi3.lif"
check "verify optimised IR" run_lift verify "$LIFT_TMP/phi3.lif"
cat > "$LIFT_TMP/all_passes.lith" <<'EOF'
[optimisation]
level = O3
passes = canonicalize, constant-folding, dce, tensor-fusion, gate-cancellation, rotation-merge, flash-attention, cse, quantisation-pass, noise-aware-schedule, layout-mapping, gate-decomposition, real-routing
[quantum]
provider = ibm
topology = "linear"
num_qubits = 8
EOF
check "all passes Phi3" run_lift optimise examples/phi3_mini.lif --config "$LIFT_TMP/all_passes.lith"
check "all passes Bell" run_lift optimise examples/quantum_bell.lif --config "$LIFT_TMP/all_passes.lith"
echo "Passed: $PASS; failed: $FAIL; total: $((PASS + FAIL))"
test "$FAIL" -eq 0
