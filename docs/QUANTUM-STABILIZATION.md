# Quantum and documentation stabilization

This follow-up corrects defects reproduced in the 2026-12-14 feature audit.
The executable scope remains experimental and explicitly restricted; this is
not general industrial qualification or a new package release.

## Corrected behavior

| Reproduced issue | Current result |
| --- | --- |
| H accepts f32 / CX drops a wire | Quantum operand/result contracts reject invalid programs; measurements return bits, Init allocates a qubit, reset/barriers thread wires |
| Hybrid operations only check names | Declared tensor/qubit operand/result conventions are checked; no hybrid execution runtime is implied |
| Depolarizing Kraus channels lose probability | rho -> (1-p)rho + pI/d is normalized for 1..=4 qubits; checked parameters and trace-preserving matrix validation |
| Kraus fidelity is always 0.99 | Operator-derived average gate fidelity; identity gives 1, Pauli X gives 1/3; malformed input is rejected by try_fidelity |
| Circuit depth is always zero | SSA dependency depth distinguishes H-then-CX (2) from independent gates (1) |
| Provider pass succeeds with nonnative gates | A supported native basis is required before mutation; unsupported IonQ and other combinations fail explicitly |
| RZ API exists but IR executor rejects RZ | Ideal H/X/Z/RZ/CX IR simulation, maximum 20 qubits |
| ModelBuilder/generator loses CX results | op_multi and returns_many preserve both wires in text and context; generated ansatz has explicit angles and semantic verification |
| QASM omits stdgates / emits undefined provider gates | Standard include, correct U/phase/control syntax, explicit unsupported errors; selected outputs parse independently |
| Budget configuration is ignored | optimise checks static limits before replacing output; unknown estimates and opaque hybrid execution fail closed |
| Inline comments break configs / bad numbers disable limits | Quoted values preserve comment characters; malformed numeric/boolean/provider settings fail |
| Qualified fused matmul has unknown costs | Bias/ReLU fused shape and FLOP contracts are available; these pure operations can be eliminated when unused |
| Manual/guide examples fail | Complete IR/config fixtures pass; exact selected Rust examples compile and run |
| Old generated exports look usable | Obsolete unsupported LLVM and text-as-ONNX artifacts removed; supported examples are regenerated |
| Pages misses capability/audit pages and links | Repository-relative source layout, audit/evidence inclusion, source and rendered-file/anchor checks |
| Marketing implies measured savings or QPU readiness | Descriptions now state actual execution boundaries; unsupported quantified promises removed |

## Validation executed

- cargo fmt --all --check and clippy with warnings denied.
- 618 Rust tests passed on local Linux stable and Rust 1.80.1, using Cargo.lock.
- 85 example smoke/capability checks passed, including intentional rejection of
  incomplete Phi3 budget estimates and a successful checked CPU budget pipeline.
- 14 backend methods passed, including 40 LLVM/ONNX primitive/dtype subcases and
  independent OpenQASM syntax parsing with openqasm3 1.0.2 / ANTLR runtime 4.13.2.
- 27 complete documentation IR programs verified; 10 complete configurations and
  20 self-contained CLI commands passed. Four selected exact Rust examples ran.
- mdBook 0.4.40 built successfully; local file links and anchors across 19 rendered
  HTML pages passed. CI now repeats documentation and book checks.

Run scripts/validate_documentation.py after building the CLI; LIFT_BIN can select
its path. scripts/prepare_book.py stages the book under target/book-staging.
After mdbook build target/book-staging, run the script with --check-rendered.

## Remaining boundaries

Catalogs still contain 110 tensor, 48 quantum and 21 hybrid names, rather than
179 executable kernels. Quantization annotates IR and FlashAttention rewrites IR;
current LLVM/ONNX exporters refuse these unsupported execution paths. Native
lowering is a restricted reference implementation. QASM parsing does not qualify
QPU execution or provider interoperability. Noise composition, QEC, roofline,
energy and carbon are analytical models, not measured hardware behavior.

The explicit depolarizing basis has exponential storage and is capped at four
qubits. Legacy infallible channel constructors panic for invalid probabilities;
use checked constructors for external inputs. General branch-sensitive control
flow, noisy state evolution, measurement sampling, GPU/QPU runtimes and full
VQE/QAOA training remain outside the supported execution subset.

Budget time profiles cover A100/H100 static estimates. Target precision, shots,
mitigation settings and some simulation/configuration fields remain metadata;
they do not start hardware execution. A failed or incomplete estimate does not
bypass a configured limit. Windows/macOS validation is delegated to CI; the local
verification above ran Linux. Fragments of instructional code are not all
standalone programs, and validation does not prove every operation's semantics.

See [CAPABILITIES.md](CAPABILITIES.md) and
[PRODUCTION-SUBSET.md](PRODUCTION-SUBSET.md) for integration contracts.
