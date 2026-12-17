# Why I created LIFT

[Lire en français](POURQUOI-LIFT.md) · [Implementation boundaries](CAPABILITIES.md)

LIFT starts from a design goal: make tensor computation and quantum computation
visible to the same compiler infrastructure, with explicit types, verification
and resource analysis. It is a Rust research framework for exploring that goal.

The motivation is not that nobody has built an IR for AI. They have. The question
is which information to preserve, which contracts to enforce and which set of
tools to build around a particular representation.

## What an IR actually changes

A compiler rarely transforms a source program directly into machine code in one
step. It works on intermediate representations: models that make some properties
of a computation easy to express and transform.

Consider a matrix multiplication. At one level, it is an operation on tensors
with shapes and element types. At another, it is a collection of loops, memory
accesses and arithmetic instructions. The lower-level view is useful for code
generation. The higher-level view makes it easier to ask whether two matrices
are compatible, whether a following activation can be combined with an operation,
or how much intermediate tensor storage a sequence needs.

Quantum programs introduce another set of questions: which gate consumes which
qubits, where its results flow, which rotation parameter it uses, and which
resource assumptions apply to a circuit. Erasing these concepts too early makes
domain analysis harder. Keeping them visible creates an opportunity to check
and transform the program before choosing its execution representation.

This is the level LIFT explores.

## AI needs more than generic arithmetic

LIFT gives tensor operations names, typed operands, results and attributes in an
SSA representation. SSA means each value is defined once; later operations refer
to that value explicitly. It provides a common structure for data dependencies.

The tensor dialect adds domain meaning to that structure. A shape, element type
or convolution attribute is part of the compiler's model, rather than an informal
comment attached to an opaque call. Selected operations have shape, type and
arity checks. The complete catalog does not yet have equally complete contracts.

That foundation supports several practical questions:

- Is this supported operation receiving compatible inputs and producing a
  correctly declared result?
- Can a supported transformation simplify this sequence while preserving its
  represented behavior?
- What do the available static formulas say about its work and tensor storage?
- Does the program fit a configured budget, or is the available information
  insufficient to make that decision?

These are compiler questions. They are distinct from training a model, choosing
the best kernel on a GPU or measuring actual service latency.

## Why include quantum computation?

Tensor and quantum computation have different semantics. LIFT does not treat a
qubit as an ordinary tensor or assume that classical copying rules apply to it.
They share infrastructure while retaining separate operation families and checks.

For supported function graphs, quantum verification detects repeated consumption
and leaked qubits, checks gate operands/results and validates rotation parameters.
The current verifier does not prove correctness across general quantum control
flow. Noise and device models are explicit analytical assumptions, not execution
on calibrated hardware.

The hybrid dialect provides a place to represent classical–quantum operations
and their value contracts. The longer-term research question is how a compiler
can reason across these domains without reducing one of them to opaque calls.
Today, the project does not include a general hybrid execution loop, an automatic
differentiation engine or a working VQE/QAOA training runtime.

The shared representation is a foundation for that work, not evidence that the
whole execution system already exists.

## Existing IRs already solve important parts of the problem

Each of these projects has its own purpose. Their official documentation is the
right place to evaluate their supported behavior.

| Technology | What it contributes | LIFT's relationship |
| --- | --- | --- |
| [LLVM IR](https://llvm.org/docs/LangRef.html) | A low-level SSA representation used for optimization and code generation. | LIFT's CPU exporter lowers a supported tensor subset to LLVM IR. |
| [MLIR](https://mlir.llvm.org/) | Extensible dialects and multiple abstraction levels, including machine learning. | A credible alternative foundation for this design; no LIFT/MLIR bridge currently exists. |
| [StableHLO](https://openxla.org/stablehlo) | High-level ML operations and portability between frameworks and compilers. | LIFT currently has no StableHLO import/export path. |
| [ONNX](https://onnx.ai/onnx/intro/concepts.html) | ML model representation and operator interoperability. | LIFT exports checked binary ONNX and has a small static FP32 protobuf-JSON import subset. |
| [QIR](https://github.com/qir-alliance/qir-spec/blob/main/specification/README.md) | An LLVM-based quantum program representation that also accommodates classical computation. | LIFT is not a QIR implementation and does not currently export QIR. |

It would therefore be inaccurate to say that existing IRs cannot represent AI,
that MLIR cannot be extended to quantum computation, or that nobody else supports
classical–quantum programs. LIFT's reason to exist is its chosen combination of
abstractions and implementation choices, not an absence of alternatives.

## Why a standalone Rust framework instead of an MLIR dialect?

Using MLIR would be a reasonable engineering choice. It offers an established
infrastructure in which specialized dialects can be built. Reusing that ecosystem
would reduce the amount of compiler infrastructure a project needs to own.

LIFT takes another route: a Rust workspace whose IR construction, frontend,
verification, passes, analyses and exporters can be inspected and extended through
Rust APIs. This makes the core representation a direct subject of experimentation.
The project can evolve its value model, resource checks and pass boundaries
together, within the Cargo ecosystem.

That decision has a cost. LIFT must maintain infrastructure, contracts, importers
and interoperability that a larger compiler ecosystem may already provide.
A smaller implementation is not automatically faster, easier to integrate or
more correct. No benchmark currently establishes such a general advantage.

Rust also does not prove the semantics of a tensor transformation or the validity
of quantum resource use by itself. Those properties require explicit checks and
tests. The exported LLVM CPU path additionally depends on its documented C runtime
and calling contract.

## Why put resource analysis near verification and optimization?

A program can be structurally valid and still be unsuitable for a chosen resource
budget. LIFT exposes static estimates for work, tensor storage and circuit costs,
with warnings when those estimates are incomplete.

The CLI's configured optimization budgets are checked before output is replaced.
When the required estimate is incomplete, the check fails rather than silently
treating unknown work as free. Managed passes also restore the IR on supported
failure paths; callers receive a failure instead of a partly accepted graph.

These mechanisms make constraints explicit in an experiment. They do not turn
static formulas into measurements of peak resident memory, execution time,
energy consumption or achieved device fidelity. Those need real workload and
hardware validation.

## What can be evaluated today?

Version 0.5.0 contains published Rust crates, a CLI, a text representation,
selected domain contracts, managed passes and a documented CPU execution subset.
Independent backend tests compare LLVM/ONNX outputs with reference results.
An ideal state-vector simulator runs on CPU with a bounded qubit count and a
limited IR gate set. See [CAPABILITIES.md](CAPABILITIES.md) and
[PRODUCTION-SUBSET.md](PRODUCTION-SUBSET.md) for exact contracts.

A useful first evaluation is a small tensor graph whose operators, shapes and
types are all supported. Verify it, inspect its analysis, apply selected passes,
export it, then compare the executed result with an independent reference.

Successful parsing of a larger model is a different result. It does not establish
execution support, numerical correctness for that model or a speedup.

## The criticism LIFT has to earn its way past

**“Why not use a mature stack?”** If it already solves your workload, use it.
LIFT is most relevant when the representation, checks or Rust implementation are
themselves what you want to study and extend.

**“Does one IR really remove the hybrid execution problem?”** No. Data movement,
measurement, scheduling, differentiation and device runtimes still need concrete
implementations and evaluation.

**“Do the number of operations and passes prove useful coverage?”** No. An
operation name is not an executable kernel, and a pass needs its own semantic
coverage. Supported paths and refusal behavior matter more than catalog size.

**“Has LIFT proved that this design is better?”** Not generally. That needs
representative workloads, numerical comparisons, sustained execution and measured
engineering/performance tradeoffs against appropriate alternatives.

The ambition is to build a useful place to ask these questions: a shared,
inspectable model of tensor and quantum computation, where domain meaning and
resource constraints can remain visible throughout supported transformations.

## Continue exploring

- [User guide](LIFT_Guide.md): APIs, configuration and CLI examples.
- [Capability map](CAPABILITIES.md): implementation and limits.
- [CPU subset and ABI](PRODUCTION-SUBSET.md): the executable contract.
- [Evaluation guide](STRATEGY.md): choosing and measuring a workload.
- [Source and contributions](https://github.com/rustnew/Lift): inspect the design
  and help test its assumptions.
