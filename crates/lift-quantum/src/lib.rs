//! LIFT Quantum: Quantum computing dialect for the LIFT compiler framework.
//!
//! Declares 48 quantum gate names, including provider-specific representations,
//! noise models, Kraus channels, quantum error correction codes, and device
//! topology representations with shortest-path routing. Ideal CPU simulation
//! supports H/X/Z/RZ/CX in IR for at most 20 qubits; no QPU runtime is supplied.

pub mod dialect;
pub mod gates;
pub mod kraus;
pub mod noise;
pub mod qec;
pub mod statevector;
pub mod topology;
pub mod types;

pub use dialect::QuantumDialect;
pub use gates::*;
pub use kraus::*;
pub use noise::*;
pub use qec::*;
pub use statevector::*;
pub use topology::*;
pub use types::*;
