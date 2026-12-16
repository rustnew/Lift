//! LIFT Hybrid: Classical-quantum fusion dialect for the LIFT compiler framework.
//!
//! Provides 21 hybrid operations for variational quantum circuits (VQC, VQE,
//! QAOA), gradient methods (parameter shift, adjoint differentiation, SPSA),
//! data encoding strategies, transfer representations, and co-execution metadata.
//! These are IR and analytical APIs; no GPU/QPU transfer or training runtime is supplied.

pub mod dialect;
pub mod encoding;
pub mod gradient;
pub mod ops;

pub use dialect::HybridDialect;
pub use encoding::*;
pub use gradient::*;
pub use ops::*;
