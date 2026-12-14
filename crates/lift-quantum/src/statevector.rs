//! A small CPU reference simulator for pure quantum states.
//!
//! Qubit 0 is the least significant bit of an amplitude index. This simulator
//! models ideal unitary gates; it does not model noise or sample measurements.

use thiserror::Error;

/// Maximum state size: 2^20 complex amplitudes (16 MiB).
pub const MAX_STATEVECTOR_QUBITS: usize = 20;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ComplexAmplitude {
    pub re: f64,
    pub im: f64,
}

impl ComplexAmplitude {
    fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }

    fn add(self, other: Self) -> Self {
        Self {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }

    pub fn probability(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum StateVectorError {
    #[error(
        "requested {0} qubits; the reference simulator supports at most {MAX_STATEVECTOR_QUBITS}"
    )]
    TooManyQubits(usize),
    #[error("qubit {qubit} is outside a {num_qubits}-qubit state")]
    InvalidQubit { qubit: usize, num_qubits: usize },
    #[error("control and target must be different qubits")]
    DuplicateQubit,
    #[error("rotation angle must be finite")]
    NonFiniteAngle,
    #[error("cannot simulate IR: {0}")]
    InvalidIr(String),
}

/// An ideal quantum state initialized to |0...0>.
#[derive(Debug, Clone)]
pub struct StateVector {
    num_qubits: usize,
    amplitudes: Vec<ComplexAmplitude>,
}

impl StateVector {
    pub fn new(num_qubits: usize) -> Result<Self, StateVectorError> {
        if num_qubits > MAX_STATEVECTOR_QUBITS {
            return Err(StateVectorError::TooManyQubits(num_qubits));
        }
        let mut amplitudes = vec![ComplexAmplitude::default(); 1usize << num_qubits];
        amplitudes[0].re = 1.0;
        Ok(Self {
            num_qubits,
            amplitudes,
        })
    }

    pub fn amplitudes(&self) -> &[ComplexAmplitude] {
        &self.amplitudes
    }

    pub fn probabilities(&self) -> Vec<f64> {
        self.amplitudes.iter().map(|a| a.probability()).collect()
    }

    fn check(&self, qubit: usize) -> Result<(), StateVectorError> {
        if qubit >= self.num_qubits {
            Err(StateVectorError::InvalidQubit {
                qubit,
                num_qubits: self.num_qubits,
            })
        } else {
            Ok(())
        }
    }

    fn single(
        &mut self,
        qubit: usize,
        matrix: [[ComplexAmplitude; 2]; 2],
    ) -> Result<(), StateVectorError> {
        self.check(qubit)?;
        let mask = 1usize << qubit;
        for i in 0..self.amplitudes.len() {
            if i & mask == 0 {
                let j = i | mask;
                let (a, b) = (self.amplitudes[i], self.amplitudes[j]);
                self.amplitudes[i] = matrix[0][0].mul(a).add(matrix[0][1].mul(b));
                self.amplitudes[j] = matrix[1][0].mul(a).add(matrix[1][1].mul(b));
            }
        }
        Ok(())
    }

    pub fn h(&mut self, qubit: usize) -> Result<(), StateVectorError> {
        let v = std::f64::consts::FRAC_1_SQRT_2;
        let r = |re| ComplexAmplitude { re, im: 0.0 };
        self.single(qubit, [[r(v), r(v)], [r(v), r(-v)]])
    }

    pub fn x(&mut self, qubit: usize) -> Result<(), StateVectorError> {
        let z = ComplexAmplitude::default();
        let o = ComplexAmplitude { re: 1.0, im: 0.0 };
        self.single(qubit, [[z, o], [o, z]])
    }

    pub fn z(&mut self, qubit: usize) -> Result<(), StateVectorError> {
        let z = ComplexAmplitude::default();
        let p = ComplexAmplitude { re: 1.0, im: 0.0 };
        let n = ComplexAmplitude { re: -1.0, im: 0.0 };
        self.single(qubit, [[p, z], [z, n]])
    }

    pub fn rz(&mut self, qubit: usize, angle: f64) -> Result<(), StateVectorError> {
        if !angle.is_finite() {
            return Err(StateVectorError::NonFiniteAngle);
        }
        self.check(qubit)?;
        let mask = 1usize << qubit;
        let (sin, cos) = (f64::sin(angle / 2.0), f64::cos(angle / 2.0));
        for (index, amplitude) in self.amplitudes.iter_mut().enumerate() {
            let sign = if index & mask == 0 { -1.0 } else { 1.0 };
            let phase = ComplexAmplitude {
                re: cos,
                im: sign * sin,
            };
            *amplitude = phase.mul(*amplitude);
        }
        Ok(())
    }

    pub fn cx(&mut self, control: usize, target: usize) -> Result<(), StateVectorError> {
        self.check(control)?;
        self.check(target)?;
        if control == target {
            return Err(StateVectorError::DuplicateQubit);
        }
        let c = 1usize << control;
        let t = 1usize << target;
        for i in 0..self.amplitudes.len() {
            if i & c != 0 && i & t == 0 {
                self.amplitudes.swap(i, i | t);
            }
        }
        Ok(())
    }
}

/// Simulate a single-block function with qubit arguments and H/X/Z/RZ/CX gates.
/// Qubit arguments start in |0>. Measurement and other instructions are
/// rejected rather than being silently omitted.
pub fn simulate_function(
    ctx: &lift_core::Context,
    module: usize,
    function: usize,
) -> Result<StateVector, StateVectorError> {
    use std::collections::HashMap;
    let invalid = |message: &str| StateVectorError::InvalidIr(message.into());
    lift_core::verifier::verify(ctx).map_err(|errors| {
        StateVectorError::InvalidIr(format!("verification failed: {errors:?}"))
    })?;
    let func = ctx
        .modules
        .get(module)
        .and_then(|m| m.functions.get(function))
        .ok_or_else(|| invalid("function does not exist"))?;
    let region = func
        .body
        .and_then(|key| ctx.regions.get(key))
        .ok_or_else(|| invalid("function has no body"))?;
    if region.blocks.len() != 1 {
        return Err(invalid("only single-block functions are supported"));
    }
    let block = ctx
        .blocks
        .get(region.blocks[0])
        .ok_or_else(|| invalid("missing block"))?;
    let mut qubits = HashMap::new();
    for (index, &arg) in block.args.iter().enumerate() {
        let value = ctx
            .values
            .get(arg)
            .ok_or_else(|| invalid("missing argument"))?;
        if !ctx.is_qubit_type(value.ty) {
            return Err(invalid("only qubit arguments are supported"));
        }
        qubits.insert(arg, index);
    }
    let mut state = StateVector::new(block.args.len())?;
    let mut returned = false;
    for &key in &block.ops {
        let op = ctx
            .ops
            .get(key)
            .ok_or_else(|| invalid("missing operation"))?;
        if returned {
            return Err(invalid("operation after return"));
        }
        let name = ctx.strings.resolve(op.name);
        if name == "core.return" {
            if op.inputs.iter().any(|input| !qubits.contains_key(input)) {
                return Err(invalid("return contains an unavailable qubit"));
            }
            returned = true;
            continue;
        }
        let arity = match name {
            "quantum.h" | "quantum.x" | "quantum.z" | "quantum.rz" => 1,
            "quantum.cx" => 2,
            _ => {
                return Err(StateVectorError::InvalidIr(format!(
                    "unsupported operation {name}"
                )))
            }
        };
        if op.inputs.len() != arity || op.results.len() != arity || !op.regions.is_empty() {
            return Err(invalid("invalid gate arity or nested regions"));
        }
        let inputs = op
            .inputs
            .iter()
            .map(|input| {
                qubits
                    .remove(input)
                    .ok_or_else(|| invalid("gate uses an unavailable qubit"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        match name {
            "quantum.h" => state.h(inputs[0])?,
            "quantum.x" => state.x(inputs[0])?,
            "quantum.z" => state.z(inputs[0])?,
            "quantum.cx" => state.cx(inputs[0], inputs[1])?,
            "quantum.rz" => state.rz(
                inputs[0],
                op.attrs
                    .get_float("angle")
                    .ok_or_else(|| invalid("RZ requires angle"))?,
            )?,
            _ => unreachable!(),
        }
        for (&result, &index) in op.results.iter().zip(&inputs) {
            let value = ctx
                .values
                .get(result)
                .ok_or_else(|| invalid("missing gate result"))?;
            if !ctx.is_qubit_type(value.ty) {
                return Err(invalid("gate result is not a qubit"));
            }
            qubits.insert(result, index);
        }
    }
    if !returned {
        return Err(invalid("function has no return"));
    }
    Ok(state)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bell_state_has_the_expected_amplitudes_and_probabilities() {
        let mut state = StateVector::new(2).unwrap();
        state.h(0).unwrap();
        state.cx(0, 1).unwrap();
        let p = state.probabilities();
        for (actual, expected) in p.iter().zip([0.5, 0.0, 0.0, 0.5]) {
            assert!((actual - expected).abs() < 1e-12);
        }
        assert!((state.amplitudes()[3].re - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
    }

    #[test]
    fn gates_preserve_phase_and_qubit_order() {
        let mut state = StateVector::new(2).unwrap();
        state.x(1).unwrap();
        state.z(1).unwrap();
        assert_eq!(state.amplitudes()[2].re, -1.0);
        state.cx(1, 0).unwrap();
        assert_eq!(state.amplitudes()[3].re, -1.0);
    }

    #[test]
    fn invalid_operations_do_not_change_the_state() {
        let mut state = StateVector::new(2).unwrap();
        let before = state.amplitudes().to_vec();
        assert!(state.h(2).is_err());
        assert_eq!(state.cx(0, 0), Err(StateVectorError::DuplicateQubit));
        assert_eq!(state.amplitudes(), before);
        assert!(StateVector::new(MAX_STATEVECTOR_QUBITS + 1).is_err());
    }
}
