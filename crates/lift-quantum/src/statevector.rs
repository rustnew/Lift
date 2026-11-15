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
