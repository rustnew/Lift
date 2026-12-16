use serde::{Deserialize, Serialize};

/// A complex number represented as (real, imaginary).
pub type Complex = (f64, f64);

/// A complex matrix stored as a flat Vec of (real, imag) tuples.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComplexMatrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<Complex>,
}

impl ComplexMatrix {
    pub fn new(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![(0.0, 0.0); rows * cols],
        }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Self::new(n, n);
        for i in 0..n {
            m.data[i * n + i] = (1.0, 0.0);
        }
        m
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> Complex {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: Complex) {
        self.data[r * self.cols + c] = val;
    }

    /// Conjugate transpose (dagger).
    pub fn dagger(&self) -> Self {
        let mut result = Self::new(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                let (re, im) = self.get(r, c);
                result.set(c, r, (re, -im));
            }
        }
        result
    }

    /// Matrix multiply: self * other.
    pub fn mul(&self, other: &Self) -> Option<Self> {
        if self.cols != other.rows {
            return None;
        }
        let mut result = Self::new(self.rows, other.cols);
        for i in 0..self.rows {
            for j in 0..other.cols {
                let mut sum = (0.0, 0.0);
                for k in 0..self.cols {
                    let (ar, ai) = self.get(i, k);
                    let (br, bi) = other.get(k, j);
                    sum.0 += ar * br - ai * bi;
                    sum.1 += ar * bi + ai * br;
                }
                result.set(i, j, sum);
            }
        }
        Some(result)
    }

    /// Trace of a square matrix.
    pub fn trace(&self) -> Option<Complex> {
        if self.rows != self.cols {
            return None;
        }
        let mut sum = (0.0, 0.0);
        for i in 0..self.rows {
            let (re, im) = self.get(i, i);
            sum.0 += re;
            sum.1 += im;
        }
        Some(sum)
    }
}

/// Kraus channel: a quantum channel described by Kraus operators {K_i}
/// such that Sum(K_i† K_i) = I.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KrausChannel {
    pub operators: Vec<ComplexMatrix>,
    pub dimension: usize,
}

impl KrausChannel {
    /// Create a new Kraus channel from a set of operators.
    /// Reject empty, malformed, non-finite or non-trace-preserving operators.
    pub fn new(operators: Vec<ComplexMatrix>) -> Option<Self> {
        if operators.is_empty() {
            return None;
        }
        let dim = operators[0].rows;
        let elements = dim.checked_mul(dim)?;
        if dim == 0
            || operators.iter().any(|op| {
                op.rows != dim
                    || op.cols != dim
                    || op.data.len() != elements
                    || op
                        .data
                        .iter()
                        .any(|&(r, i)| !r.is_finite() || !i.is_finite())
            })
        {
            return None;
        }
        let mut completeness = ComplexMatrix::new(dim, dim);
        for op in &operators {
            let product = op.dagger().mul(op)?;
            for (sum, element) in completeness.data.iter_mut().zip(product.data) {
                sum.0 += element.0;
                sum.1 += element.1;
            }
        }
        for r in 0..dim {
            for c in 0..dim {
                let (re, im) = completeness.get(r, c);
                let expected = if r == c { 1.0 } else { 0.0 };
                if !re.is_finite()
                    || !im.is_finite()
                    || (re - expected).abs() > 1e-9
                    || im.abs() > 1e-9
                {
                    return None;
                }
            }
        }
        Some(Self {
            operators,
            dimension: dim,
        })
    }

    /// Compose two channels: apply `self` first, then `other`.
    pub fn compose(&self, other: &KrausChannel) -> Option<KrausChannel> {
        if Self::new(self.operators.clone())?.dimension != self.dimension
            || Self::new(other.operators.clone())?.dimension != other.dimension
        {
            return None;
        }
        if self.dimension != other.dimension {
            return None;
        }
        let mut new_ops = Vec::with_capacity(self.operators.len() * other.operators.len());
        for ki in &other.operators {
            for kj in &self.operators {
                if let Some(prod) = ki.mul(kj) {
                    new_ops.push(prod);
                }
            }
        }
        KrausChannel::new(new_ops)
    }

    /// Average gate fidelity of this channel relative to identity.
    /// F_avg = (d * F_e + 1) / (d + 1), where F_e = entanglement fidelity.
    pub fn average_gate_fidelity(&self) -> f64 {
        if Self::new(self.operators.clone()).map_or(true, |c| c.dimension != self.dimension) {
            return f64::NAN;
        }
        let d = self.dimension as f64;
        let f_e: f64 = self
            .operators
            .iter()
            .filter_map(ComplexMatrix::trace)
            .map(|(r, i)| r * r + i * i)
            .sum::<f64>()
            / (d * d);
        (d * f_e + 1.0) / (d + 1.0)
    }

    /// Depolarizing channel: rho -> (1-p) rho + p I/d, for one to four qubits.
    /// Panics for invalid parameters. Use `try_depolarizing` for fallible input.
    pub fn depolarizing(p: f64, n_qubits: u32) -> Self {
        Self::try_depolarizing(p, n_qubits).expect("invalid depolarizing channel parameters")
    }

    /// Checked construction. The explicit Pauli basis is capped at four qubits
    /// to bound its exponential storage (4^n matrices of dimension 2^n).
    pub fn try_depolarizing(p: f64, n_qubits: u32) -> Result<Self, String> {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) || !(1..=4).contains(&n_qubits) {
            return Err("depolarizing requires finite p in [0,1] and 1..=4 qubits".into());
        }
        let d = 1usize << n_qubits;
        let mut operators = Vec::with_capacity(d * d);
        for pauli in 0..d * d {
            let scale = if pauli == 0 {
                (1.0 - p + p / (d * d) as f64).sqrt()
            } else {
                (p / (d * d) as f64).sqrt()
            };
            let mut matrix = ComplexMatrix::new(d, d);
            for col in 0..d {
                let mut row = col;
                let mut phase = (scale, 0.0);
                for q in 0..n_qubits {
                    let digit = (pauli >> (2 * q)) & 3;
                    let bit = (col >> q) & 1;
                    match digit {
                        1 => row ^= 1 << q,
                        2 => {
                            row ^= 1 << q;
                            let sign = if bit == 0 { 1.0 } else { -1.0 };
                            phase = (-sign * phase.1, sign * phase.0);
                        }
                        3 if bit == 1 => phase = (-phase.0, -phase.1),
                        _ => {}
                    }
                }
                matrix.set(row, col, phase);
            }
            operators.push(matrix);
        }
        Self::new(operators).ok_or_else(|| "invalid generated depolarizing channel".into())
    }

    /// Amplitude damping channel (T1 process): γ = 1 - e^(-t/T1)
    pub fn amplitude_damping(gamma: f64) -> Self {
        assert!(
            gamma.is_finite() && (0.0..=1.0).contains(&gamma),
            "invalid damping probability"
        );
        let mut k0 = ComplexMatrix::new(2, 2);
        k0.set(0, 0, (1.0, 0.0));
        k0.set(1, 1, ((1.0 - gamma).sqrt(), 0.0));

        let mut k1 = ComplexMatrix::new(2, 2);
        k1.set(0, 1, (gamma.sqrt(), 0.0));

        Self {
            operators: vec![k0, k1],
            dimension: 2,
        }
    }

    /// Phase damping channel (T2 dephasing): λ = 1 - e^(-t/T_φ)
    pub fn phase_damping(lambda: f64) -> Self {
        assert!(
            lambda.is_finite() && (0.0..=1.0).contains(&lambda),
            "invalid damping probability"
        );
        let mut k0 = ComplexMatrix::new(2, 2);
        k0.set(0, 0, (1.0, 0.0));
        k0.set(1, 1, ((1.0 - lambda).sqrt(), 0.0));

        let mut k1 = ComplexMatrix::new(2, 2);
        k1.set(1, 1, (lambda.sqrt(), 0.0));

        Self {
            operators: vec![k0, k1],
            dimension: 2,
        }
    }

    /// Pauli channel: ρ → (1-px-py-pz)*ρ + px*X*ρ*X + py*Y*ρ*Y + pz*Z*ρ*Z
    pub fn pauli(px: f64, py: f64, pz: f64) -> Self {
        assert!(
            [px, py, pz]
                .iter()
                .all(|p| p.is_finite() && (0.0..=1.0).contains(p))
                && px + py + pz <= 1.0,
            "invalid Pauli probabilities"
        );
        let p_id = 1.0 - px - py - pz;
        let mut k_id = ComplexMatrix::identity(2);
        for i in 0..2 {
            k_id.set(i, i, (p_id.sqrt(), 0.0));
        }

        let sqpx = px.sqrt();
        let mut kx = ComplexMatrix::new(2, 2);
        kx.set(0, 1, (sqpx, 0.0));
        kx.set(1, 0, (sqpx, 0.0));

        let sqpy = py.sqrt();
        let mut ky = ComplexMatrix::new(2, 2);
        ky.set(0, 1, (0.0, -sqpy));
        ky.set(1, 0, (0.0, sqpy));

        let sqpz = pz.sqrt();
        let mut kz = ComplexMatrix::new(2, 2);
        kz.set(0, 0, (sqpz, 0.0));
        kz.set(1, 1, (-sqpz, 0.0));

        Self {
            operators: vec![k_id, kx, ky, kz],
            dimension: 2,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_identity_channel_fidelity() {
        let id = KrausChannel::new(vec![ComplexMatrix::identity(2)]);
        assert!(id.is_some());
        let ch = id.unwrap();
        let f = ch.average_gate_fidelity();
        assert!((f - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_depolarizing_fidelity() {
        let ch = KrausChannel::depolarizing(0.01, 1);
        let f = ch.average_gate_fidelity();
        assert!(f > 0.99 && f <= 1.0);
    }

    #[test]
    fn test_amplitude_damping() {
        let ch = KrausChannel::amplitude_damping(0.05);
        let f = ch.average_gate_fidelity();
        assert!(f > 0.9 && f <= 1.0);
    }

    #[test]
    fn test_phase_damping() {
        let ch = KrausChannel::phase_damping(0.03);
        let f = ch.average_gate_fidelity();
        assert!(f > 0.9 && f <= 1.0);
    }

    #[test]
    fn test_pauli_channel() {
        let ch = KrausChannel::pauli(0.01, 0.01, 0.01);
        let f = ch.average_gate_fidelity();
        assert!(f > 0.9 && f <= 1.0);
    }

    #[test]
    fn test_compose_channels() {
        let c1 = KrausChannel::depolarizing(0.01, 1);
        let c2 = KrausChannel::amplitude_damping(0.02);
        let composed = c1.compose(&c2);
        assert!(composed.is_some());
        let f = composed.unwrap().average_gate_fidelity();
        assert!(f > 0.9 && f <= 1.0);
    }

    #[test]
    fn test_complex_matrix_dagger() {
        let mut m = ComplexMatrix::new(2, 2);
        m.set(0, 0, (1.0, 0.0));
        m.set(0, 1, (0.0, 1.0));
        m.set(1, 0, (0.0, -1.0));
        m.set(1, 1, (1.0, 0.0));
        let d = m.dagger();
        assert_eq!(d.get(0, 0), (1.0, 0.0));
        assert_eq!(d.get(0, 1), (0.0, 1.0));
        assert_eq!(d.get(1, 0), (0.0, -1.0));
        assert_eq!(d.get(1, 1), (1.0, 0.0));
    }
}
