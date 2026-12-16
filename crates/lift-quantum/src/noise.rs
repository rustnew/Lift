use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum NoiseModel {
    Ideal,
    Depolarizing {
        p: f64,
    },
    AmplitudeDamping {
        gamma: f64,
    },
    PhaseDamping {
        gamma: f64,
    },
    BitFlip {
        p: f64,
    },
    PhaseFlip {
        p: f64,
    },
    ThermalRelaxation {
        t1_us: f64,
        t2_us: f64,
        gate_time_us: f64,
    },
    Kraus {
        operators: Vec<Vec<(f64, f64)>>,
    },
    Composed(Vec<NoiseModel>),
}

impl NoiseModel {
    /// Fidelity estimate; Kraus channels use exact average gate fidelity relative
    /// to identity. Malformed Kraus operators return NaN, never a placeholder.
    /// Composed scalar estimates remain a product heuristic.
    pub fn fidelity(&self) -> f64 {
        match self {
            NoiseModel::Ideal => 1.0,
            NoiseModel::Depolarizing { p } => 1.0 - p,
            NoiseModel::AmplitudeDamping { gamma } => 1.0 - gamma / 2.0,
            NoiseModel::PhaseDamping { gamma } => 1.0 - gamma / 2.0,
            NoiseModel::BitFlip { p } => 1.0 - p,
            NoiseModel::PhaseFlip { p } => 1.0 - p,
            NoiseModel::ThermalRelaxation {
                t1_us,
                t2_us,
                gate_time_us,
            } => {
                let p1 = (-gate_time_us / t1_us).exp();
                let p2 = (-gate_time_us / t2_us).exp();
                (1.0 + p1 + 2.0 * p2) / 4.0
            }
            NoiseModel::Kraus { operators } => {
                let Some(first) = operators.first() else {
                    return f64::NAN;
                };
                let d = (first.len() as f64).sqrt() as usize;
                if d == 0 || d.checked_mul(d) != Some(first.len()) {
                    return f64::NAN;
                }
                let matrices = operators
                    .iter()
                    .map(|data| crate::kraus::ComplexMatrix {
                        rows: d,
                        cols: d,
                        data: data.clone(),
                    })
                    .collect();
                crate::kraus::KrausChannel::new(matrices)
                    .map(|ch| ch.average_gate_fidelity())
                    .unwrap_or(f64::NAN)
            }
            NoiseModel::Composed(models) => models.iter().map(|m| m.fidelity()).product(),
        }
    }

    /// Checked estimate for consumers that must reject malformed models.
    pub fn try_fidelity(&self) -> Result<f64, String> {
        let value = self.fidelity();
        if value.is_finite() && (0.0..=1.0).contains(&value) {
            Ok(value)
        } else {
            Err("invalid noise model or Kraus channel".into())
        }
    }

    pub fn compose(&self, other: &NoiseModel) -> NoiseModel {
        match (self, other) {
            (NoiseModel::Ideal, m) | (m, NoiseModel::Ideal) => m.clone(),
            _ => NoiseModel::Composed(vec![self.clone(), other.clone()]),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateNoise {
    pub gate_fidelity: f64,
    pub gate_time_us: f64,
    pub noise: NoiseModel,
}

impl GateNoise {
    pub fn ideal() -> Self {
        Self {
            gate_fidelity: 1.0,
            gate_time_us: 0.0,
            noise: NoiseModel::Ideal,
        }
    }

    pub fn with_depolarizing(fidelity: f64, gate_time: f64) -> Self {
        Self {
            gate_fidelity: fidelity,
            gate_time_us: gate_time,
            noise: NoiseModel::Depolarizing { p: 1.0 - fidelity },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CircuitNoise {
    pub total_fidelity: f64,
    pub gate_count: usize,
    pub two_qubit_count: usize,
    pub circuit_depth: usize,
    pub total_time_us: f64,
}

impl CircuitNoise {
    pub fn new() -> Self {
        Self {
            total_fidelity: 1.0,
            gate_count: 0,
            two_qubit_count: 0,
            circuit_depth: 0,
            total_time_us: 0.0,
        }
    }

    pub fn add_gate(&mut self, noise: &GateNoise, is_two_qubit: bool) {
        self.total_fidelity *= noise.gate_fidelity;
        self.gate_count += 1;
        // Calls represent a serial sequence; graph analysis replaces this with
        // the dependency depth when independent gates are present.
        self.circuit_depth += 1;
        self.total_time_us += noise.gate_time_us;
        if is_two_qubit {
            self.two_qubit_count += 1;
        }
    }

    pub fn meets_threshold(&self, min_fidelity: f64) -> bool {
        self.total_fidelity >= min_fidelity
    }
}

impl Default for CircuitNoise {
    fn default() -> Self {
        Self::new()
    }
}
