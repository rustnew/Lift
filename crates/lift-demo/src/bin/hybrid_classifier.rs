//! Runnable classical-quantum hybrid binary classifier.
//!
//! A classical linear encoder maps four features to two angles. A two-qubit
//! variational circuit simulates those angles and supplies Z expectations to
//! a classical logistic head. Parameters are trained end-to-end with finite
//! difference gradients and deterministic full-batch gradient descent.

use clap::Parser;
use lift_quantum::StateVector;

#[derive(Debug, Parser)]
#[command(about = "Train and evaluate a small CPU hybrid classical-quantum classifier")]
struct Args {
    /// Number of synthetic train/test examples.
    #[arg(long, default_value_t = 240)]
    samples: usize,
    /// Training epochs.
    #[arg(long, default_value_t = 45)]
    epochs: usize,
    /// Gradient descent step size.
    #[arg(long, default_value_t = 0.15)]
    learning_rate: f64,
    /// Finite-difference step used for gradients.
    #[arg(long, default_value_t = 0.01)]
    gradient_step: f64,
    /// Seed for deterministic synthetic data and initialization.
    #[arg(long, default_value_t = 17)]
    seed: u64,
    /// Write a JSON report to this path.
    #[arg(long)]
    json: Option<std::path::PathBuf>,
}

#[derive(Clone, Debug)]
struct Example {
    x: [f64; 4],
    y: f64,
}

#[derive(Clone, Debug)]
struct Model {
    encoder: [[f64; 4]; 2],
    encoder_bias: [f64; 2],
    quantum_weights: [f64; 2],
    head_bias: f64,
}

#[derive(serde::Serialize)]
struct Report {
    application: &'static str,
    samples: usize,
    train_samples: usize,
    test_samples: usize,
    epochs: usize,
    initial_loss: f64,
    final_loss: f64,
    test_accuracy: f64,
    quantum_qubits: usize,
    quantum_gates_per_prediction: usize,
    parameters: usize,
    training: &'static str,
    caveat: &'static str,
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn quantum_features(angles: [f64; 2]) -> Result<[f64; 2], String> {
    let mut state = StateVector::new(2).map_err(|e| e.to_string())?;
    // RY(theta) = H RZ(theta) H.
    for (q, theta) in angles.into_iter().enumerate() {
        state.h(q).map_err(|e| e.to_string())?;
        phase_z(&mut state, q, theta)?;
        state.h(q).map_err(|e| e.to_string())?;
    }
    state.cx(0, 1).map_err(|e| e.to_string())?;
    let probabilities = state.probabilities();
    let z0 = probabilities
        .iter()
        .enumerate()
        .map(|(i, p)| if i & 1 == 0 { *p } else { -*p })
        .sum();
    let z1 = probabilities
        .iter()
        .enumerate()
        .map(|(i, p)| if i & 2 == 0 { *p } else { -*p })
        .sum();
    Ok([z0, z1])
}

fn phase_z(state: &mut StateVector, qubit: usize, angle: f64) -> Result<(), String> {
    // RZ(theta) is diagonal. S and T are insufficient for continuous angles;
    // this helper uses a tiny private simulator extension exported by Lift.
    state.rz(qubit, angle).map_err(|e| e.to_string())
}

impl Model {
    fn predict(&self, x: &[f64; 4]) -> Result<f64, String> {
        let mut angles = [0.0; 2];
        for (i, angle) in angles.iter_mut().enumerate() {
            *angle = self.encoder[i]
                .iter()
                .zip(x)
                .map(|(w, x)| w * x)
                .sum::<f64>()
                + self.encoder_bias[i];
        }
        let q = quantum_features(angles)?;
        Ok(sigmoid(
            self.quantum_weights[0] * q[0] + self.quantum_weights[1] * q[1] + self.head_bias,
        ))
    }

    fn parameters(&self) -> Vec<f64> {
        self.encoder
            .iter()
            .flatten()
            .copied()
            .chain(self.encoder_bias)
            .chain(self.quantum_weights)
            .chain([self.head_bias])
            .collect()
    }

    fn set_parameters(&mut self, p: &[f64]) {
        let mut i = 0;
        for row in &mut self.encoder {
            for w in row {
                *w = p[i];
                i += 1;
            }
        }
        for b in &mut self.encoder_bias {
            *b = p[i];
            i += 1;
        }
        for w in &mut self.quantum_weights {
            *w = p[i];
            i += 1;
        }
        self.head_bias = p[i];
    }
}

fn loss(model: &Model, data: &[Example]) -> Result<f64, String> {
    let total = data
        .iter()
        .map(|e| {
            model
                .predict(&e.x)
                .map(|p| -(e.y * p.max(1e-12).ln() + (1.0 - e.y) * (1.0 - p).max(1e-12).ln()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(total.iter().sum::<f64>() / total.len() as f64)
}

fn make_data(n: usize, seed: u64) -> Vec<Example> {
    let mut rng = seed;
    let mut next = || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((rng >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    };
    (0..n)
        .map(|_| {
            let x = [next(), next(), next(), next()];
            let score = 1.25 * x[0] - 0.85 * x[1] + 0.65 * x[2] * x[3] + 0.18 * next();
            Example {
                x,
                y: if score > 0.0 { 1.0 } else { 0.0 },
            }
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    if args.samples < 20
        || args.epochs == 0
        || !args.learning_rate.is_finite()
        || args.learning_rate <= 0.0
        || args.gradient_step <= 0.0
        || !args.gradient_step.is_finite()
    {
        return Err("samples must be >=20, epochs and learning_rate positive".into());
    }
    let data = make_data(args.samples, args.seed);
    let split = (data.len() * 4 / 5).clamp(1, data.len() - 1);
    let (train, test) = data.split_at(split);
    let mut rng = args.seed ^ 0x9e3779b97f4a7c15;
    let mut rand = || {
        rng = rng
            .wrapping_mul(2862933555777941757)
            .wrapping_add(3037000493);
        ((rng >> 33) as f64 / (u32::MAX as f64) - 0.5) * 0.4
    };
    let mut model = Model {
        encoder: [
            [rand(), rand(), rand(), rand()],
            [rand(), rand(), rand(), rand()],
        ],
        encoder_bias: [rand(), rand()],
        quantum_weights: [rand(), rand()],
        head_bias: 0.0,
    };
    let initial_loss = loss(&model, train)?;
    for _ in 0..args.epochs {
        let params = model.parameters();
        let mut gradient = vec![0.0; params.len()];
        for i in 0..params.len() {
            let mut plus = model.clone();
            let mut p = params.clone();
            p[i] += args.gradient_step;
            plus.set_parameters(&p);
            let mut minus = model.clone();
            let mut p = params.clone();
            p[i] -= args.gradient_step;
            minus.set_parameters(&p);
            gradient[i] = (loss(&plus, train)? - loss(&minus, train)?) / (2.0 * args.gradient_step);
        }
        let updated: Vec<_> = params
            .iter()
            .zip(gradient)
            .map(|(p, g)| p - args.learning_rate * g)
            .collect();
        model.set_parameters(&updated);
    }
    let final_loss = loss(&model, train)?;
    let accuracy = test
        .iter()
        .map(|e| {
            model
                .predict(&e.x)
                .map(|p| if (p >= 0.5) == (e.y >= 0.5) { 1.0 } else { 0.0 })
        })
        .collect::<Result<Vec<_>, _>>()?
        .iter()
        .sum::<f64>()
        / test.len() as f64;
    let report = Report {
        application: "synthetic hybrid binary classifier",
        samples: args.samples,
        train_samples: train.len(),
        test_samples: test.len(),
        epochs: args.epochs,
        initial_loss,
        final_loss,
        test_accuracy: accuracy,
        quantum_qubits: 2,
        quantum_gates_per_prediction: 5,
        parameters: model.parameters().len(),
        training: "full batch gradient descent with central finite differences",
        caveat: "synthetic data; ideal state-vector simulation; no medical use",
    };
    println!("LIFT hybrid classifier\ntrain loss: {:.4} -> {:.4}\ntest accuracy: {:.1}% ({}/{})\nquantum circuit: {} qubits, {} gates/prediction\n", report.initial_loss, report.final_loss, report.test_accuracy * 100.0, (accuracy * test.len() as f64).round() as usize, test.len(), report.quantum_qubits, report.quantum_gates_per_prediction);
    if let Some(path) = args.json {
        std::fs::write(path, serde_json::to_vec_pretty(&report)?)?;
    }
    Ok(())
}
