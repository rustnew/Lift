use crate::types::*;
use std::collections::HashMap;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("Missing required field: {0}")]
    MissingField(String),
    #[error("Invalid value for {field}: {value}")]
    InvalidValue { field: String, value: String },
    #[error("Parse error at line {line}: {message}")]
    ParseError { line: usize, message: String },
}

#[derive(Debug)]
pub struct ConfigParser;

impl ConfigParser {
    pub fn new() -> Self {
        Self
    }

    pub fn parse(&self, source: &str) -> Result<LithConfig, ConfigError> {
        let mut config = LithConfig::default();
        let mut current_section = String::new();
        let mut kv_map: HashMap<String, HashMap<String, String>> = HashMap::new();

        for (line_num, line) in source.lines().enumerate() {
            let trimmed = strip_comment(line).trim();

            if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("//") {
                continue;
            }

            // Section header: [section]
            if trimmed.starts_with('[') && trimmed.ends_with(']') {
                current_section = trimmed[1..trimmed.len() - 1].to_string();
                kv_map.entry(current_section.clone()).or_default();
                continue;
            }

            // Key = value
            if let Some((key, value)) = trimmed.split_once('=') {
                let key = key.trim().to_string();
                let raw = value.trim();
                if raw.starts_with('"') != raw.ends_with('"') || raw == "\"" {
                    return Err(ConfigError::ParseError {
                        line: line_num + 1,
                        message: "unterminated quoted value".into(),
                    });
                }
                let value = raw.trim_matches('"').to_string();
                kv_map
                    .entry(current_section.clone())
                    .or_default()
                    .insert(key, value);
            } else {
                return Err(ConfigError::ParseError {
                    line: line_num + 1,
                    message: format!("Expected key = value, got: {}", trimmed),
                });
            }
        }

        // Apply parsed values to config
        if let Some(target) = kv_map.get("target") {
            if let Some(backend) = target.get("backend") {
                config.target.backend = backend.clone();
            }
            if let Some(device) = target.get("device") {
                config.target.device = Some(device.clone());
            }
            if let Some(precision) = target.get("precision") {
                config.target.precision = Some(precision.clone());
            }
        }

        if let Some(budget) = kv_map.get("budget") {
            if let Some(v) = budget.get("max_flops") {
                config.budget.max_flops = Some(parse_value(v, "budget.max_flops")?);
            }
            if let Some(v) = budget.get("max_memory_bytes") {
                config.budget.max_memory_bytes = Some(parse_value(v, "budget.max_memory_bytes")?);
            }
            if let Some(v) = budget.get("max_time_ms") {
                config.budget.max_time_ms = Some(parse_value(v, "budget.max_time_ms")?);
            }
            if let Some(v) = budget.get("min_fidelity") {
                config.budget.min_fidelity = Some(parse_value(v, "budget.min_fidelity")?);
            }
            if let Some(v) = budget.get("max_circuit_depth") {
                config.budget.max_circuit_depth = Some(parse_value(v, "budget.max_circuit_depth")?);
            }
        }

        if let Some(opt) = kv_map.get("optimisation") {
            if let Some(level) = opt.get("level") {
                config.optimisation.level = match level.as_str() {
                    "O0" | "0" => OptLevel::O0,
                    "O1" | "1" => OptLevel::O1,
                    "O2" | "2" => OptLevel::O2,
                    "O3" | "3" => OptLevel::O3,
                    _ => {
                        return Err(ConfigError::InvalidValue {
                            field: "optimisation.level".into(),
                            value: level.clone(),
                        })
                    }
                };
            }
            if let Some(max_iter) = opt.get("max_iterations") {
                config.optimisation.max_iterations =
                    parse_value(max_iter, "optimisation.max_iterations")?;
            }
            if let Some(passes) = opt.get("passes") {
                config.optimisation.passes = passes
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            if let Some(disabled) = opt.get("disabled_passes") {
                config.optimisation.disabled_passes = disabled
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
        }

        if let Some(sim) = kv_map.get("simulation") {
            if let Some(v) = sim.get("shape_propagation") {
                config.simulation.enable_shape_propagation =
                    parse_value(v, "simulation.shape_propagation")?;
            }
            if let Some(v) = sim.get("flop_counting") {
                config.simulation.enable_flop_counting =
                    parse_value(v, "simulation.flop_counting")?;
            }
            if let Some(v) = sim.get("memory_analysis") {
                config.simulation.enable_memory_analysis =
                    parse_value(v, "simulation.memory_analysis")?;
            }
            if let Some(v) = sim.get("noise_simulation") {
                config.simulation.enable_noise_simulation =
                    parse_value(v, "simulation.noise_simulation")?;
            }
        }

        if let Some(quantum) = kv_map.get("quantum") {
            let qc = QuantumConfig {
                topology: quantum
                    .get("topology")
                    .cloned()
                    .unwrap_or_else(|| "linear".into()),
                num_qubits: quantum
                    .get("num_qubits")
                    .map(|v| parse_value(v, "quantum.num_qubits"))
                    .transpose()?
                    .unwrap_or(5),
                error_mitigation: quantum.get("error_mitigation").cloned(),
                shots: quantum
                    .get("shots")
                    .map(|v| parse_value(v, "quantum.shots"))
                    .transpose()?,
                provider: quantum
                    .get("provider")
                    .map(|v| {
                        QuantumProvider::from_str_opt(v).ok_or_else(|| ConfigError::InvalidValue {
                            field: "quantum.provider".into(),
                            value: v.clone(),
                        })
                    })
                    .transpose()?,
            };
            config.quantum = Some(qc);
        }

        validate(&config)?;
        Ok(config)
    }

    pub fn parse_json(&self, json: &str) -> Result<LithConfig, ConfigError> {
        let config = serde_json::from_str(json).map_err(|e| ConfigError::ParseError {
            line: 0,
            message: format!("JSON parse error: {}", e),
        })?;
        validate(&config)?;
        Ok(config)
    }
}

fn parse_value<T: std::str::FromStr>(value: &str, field: &str) -> Result<T, ConfigError> {
    value.parse().map_err(|_| ConfigError::InvalidValue {
        field: field.into(),
        value: value.into(),
    })
}

fn strip_comment(line: &str) -> &str {
    let mut quoted = false;
    let mut escaped = false;
    for (i, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if quoted && ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == '"' {
            quoted = !quoted;
        }
        if !quoted && (ch == '#' || line[i..].starts_with("//")) {
            return &line[..i];
        }
    }
    line
}

fn validate(config: &LithConfig) -> Result<(), ConfigError> {
    let invalid = |field: &str, value: String| ConfigError::InvalidValue {
        field: field.into(),
        value,
    };
    if let Some(t) = config.budget.max_time_ms {
        if !t.is_finite() || t < 0.0 {
            return Err(invalid("budget.max_time_ms", t.to_string()));
        }
    }
    if let Some(f) = config.budget.min_fidelity {
        if !f.is_finite() || !(0.0..=1.0).contains(&f) {
            return Err(invalid("budget.min_fidelity", f.to_string()));
        }
    }
    if config.optimisation.max_iterations == 0 {
        return Err(invalid("optimisation.max_iterations", "0".into()));
    }
    if let Some(q) = &config.quantum {
        if q.num_qubits == 0 {
            return Err(invalid("quantum.num_qubits", "0".into()));
        }
        if q.shots == Some(0) {
            return Err(invalid("quantum.shots", "0".into()));
        }
        if !["linear", "grid", "heavy_hex", "all_to_all", "tree"].contains(&q.topology.as_str()) {
            return Err(invalid("quantum.topology", q.topology.clone()));
        }
    }
    Ok(())
}

impl Default for ConfigParser {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comments_preserve_quoted_hash_and_slashes() {
        let config=ConfigParser::new().parse("[target]\ndevice=\"url://host#part\" # comment\n[optimisation]\nlevel=\"O3\" // comment\n[budget]\nmax_flops=100 # comment\n").unwrap();
        assert_eq!(config.target.device.as_deref(), Some("url://host#part"));
        assert_eq!(config.budget.max_flops, Some(100));
        assert_eq!(config.optimisation.level, OptLevel::O3);
    }

    #[test]
    fn invalid_settings_fail_instead_of_disabling_constraints() {
        for source in [
            "[budget]\nmax_flops=nope",
            "[budget]\nmax_memory_bytes=-1",
            "[budget]\nmax_time_ms=NaN",
            "[budget]\nmin_fidelity=1.1",
            "[quantum]\nnum_qubits=nope",
            "[quantum]\nnum_qubits=0",
            "[quantum]\nshots=-1",
            "[quantum]\nprovider=unknown",
            "[quantum]\ntopology=unknown",
            "[optimisation]\nmax_iterations=nope",
            "[simulation]\nnoise_simulation=yes",
            "[target]\ndevice=\"unterminated",
        ] {
            assert!(ConfigParser::new().parse(source).is_err(), "{source}");
        }
    }

    #[test]
    fn test_parse_lith_config() {
        let src = r#"
[target]
backend = "cuda"
device = "A100"
precision = "fp16"

[budget]
max_flops = 1000000000
max_memory_bytes = 80000000000

[optimisation]
level = O3
max_iterations = 20

[simulation]
shape_propagation = true
flop_counting = true
"#;
        let parser = ConfigParser::new();
        let config = parser.parse(src).unwrap();
        assert_eq!(config.target.backend, "cuda");
        assert_eq!(config.optimisation.level, OptLevel::O3);
        assert_eq!(config.budget.max_flops, Some(1000000000));
    }

    #[test]
    fn test_parse_quantum_config() {
        let src = r#"
[target]
backend = "qasm"

[quantum]
topology = "grid"
num_qubits = 27
shots = 4096

[budget]
min_fidelity = 0.95
"#;
        let parser = ConfigParser::new();
        let config = parser.parse(src).unwrap();
        assert!(config.quantum.is_some());
        assert_eq!(config.quantum.as_ref().unwrap().num_qubits, 27);
        assert_eq!(config.budget.min_fidelity, Some(0.95));
    }
}
