use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "lift")]
#[command(version = env!("CARGO_PKG_VERSION"))]
#[command(about = "LIFT — Language for Intelligent Frameworks and Technologies")]
#[command(
    long_about = "Unified IR for AI and Quantum Computing: Simulate → Predict → Optimise → Compile"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,

    /// Verbose output
    #[arg(short, long, global = true)]
    verbose: bool,
}

#[derive(Subcommand)]
enum Commands {
    /// Verify a .lif file (SSA, types, linearity)
    Verify {
        /// Path to .lif source file
        #[arg(value_name = "FILE")]
        file: PathBuf,
    },
    /// Analyse a .lif file (FLOP count, memory, noise)
    Analyse {
        /// Path to .lif source file
        #[arg(value_name = "FILE")]
        file: PathBuf,
        /// Output format (text, json)
        #[arg(short, long, default_value = "text", value_parser = ["text", "json"])]
        format: String,
    },
    /// Print the IR in human-readable form
    Print {
        /// Path to .lif source file
        #[arg(value_name = "FILE")]
        file: PathBuf,
    },
    /// Optimise a .lif file
    Optimise {
        /// Path to .lif source file
        #[arg(value_name = "FILE")]
        file: PathBuf,
        /// Configuration file (.lith)
        #[arg(short, long)]
        config: Option<PathBuf>,
        /// Output file
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Simulate and predict performance
    Predict {
        /// Path to .lif source file
        #[arg(value_name = "FILE")]
        file: PathBuf,
        /// Target device (a100, h100)
        #[arg(short, long, default_value = "a100")]
        device: String,
        /// Also predict quantum fidelity/shots (superconducting, trapped_ion, neutral_atom)
        #[arg(long, value_name = "HARDWARE")]
        quantum: Option<String>,
        /// Target precision for quantum shot count estimation
        #[arg(long, default_value_t = 0.01)]
        precision: f64,
        /// Also print energy and CO2 estimates
        #[arg(long)]
        energy: bool,
        /// Number of GPUs for energy estimation
        #[arg(long, default_value_t = 1)]
        num_gpus: usize,
        /// Permit partial static estimates with explicit warnings
        #[arg(long)]
        allow_incomplete: bool,
    },
    /// Export to target backend
    Export {
        /// Path to .lif source file
        #[arg(value_name = "FILE")]
        file: PathBuf,
        /// Target backend (llvm, qasm, onnx)
        #[arg(short, long)]
        backend: String,
        /// Output file
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// ONNX encoding (binary by default when writing a file)
        #[arg(long, value_parser = ["binary", "text", "json"])]
        format: Option<String>,
    },
}

fn main() {
    let cli = Cli::parse();

    // Initialize tracing
    let filter = if cli.verbose { "debug" } else { "info" };
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(filter)
        .with_target(false)
        .init();

    let result = match cli.command {
        Commands::Verify { file } => cmd_verify(&file),
        Commands::Analyse { file, format } => cmd_analyse(&file, &format),
        Commands::Print { file } => cmd_print(&file),
        Commands::Optimise {
            file,
            config,
            output,
        } => cmd_optimise(&file, config.as_deref(), output.as_deref()),
        Commands::Predict {
            file,
            device,
            quantum,
            precision,
            energy,
            num_gpus,
            allow_incomplete,
        } => cmd_predict(
            &file,
            &device,
            quantum.as_deref(),
            precision,
            energy,
            num_gpus,
            allow_incomplete,
        ),
        Commands::Export {
            file,
            backend,
            output,
            format,
        } => cmd_export(&file, &backend, output.as_deref(), format.as_deref()),
    };

    if let Err(e) = result {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    }
}

fn load_and_parse(path: &std::path::Path) -> Result<lift_core::Context, String> {
    use std::io::Read;
    const MAX_SOURCE_BYTES: u64 = 64 * 1024 * 1024;
    let file =
        std::fs::File::open(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
    let mut source = String::new();
    file.take(MAX_SOURCE_BYTES + 1)
        .read_to_string(&mut source)
        .map_err(|e| format!("Failed to read input: {e}"))?;
    if source.len() as u64 > MAX_SOURCE_BYTES {
        return Err("source exceeds 64 MiB limit".into());
    }

    let mut lexer = lift_ast::Lexer::new(&source);
    let tokens = lexer.tokenize().to_vec();
    if !lexer.errors().is_empty() {
        return Err(format!("Lexer errors: {:?}", lexer.errors()));
    }

    let mut parser = lift_ast::Parser::new(tokens);
    let program = parser
        .parse()
        .map_err(|e| format!("Parse errors: {:?}", e))?;

    let mut ctx = lift_core::Context::new();
    let mut builder = lift_ast::IrBuilder::new();
    builder.build_program(&mut ctx, &program)?;

    validate_context(&ctx)?;

    Ok(ctx)
}

fn full_registry() -> lift_core::DialectRegistry {
    let mut registry = lift_core::DialectRegistry::new();
    lift_core::dialect::register_builtin_dialects(&mut registry);
    lift_tensor::dialect::register_tensor_dialect(&mut registry);
    lift_quantum::dialect::register_quantum_dialect(&mut registry);
    lift_hybrid::dialect::register_hybrid_dialect(&mut registry);
    registry
}

fn validate_context(ctx: &lift_core::Context) -> Result<(), String> {
    let registry = full_registry();
    for op in ctx.ops.values() {
        let dialect = ctx.strings.resolve(op.dialect);
        if !registry.has(dialect) {
            return Err(format!("Unregistered dialect: {dialect}"));
        }
    }
    lift_core::verifier::verify_with_dialects(ctx, &registry)
        .map_err(|errors| format!("IR verification failed: {errors:?}"))
}

fn cmd_verify(path: &std::path::Path) -> Result<(), String> {
    let ctx = load_and_parse(path)?;
    println!("Verification passed: {}", path.display());
    println!("  Values: {}", ctx.values.len());
    println!("  Operations: {}", ctx.ops.len());
    println!("  Blocks: {}", ctx.blocks.len());
    println!("  Regions: {}", ctx.regions.len());
    Ok(())
}

fn cmd_analyse(path: &std::path::Path, format: &str) -> Result<(), String> {
    let ctx = load_and_parse(path)?;
    let report = lift_sim::analyze_module(&ctx);
    let quantum = lift_sim::analyze_quantum_ops(&ctx);

    match format {
        "json" => {
            let json =
                serde_json::to_string_pretty(&report).map_err(|e| format!("JSON error: {}", e))?;
            println!("{}", json);
        }
        _ => {
            println!("=== LIFT Analysis Report ===");
            println!("File: {}", path.display());
            println!();
            println!("Operations: {}", report.num_ops);
            println!("  Tensor ops: {}", report.num_tensor_ops);
            println!("  Quantum ops: {}", report.num_quantum_ops);
            println!("  Hybrid ops: {}", report.num_hybrid_ops);
            println!();
            println!("Compute:");
            println!("  Total FLOPs: {}", format_flops(report.total_flops));
            println!(
                "  Total memory: {}",
                format_bytes(report.total_memory_bytes)
            );
            println!("  Peak memory: {}", format_bytes(report.peak_memory_bytes));

            if quantum.gate_count > 0 {
                println!();
                println!("Quantum:");
                println!("  Qubits: {}", quantum.num_qubits_used);
                println!("  Gate count: {}", quantum.gate_count);
                println!("  1Q gates: {}", quantum.one_qubit_gates);
                println!("  2Q gates: {}", quantum.two_qubit_gates);
                println!("  Measurements: {}", quantum.measurements);
                println!("  Estimated fidelity: {:.6}", quantum.estimated_fidelity);
            }

            if !report.op_breakdown.is_empty() {
                println!();
                println!("Op breakdown:");
                let mut ops: Vec<_> = report.op_breakdown.iter().collect();
                ops.sort_by(|a, b| b.1.cmp(a.1));
                for (name, count) in ops {
                    println!("  {}: {}", name, count);
                }
            }
        }
    }

    Ok(())
}

fn cmd_print(path: &std::path::Path) -> Result<(), String> {
    let ctx = load_and_parse(path)?;
    let output = lift_core::printer::print_ir(&ctx);
    println!("{}", output);
    Ok(())
}

fn cmd_optimise(
    path: &std::path::Path,
    config_path: Option<&std::path::Path>,
    output_path: Option<&std::path::Path>,
) -> Result<(), String> {
    let mut ctx = load_and_parse(path)?;

    let config = if let Some(cp) = config_path {
        let src =
            std::fs::read_to_string(cp).map_err(|e| format!("Failed to read config: {}", e))?;
        lift_config::ConfigParser::new()
            .parse(&src)
            .map_err(|e| format!("Config parse error: {}", e))?
    } else {
        lift_config::LithConfig::default()
    };

    let mut pm = lift_core::PassManager::new();

    // Resolve the effective pass pipeline (explicit passes, else by level).
    let effective = config.optimisation.effective_passes();

    tracing::info!(
        "Optimisation level {:?}: running {} passes (default pipeline when no explicit passes)",
        config.optimisation.level,
        effective.len()
    );

    let unknown = config.optimisation.validate();
    if !unknown.is_empty() {
        return Err(format!(
            "Unknown optimisation passes: {}",
            unknown.join(", ")
        ));
    }

    // Add passes based on config
    for pass_name in &effective {
        match pass_name.as_str() {
            "canonicalize" => pm.add_pass(Box::new(lift_opt::Canonicalize)),
            "constant-folding" => pm.add_pass(Box::new(lift_opt::ConstantFolding)),
            "dce" => pm.add_pass(Box::new(lift_opt::DeadCodeElimination)),
            "tensor-fusion" => pm.add_pass(Box::new(lift_opt::TensorFusion)),
            "gate-cancellation" => pm.add_pass(Box::new(lift_opt::GateCancellation)),
            "rotation-merge" => pm.add_pass(Box::new(lift_opt::RotationMerge)),
            "flash-attention" => pm.add_pass(Box::new(lift_opt::FlashAttentionPass::default())),
            "cse" => pm.add_pass(Box::new(lift_opt::CommonSubexprElimination)),
            "quantisation-pass" => pm.add_pass(Box::new(lift_opt::QuantisationPass::default())),
            "noise-aware-schedule" => pm.add_pass(Box::new(lift_opt::NoiseAwareSchedule)),
            "layout-mapping" => pm.add_pass(Box::new(lift_opt::LayoutMapping)),
            "real-routing" => {
                let qc = config.quantum.as_ref();
                let num_qubits = qc.map(|q| q.num_qubits).unwrap_or(8);
                let topology = match qc.map(|q| q.topology.as_str()) {
                    Some("grid") => lift_quantum::DeviceTopology::grid(4, 4),
                    Some("heavy_hex") => lift_quantum::DeviceTopology::heavy_hex(num_qubits),
                    Some("all_to_all") => lift_quantum::DeviceTopology::all_to_all(num_qubits),
                    Some("tree") => lift_quantum::DeviceTopology::tree(num_qubits),
                    _ => lift_quantum::DeviceTopology::linear(num_qubits),
                };
                pm.add_pass(Box::new(lift_opt::RealRouting::new(topology)))
            }
            "gate-decomposition" => {
                let provider = config
                    .quantum
                    .as_ref()
                    .and_then(|q| q.provider)
                    .map(|p| match p {
                        lift_config::QuantumProvider::Ibm => lift_quantum::Provider::IbmEagle,
                        lift_config::QuantumProvider::IbmKyoto => lift_quantum::Provider::IbmKyoto,
                        lift_config::QuantumProvider::Rigetti => lift_quantum::Provider::Rigetti,
                        lift_config::QuantumProvider::IonQ => lift_quantum::Provider::IonQ,
                        lift_config::QuantumProvider::Quantinuum => {
                            lift_quantum::Provider::Quantinuum
                        }
                        lift_config::QuantumProvider::Simulator => {
                            lift_quantum::Provider::Simulator
                        }
                    })
                    .unwrap_or(lift_quantum::Provider::Simulator);
                pm.add_pass(Box::new(lift_opt::GateDecomposition::new(provider)))
            }
            _ => {
                tracing::warn!("Unknown pass: {}", pass_name);
            }
        }
    }

    let results = pm.run_all_with_dialects(&mut ctx, &full_registry());

    println!("Optimisation results:");
    for (name, result) in &results {
        let status = match result {
            lift_core::PassResult::Changed => "changed",
            lift_core::PassResult::Unchanged => "unchanged",
            lift_core::PassResult::RolledBack => "rolled back",
            lift_core::PassResult::Error(e) => {
                eprintln!("  {} -> error: {}", name, e);
                "error"
            }
        };
        println!("  {} -> {}", name, status);
    }
    if results.iter().any(|(_, result)| {
        matches!(
            result,
            lift_core::PassResult::Error(_) | lift_core::PassResult::RolledBack
        )
    }) {
        return Err("Optimisation failed; no output was written".into());
    }

    enforce_optimisation_budgets(&ctx, &config)?;

    if let Some(out) = output_path {
        let ir = lift_core::printer::print_ir(&ctx);
        std::fs::write(out, ir).map_err(|e| format!("Failed to write output: {}", e))?;
        println!("Output written to: {}", out.display());
    }

    Ok(())
}

fn enforce_optimisation_budgets(
    ctx: &lift_core::Context,
    config: &lift_config::LithConfig,
) -> Result<(), String> {
    let limits = &config.budget;
    let tensor_limits = limits.max_flops.is_some()
        || limits.max_memory_bytes.is_some()
        || limits.max_time_ms.is_some();
    let quantum_limits = limits.min_fidelity.is_some() || limits.max_circuit_depth.is_some();
    if !tensor_limits && !quantum_limits {
        return Ok(());
    }
    let report = lift_sim::analyze_module(ctx);
    if report.num_hybrid_ops > 0 {
        return Err("Cannot enforce budgets for opaque hybrid execution".into());
    }
    let budget = lift_sim::cost::Budget {
        max_flops: limits.max_flops,
        max_memory_bytes: limits.max_memory_bytes,
        max_time_ms: limits.max_time_ms,
        min_fidelity: limits.min_fidelity,
        max_circuit_depth: limits.max_circuit_depth,
    };
    if tensor_limits {
        if !report.estimates_complete {
            return Err("Cannot enforce tensor budgets: analysis is incomplete".into());
        }
        budget.check_flops(report.total_flops)?;
        budget.check_memory(report.peak_memory_bytes)?;
        if let Some(max_time) = limits.max_time_ms {
            let model = match config
                .target
                .device
                .as_deref()
                .unwrap_or("a100")
                .to_ascii_lowercase()
                .as_str()
            {
                "a100" => lift_sim::cost::CostModel::a100(),
                "h100" => lift_sim::cost::CostModel::h100(),
                other => {
                    return Err(format!(
                        "Cannot enforce time budget: unsupported device {other}"
                    ))
                }
            };
            let predicted = lift_predict::predict_performance(&report, &model);
            if predicted.predicted_time_ms > max_time {
                return Err(format!(
                    "Time budget exceeded: {} > {} ms (static model)",
                    predicted.predicted_time_ms, max_time
                ));
            }
        }
    }
    if quantum_limits {
        if report.num_hybrid_ops > 0 {
            return Err("Cannot enforce quantum budgets for opaque hybrid operations".into());
        }
        let analysis = lift_sim::analyze_quantum_ops(ctx);
        budget.check_fidelity(analysis.estimated_fidelity)?;
        if let Some(max_depth) = limits.max_circuit_depth {
            if analysis.circuit_depth > max_depth {
                return Err(format!(
                    "Circuit depth budget exceeded: {} > {}",
                    analysis.circuit_depth, max_depth
                ));
            }
        }
    }
    Ok(())
}

fn cmd_predict(
    path: &std::path::Path,
    device: &str,
    quantum_hardware: Option<&str>,
    precision: f64,
    energy: bool,
    num_gpus: usize,
    allow_incomplete: bool,
) -> Result<(), String> {
    if !precision.is_finite() || precision <= 0.0 || precision > 1.0 {
        return Err("precision must be finite and in (0, 1]".into());
    }
    if num_gpus == 0 {
        return Err("num-gpus must be positive".into());
    }
    let ctx = load_and_parse(path)?;
    let report = lift_sim::analyze_module(&ctx);
    if !report.estimates_complete {
        if !allow_incomplete {
            return Err("performance estimates are incomplete; inspect 'analyse' warnings or explicitly use --allow-incomplete".into());
        }
        for warning in &report.warnings {
            eprintln!("Incomplete estimate: {warning}");
        }
    }

    let cost_model = match device {
        "a100" => lift_sim::cost::CostModel::a100(),
        "h100" => lift_sim::cost::CostModel::h100(),
        _ => return Err(format!("Unknown device: {}. Use 'a100' or 'h100'", device)),
    };

    let prediction = lift_predict::predict_performance(&report, &cost_model);

    println!("=== LIFT Performance Prediction ===");
    println!("Device: {}", device.to_uppercase());
    println!();
    println!("Compute time: {:.4} ms", prediction.compute_time_ms);
    println!("Memory time: {:.4} ms", prediction.memory_time_ms);
    println!("Predicted time: {:.4} ms", prediction.predicted_time_ms);
    println!(
        "Arithmetic intensity: {:.2} FLOP/byte",
        prediction.arithmetic_intensity
    );
    println!("Bottleneck: {}", prediction.bottleneck);

    if energy {
        let energy_model = match device {
            "a100" => lift_sim::cost::EnergyModel::a100(),
            "h100" => lift_sim::cost::EnergyModel::h100(),
            _ => unreachable!(),
        };
        let joules = energy_model.energy_joules(prediction.predicted_time_ms, num_gpus);
        let kwh = energy_model.energy_kwh(prediction.predicted_time_ms, num_gpus);
        let carbon_g = energy_model.carbon_grams(prediction.predicted_time_ms, num_gpus);

        println!();
        println!("=== Energy Estimate ({} GPU(s)) ===", num_gpus);
        println!("Energy: {:.4} J ({:.6} kWh)", joules, kwh);
        println!("CO2: {:.4} g", carbon_g);
    }

    if let Some(hardware) = quantum_hardware {
        let analysis = lift_sim::analyze_quantum_ops(&ctx);
        if analysis.gate_count == 0 {
            println!();
            println!("=== Quantum Prediction ===");
            println!("No quantum operations found in {}", path.display());
        } else {
            let quantum_cost_model = match hardware {
                "superconducting" => lift_sim::cost::QuantumCostModel::superconducting_default(),
                "trapped_ion" => lift_sim::cost::QuantumCostModel::trapped_ion_default(),
                "neutral_atom" => lift_sim::cost::QuantumCostModel::neutral_atom_default(),
                _ => {
                    return Err(format!(
                        "Unknown quantum hardware: {}. Use 'superconducting', 'trapped_ion', or 'neutral_atom'",
                        hardware
                    ))
                }
            };

            let qpred = lift_predict::predict_quantum(&analysis, &quantum_cost_model, precision);

            println!();
            println!("=== Quantum Prediction ({}) ===", hardware);
            println!("Estimated fidelity: {:.6}", qpred.estimated_fidelity);
            println!("Circuit time: {:.2} us", qpred.circuit_time_us);
            println!(
                "Shots needed (precision {:.4}): {}",
                precision, qpred.num_shots_for_precision
            );
            println!(
                "Total execution time: {:.4} ms",
                qpred.total_execution_time_ms
            );

            if energy {
                let energy_model = lift_sim::cost::EnergyModel::a100();
                let qjoules = energy_model
                    .quantum_energy_joules(qpred.circuit_time_us, analysis.num_qubits_used);
                println!("Quantum energy (per shot): {:.4} J", qjoules);
            }
        }
    }

    Ok(())
}

fn cmd_export(
    path: &std::path::Path,
    backend: &str,
    output_path: Option<&std::path::Path>,
    format: Option<&str>,
) -> Result<(), String> {
    let ctx = load_and_parse(path)?;

    let output = match backend {
        "llvm" => {
            if format.is_some() {
                return Err("--format is only supported for ONNX".into());
            }
            let exporter = lift_export::LlvmExporter::new();
            exporter
                .export(&ctx)
                .map_err(|e| format!("{}", e))?
                .into_bytes()
        }
        "qasm" => {
            let exporter = lift_export::QasmExporter::new();
            if format.is_some() {
                return Err("--format is only supported for ONNX".into());
            }
            exporter
                .export(&ctx)
                .map_err(|e| format!("{}", e))?
                .into_bytes()
        }
        "onnx" => {
            let exporter = lift_export::OnnxExporter::new();
            match format.unwrap_or(if output_path.is_some() {
                "binary"
            } else {
                "text"
            }) {
                "binary" if output_path.is_none() => {
                    return Err("binary ONNX requires --output".into())
                }
                "binary" => exporter.export_binary(&ctx).map_err(|e| e.to_string())?,
                "json" => exporter
                    .export_json(&ctx)
                    .map_err(|e| e.to_string())?
                    .into_bytes(),
                _ => exporter
                    .export(&ctx)
                    .map_err(|e| e.to_string())?
                    .into_bytes(),
            }
        }
        _ => {
            return Err(format!(
                "Unknown backend: {}. Use 'llvm', 'qasm', or 'onnx'",
                backend
            ))
        }
    };

    if let Some(out) = output_path {
        std::fs::write(out, &output).map_err(|e| format!("Failed to write output: {}", e))?;
        println!("Exported to: {}", out.display());
    } else {
        println!("{}", String::from_utf8(output).map_err(|e| e.to_string())?);
    }

    Ok(())
}

fn format_flops(flops: u64) -> String {
    if flops >= 1_000_000_000_000 {
        format!("{:.2} TFLOP", flops as f64 / 1e12)
    } else if flops >= 1_000_000_000 {
        format!("{:.2} GFLOP", flops as f64 / 1e9)
    } else if flops >= 1_000_000 {
        format!("{:.2} MFLOP", flops as f64 / 1e6)
    } else if flops >= 1_000 {
        format!("{:.2} KFLOP", flops as f64 / 1e3)
    } else {
        format!("{} FLOP", flops)
    }
}

fn format_bytes(bytes: u64) -> String {
    if bytes >= 1_073_741_824 {
        format!("{:.2} GiB", bytes as f64 / 1_073_741_824.0)
    } else if bytes >= 1_048_576 {
        format!("{:.2} MiB", bytes as f64 / 1_048_576.0)
    } else if bytes >= 1_024 {
        format!("{:.2} KiB", bytes as f64 / 1_024.0)
    } else {
        format!("{} B", bytes)
    }
}
