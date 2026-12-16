use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Fixture(PathBuf);
impl Fixture {
    fn new(source: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "lift-cli-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("input.lif"), source).unwrap();
        Self(dir)
    }
    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_lift"))
            .arg(args[0])
            .arg(self.0.join("input.lif"))
            .args(&args[1..])
            .current_dir(&self.0)
            .output()
            .unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
const VALID: &str = "module @m { func @f(%x: tensor<2x2xf32>) -> tensor<2x2xf32> { return %x } }";

#[test]
fn every_command_rejects_invalid_ir_without_writing_output() {
    let fixture = Fixture::new("module @m { func @f(%x: f32) -> f32 { } }");
    for args in [
        vec!["verify"],
        vec!["print"],
        vec!["analyse", "--format", "json"],
        vec!["predict"],
        vec!["optimise", "-o", "out.lif"],
        vec!["export", "-b", "onnx", "-o", "out.onnx"],
    ] {
        let output = fixture.run(&args);
        assert!(!output.status.success(), "{args:?}");
        assert!(!fixture.0.join("out.lif").exists());
        assert!(!fixture.0.join("out.onnx").exists());
    }
}

#[test]
fn analysis_stdout_is_json_even_with_verbose_logging() {
    let fixture = Fixture::new(VALID);
    let output = fixture.run(&["analyse", "--format", "json", "--verbose"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap();
}

#[test]
fn invalid_numeric_options_and_formats_fail() {
    let fixture = Fixture::new(VALID);
    for args in [
        vec!["predict", "--precision", "NaN"],
        vec!["predict", "--precision", "0"],
        vec!["predict", "--num-gpus", "0"],
        vec!["analyse", "--format", "jsno"],
    ] {
        assert!(!fixture.run(&args).status.success(), "{args:?}");
    }
}

#[test]
fn a_failed_routing_pass_does_not_replace_existing_output() {
    let fixture = Fixture::new(
        r#"module @m { func @f(%a: qubit, %b: qubit, %c: qubit, %d: qubit) -> (qubit, qubit, qubit, qubit) {
        %e, %f = "quantum.cx"(%a, %d) : (qubit, qubit) -> (qubit, qubit)
        return %e, %b, %c, %f
    } }"#,
    );
    std::fs::write(
        fixture.0.join("config.lith"),
        "[optimisation]\npasses = real-routing\n[quantum]\nnum_qubits = 2\ntopology = \"linear\"\n",
    )
    .unwrap();
    std::fs::write(fixture.0.join("out.lif"), "existing output").unwrap();
    let output = fixture.run(&["optimise", "-c", "config.lith", "-o", "out.lif"]);
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("more qubits"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        std::fs::read_to_string(fixture.0.join("out.lif")).unwrap(),
        "existing output"
    );
}

#[test]
fn misspelled_pass_names_fail_instead_of_silently_skipping_work() {
    let fixture = Fixture::new(VALID);
    std::fs::write(
        fixture.0.join("config.lith"),
        "[optimisation]\npasses = dcee\n",
    )
    .unwrap();
    let output = fixture.run(&["optimise", "-c", "config.lith", "-o", "out.lif"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("dcee"));
    assert!(!fixture.0.join("out.lif").exists());
}

#[test]
fn violated_budgets_never_replace_existing_output() {
    let source = r#"module @m {func @f(%x:tensor<2xf32>)->tensor<2xf32>{
    %y="tensor.relu"(%x):(tensor<2xf32>)->tensor<2xf32> return %y }}"#;
    let fixture = Fixture::new(source);
    for budget in ["max_flops = 0", "max_memory_bytes = 1", "max_time_ms = 0"] {
        std::fs::write(
            fixture.0.join("config.lith"),
            format!("[budget]\n{budget}\n[optimisation]\nlevel=O0\n"),
        )
        .unwrap();
        std::fs::write(fixture.0.join("out.lif"), "existing output").unwrap();
        let output = fixture.run(&["optimise", "-c", "config.lith", "-o", "out.lif"]);
        assert!(
            !output.status.success(),
            "{budget}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            std::fs::read_to_string(fixture.0.join("out.lif")).unwrap(),
            "existing output"
        );
    }
}

#[test]
fn quantum_depth_and_fidelity_budgets_are_enforced() {
    let fixture = Fixture::new(
        r#"module @m {func @f(%q:qubit)->qubit{
    %a="quantum.h"(%q):(qubit)->qubit %b="quantum.x"(%a):(qubit)->qubit return %b }}"#,
    );
    for budget in ["max_circuit_depth = 1", "min_fidelity = 1.0"] {
        std::fs::write(
            fixture.0.join("config.lith"),
            format!("[budget]\n{budget}\n[optimisation]\nlevel=O0\n"),
        )
        .unwrap();
        assert!(!fixture
            .run(&["optimise", "-c", "config.lith", "-o", "out.lif"])
            .status
            .success());
        assert!(!fixture.0.join("out.lif").exists());
    }
}

#[test]
fn cli_rejects_invalid_quantum_contracts() {
    for source in [
        r#"module @m {func @f(%a:f32)->qubit{%q="quantum.h"(%a):(f32)->qubit return %q}}"#,
        r#"module @m {func @f(%a:qubit,%b:qubit)->qubit{%q="quantum.cx"(%a,%b):(qubit,qubit)->qubit return %q}}"#,
    ] {
        assert!(!Fixture::new(source).run(&["verify"]).status.success());
    }
}

#[test]
fn sufficient_budget_and_inline_comments_succeed() {
    let fixture = Fixture::new(VALID);
    std::fs::write(fixture.0.join("config.lith"),"[budget]\nmax_memory_bytes=100000 # sufficient\n[optimisation]\nlevel=\"O0\" // valid comment\n").unwrap();
    let output = fixture.run(&["optimise", "-c", "config.lith", "-o", "out.lif"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
