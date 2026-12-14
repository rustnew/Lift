//! Reproducible IR workload (no tensor execution):
//! cargo run --release -p lift-tests --example ir_stress -- 10000
use lift_ast::{IrBuilder, Lexer, Parser};
use lift_core::{verifier, Context, PassManager, PassResult};
use std::{fmt::Write, time::Instant};

fn parse(source: &str) -> Context {
    let mut lexer = Lexer::new(source);
    let tokens = lexer.tokenize().to_vec();
    assert!(lexer.errors().is_empty());
    let program = Parser::new(tokens).parse().unwrap();
    let mut ctx = Context::new();
    IrBuilder::new().build_program(&mut ctx, &program).unwrap();
    ctx
}

fn main() {
    let count: usize = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "10000".into())
        .parse()
        .unwrap();
    assert!((1..=1_000_000).contains(&count));
    let repeats: usize = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "1".into())
        .parse()
        .unwrap();
    assert!((1..=1000).contains(&repeats));
    for _iteration in 0..repeats {
        roundtrip(count);
        #[cfg(target_os = "linux")]
        if repeats > 1 {
            let status = std::fs::read_to_string("/proc/self/status").unwrap();
            if let Some(rss) = status.lines().find(|line| line.starts_with("VmRSS:")) {
                eprintln!("iteration={} {rss}", _iteration + 1);
            }
        }
    }
}

fn roundtrip(count: usize) {
    let mut source =
        "module @stress { func @chain(%v0: tensor<1x16xf32>) -> tensor<1x16xf32> {\n".to_string();
    for i in 1..=count {
        writeln!(
            source,
            "%v{i} = \"tensor.relu\"(%v{}) : (tensor<1x16xf32>) -> tensor<1x16xf32>",
            i - 1
        )
        .unwrap();
    }
    writeln!(source, "return %v{count} }} }}").unwrap();
    let start = Instant::now();
    let mut ctx = parse(&source);
    let parse_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    verifier::verify(&ctx).unwrap();
    let verify_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mut manager = PassManager::new();
    manager.add_pass(Box::new(lift_opt::Canonicalize));
    manager.add_pass(Box::new(lift_opt::CommonSubexprElimination));
    manager.add_pass(Box::new(lift_opt::DeadCodeElimination));
    let start = Instant::now();
    let results = manager.run_all(&mut ctx);
    assert!(results
        .iter()
        .all(|(_, r)| matches!(r, PassResult::Changed | PassResult::Unchanged)));
    let optimise_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    let printed = lift_core::printer::print_ir(&ctx);
    let reparsed = parse(&printed);
    verifier::verify(&reparsed).unwrap();
    assert_eq!(reparsed.ops.len(), count + 1);
    let roundtrip_ms = start.elapsed().as_secs_f64() * 1000.0;
    println!("ops,parse_ms,verify_ms,optimise_ms,roundtrip_ms");
    println!("{count},{parse_ms:.3},{verify_ms:.3},{optimise_ms:.3},{roundtrip_ms:.3}");
}
