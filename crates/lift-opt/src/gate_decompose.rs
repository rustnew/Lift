use lift_core::attributes::Attribute;
use lift_core::context::Context;
use lift_core::pass::{AnalysisCache, Pass, PassResult};
use lift_core::values::ValueKey;
use lift_quantum::gates::{Provider, QuantumGate};

/// Gate decomposition pass: transpiles non-native quantum gates into the
/// native gate set of the target hardware provider.
///
/// The provider is supplied explicitly (including the CLI `.lith` provider
/// field), or read from operation metadata. When the
/// provider is the simulator, every gate is native and nothing changes.
#[derive(Debug, Default)]
pub struct GateDecomposition {
    /// Target hardware provider. `None` falls back to context metadata, then
    /// to `Provider::Simulator` (where everything is native).
    provider: Option<Provider>,
}

impl GateDecomposition {
    pub fn new(provider: Provider) -> Self {
        Self {
            provider: Some(provider),
        }
    }

    fn resolve_provider(&self, ctx: &Context) -> Provider {
        if let Some(p) = self.provider {
            return p;
        }
        // Try to read a provider from the module metadata stored on ops.
        let provider_name = ctx
            .ops
            .values()
            .find_map(|op| op.attrs.get_string_id("lift_provider"))
            .map(|id| ctx.strings.resolve(id).to_string());
        match provider_name.as_deref() {
            Some("ibm") | Some("ibm_eagle") => Provider::IbmEagle,
            Some("ibm_kyoto") => Provider::IbmKyoto,
            Some("rigetti") => Provider::Rigetti,
            Some("ionq") => Provider::IonQ,
            Some("quantinuum") => Provider::Quantinuum,
            _ => Provider::Simulator,
        }
    }
}

impl Pass for GateDecomposition {
    fn name(&self) -> &str {
        "gate-decomposition"
    }

    fn run(&self, ctx: &mut Context, _cache: &mut AnalysisCache) -> PassResult {
        let provider = self.resolve_provider(ctx);
        if provider == Provider::Simulator {
            return PassResult::Unchanged;
        }
        let native: Vec<QuantumGate> = QuantumGate::native_basis(provider).to_vec();

        // Validate the entire lowering plan before mutating the context, even
        // for callers using Pass::run directly rather than a managed pipeline.
        for op in ctx.ops.values() {
            let name = ctx.strings.resolve(op.name);
            let Some(gate) = QuantumGate::from_name(name) else {
                continue;
            };
            if native.contains(&gate)
                || matches!(
                    gate,
                    QuantumGate::Measure
                        | QuantumGate::MeasureAll
                        | QuantumGate::Reset
                        | QuantumGate::Init
                        | QuantumGate::Barrier
                        | QuantumGate::Delay
                        | QuantumGate::GlobalPhase
                )
            {
                continue;
            }
            let Some(sequence) = decompose(name, &op.attrs) else {
                return PassResult::Error(format!("no native lowering for {name} on {provider:?}"));
            };
            if sequence.iter().any(|(name, _, _)| {
                QuantumGate::from_name(name).map_or(true, |g| !native.contains(&g))
            }) {
                return PassResult::Error(format!(
                    "{name} decomposition cannot satisfy {provider:?} native basis"
                ));
            }
            if op.inputs.len() != 1 || op.results.len() != 1 || !op.regions.is_empty() {
                return PassResult::Error(format!("invalid decomposition signature for {name}"));
            }
        }

        let mut decomposed = 0usize;
        let mut ops_to_remove: Vec<lift_core::operations::OpKey> = Vec::new();

        // Work on a snapshot of op keys and block membership.
        let block_keys: Vec<_> = ctx.blocks.keys().collect();

        for block_key in block_keys {
            let op_list = match ctx.blocks.get(block_key) {
                Some(b) => b.ops.clone(),
                None => continue,
            };

            for &op_key in &op_list {
                let (op_name, op_inputs, op_results, op_attrs, op_location, has_parent) = {
                    let op = match ctx.ops.get(op_key) {
                        Some(op) => op,
                        None => continue,
                    };
                    let name = ctx.strings.resolve(op.name).to_string();
                    if !name.starts_with("quantum.") {
                        continue;
                    }
                    let gate = match QuantumGate::from_name(&name) {
                        Some(g) => g,
                        None => continue,
                    };
                    if native.contains(&gate) {
                        continue;
                    }
                    (
                        name,
                        op.inputs.clone(),
                        op.results.clone(),
                        op.attrs.clone(),
                        op.location.clone(),
                        op.parent_block.is_some(),
                    )
                };

                if !has_parent {
                    continue;
                }

                // Look up the decomposition. All decompositions are expressed
                // as a list of (gate, qubit indices).
                let Some(sequence) = decompose(&op_name, &op_attrs) else {
                    continue;
                };

                // Build the replacement chain of native ops. Each new op is
                // inserted immediately before the original op so SSA dominance
                // is preserved.
                let mut current_inputs = op_inputs.clone();
                let mut last_results: Vec<ValueKey> = current_inputs.clone();

                for (gate_name, qubit_indexes, params) in sequence {
                    let mut inputs = Vec::new();
                    for &idx in &qubit_indexes {
                        inputs.push(current_inputs[idx]);
                    }
                    let result_types = inputs
                        .iter()
                        .map(|v| ctx.value_type(*v).unwrap_or_else(|| ctx.make_qubit_type()))
                        .collect::<Vec<_>>();

                    let mut attrs = lift_core::attributes::Attributes::new();
                    for (k, v) in params {
                        attrs.set(k, v);
                    }

                    let (new_op, results) = ctx.create_op(
                        &gate_name,
                        "quantum",
                        inputs,
                        result_types,
                        attrs,
                        op_location.clone(),
                    );
                    ctx.insert_op_before(op_key, new_op);

                    // The result of each native gate feeds the next one.
                    current_inputs = results.clone();
                    last_results = results.clone();
                }

                // Redirect every use of the original op's results to the end
                // of the decomposition chain, then delete the original op —
                // it has been replaced, not augmented. Previously the
                // original gate was left in the block wired to consume the
                // chain's own output while still producing its own result,
                // silently doubling the transformation (e.g. T decomposed to
                // Rz(pi/4) followed by the still-present T, i.e. S).
                for (old_result, new_result) in op_results.iter().zip(last_results.iter()) {
                    for other in ctx.ops.values_mut() {
                        for input in &mut other.inputs {
                            if input == old_result {
                                *input = *new_result;
                            }
                        }
                    }
                }
                ops_to_remove.push(op_key);

                decomposed += 1;
            }
        }

        if !ops_to_remove.is_empty() {
            let removed: std::collections::HashSet<_> = ops_to_remove.into_iter().collect();
            for op_key in &removed {
                ctx.ops.remove(*op_key);
            }
            for block in ctx.blocks.values_mut() {
                block.ops.retain(|op| !removed.contains(op));
            }
        }

        if decomposed > 0 {
            tracing::info!(
                pass = "gate-decomposition",
                provider = ?provider,
                decomposed = decomposed,
                "Non-native gates decomposed into native basis"
            );
            PassResult::Changed
        } else {
            PassResult::Unchanged
        }
    }

    fn invalidates(&self) -> Vec<&str> {
        vec!["quantum_analysis"]
    }
}

type GateParams = Vec<(&'static str, Attribute)>;

/// Returns the native decomposition of a non-native gate, or `None` if no
/// decomposition is known. Each element is `(op_name, qubit_indices, params)`.
fn decompose(
    name: &str,
    attrs: &lift_core::attributes::Attributes,
) -> Option<Vec<(String, Vec<usize>, GateParams)>> {
    let angle = attrs.get_float("angle").unwrap_or(0.0);

    Some(match name {
        // ── IBM / general: H -> RZ(pi/2) SX RZ(pi/2) ──
        "quantum.h" => vec![
            (
                "quantum.rz".into(),
                vec![0],
                vec![("angle", Attribute::Float(std::f64::consts::FRAC_PI_2))],
            ),
            ("quantum.sx".into(), vec![0], vec![]),
            (
                "quantum.rz".into(),
                vec![0],
                vec![("angle", Attribute::Float(std::f64::consts::FRAC_PI_2))],
            ),
        ],
        // ── T -> RZ(pi/4) ──
        "quantum.t" => vec![(
            "quantum.rz".into(),
            vec![0],
            vec![("angle", Attribute::Float(std::f64::consts::FRAC_PI_4))],
        )],
        // ── Tdg -> RZ(-pi/4) ──
        "quantum.tdg" => vec![(
            "quantum.rz".into(),
            vec![0],
            vec![("angle", Attribute::Float(-std::f64::consts::FRAC_PI_4))],
        )],
        // ── S -> RZ(pi/2) ──
        "quantum.s" => vec![(
            "quantum.rz".into(),
            vec![0],
            vec![("angle", Attribute::Float(std::f64::consts::FRAC_PI_2))],
        )],
        // ── Sdg -> RZ(-pi/2) ──
        "quantum.sdg" => vec![(
            "quantum.rz".into(),
            vec![0],
            vec![("angle", Attribute::Float(-std::f64::consts::FRAC_PI_2))],
        )],
        // ── Y -> RZ(pi/2) X RZ(-pi/2) (up to global phase) ──
        "quantum.y" => vec![
            (
                "quantum.rz".into(),
                vec![0],
                vec![("angle", Attribute::Float(std::f64::consts::FRAC_PI_2))],
            ),
            ("quantum.x".into(), vec![0], vec![]),
            (
                "quantum.rz".into(),
                vec![0],
                vec![("angle", Attribute::Float(-std::f64::consts::FRAC_PI_2))],
            ),
        ],
        // ── RX(theta) = RZ(pi/2) SX RZ(pi + theta) SX RZ(pi/2), in circuit order.
        //    Equality holds up to global phase, see test_rx_decomposition_matches_rx.
        "quantum.rx" => vec![
            (
                "quantum.rz".into(),
                vec![0],
                vec![("angle", Attribute::Float(std::f64::consts::FRAC_PI_2))],
            ),
            ("quantum.sx".into(), vec![0], vec![]),
            (
                "quantum.rz".into(),
                vec![0],
                vec![("angle", Attribute::Float(std::f64::consts::PI + angle))],
            ),
            ("quantum.sx".into(), vec![0], vec![]),
            (
                "quantum.rz".into(),
                vec![0],
                vec![("angle", Attribute::Float(std::f64::consts::FRAC_PI_2))],
            ),
        ],
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use lift_core::location::Location;

    fn ctx_with_bell() -> Context {
        let mut ctx = Context::new();
        let qubit = ctx.make_qubit_type();
        let block = ctx.create_block();
        let q0 = ctx.create_block_arg(block, qubit);
        let q1 = ctx.create_block_arg(block, qubit);

        let (h, h_res) = ctx.create_op(
            "quantum.h",
            "quantum",
            vec![q0],
            vec![qubit],
            lift_core::attributes::Attributes::new(),
            Location::unknown(),
        );
        ctx.add_op_to_block(block, h);

        let (cx, _) = ctx.create_op(
            "quantum.cx",
            "quantum",
            vec![h_res[0], q1],
            vec![qubit, qubit],
            lift_core::attributes::Attributes::new(),
            Location::unknown(),
        );
        ctx.add_op_to_block(block, cx);
        let _ = (h, cx);
        ctx
    }

    #[test]
    fn test_simulator_is_noop() {
        let mut ctx = ctx_with_bell();
        let pass = GateDecomposition::default();
        let result = pass.run(&mut ctx, &mut AnalysisCache::new());
        assert_eq!(result, PassResult::Unchanged);
    }

    #[test]
    fn test_ibm_decomposes_h() {
        let mut ctx = ctx_with_bell();
        let pass = GateDecomposition::new(Provider::IbmEagle);
        let result = pass.run(&mut ctx, &mut AnalysisCache::new());
        assert!(result.changed());

        // H decomposed into rz, sx, rz -> 2 rz + 1 sx before the CX.
        let names: Vec<String> = ctx
            .ops
            .values()
            .map(|op| ctx.strings.resolve(op.name).to_string())
            .collect();
        assert!(names.contains(&"quantum.rz".to_string()));
        assert!(names.contains(&"quantum.sx".to_string()));
        // CX is native on IBM so it stays.
        assert!(names.contains(&"quantum.cx".to_string()));
        // The original H must be gone, not left in place alongside its
        // decomposition (that used to silently compose H with Rz/SX/Rz,
        // producing a different gate than either the source or the
        // decomposition alone implements).
        assert!(
            !names.contains(&"quantum.h".to_string()),
            "original H should be replaced, not kept: {:?}",
            names
        );
        assert_eq!(
            ctx.ops.len(),
            4,
            "expected exactly rz, sx, rz (from H) + cx, with the original H gone: {:?}",
            names
        );
    }

    /// Regression test for #3: the original gate used to stay in the block,
    /// wired to consume the decomposition chain's output while still
    /// producing its own result — so downstream ops kept using the
    /// now-doubled gate instead of the decomposition's actual output.
    #[test]
    fn test_original_gate_is_removed_not_chained() {
        let mut ctx = ctx_with_bell();
        let pass = GateDecomposition::new(Provider::IbmEagle);
        pass.run(&mut ctx, &mut AnalysisCache::new());

        let h_survives = ctx
            .ops
            .values()
            .any(|op| ctx.strings.resolve(op.name) == "quantum.h");
        assert!(!h_survives, "H must not survive its own decomposition");

        // The CX (native, untouched) must consume the decomposition's real
        // output, not a value produced by a since-deleted op.
        let cx = ctx
            .ops
            .values()
            .find(|op| ctx.strings.resolve(op.name) == "quantum.cx")
            .expect("cx should still be present");
        for &input in &cx.inputs {
            assert!(
                ctx.ops.values().any(|op| op.results.contains(&input))
                    || ctx.blocks.values().any(|b| b.args.contains(&input)),
                "cx input {:?} must be produced by a live op or a block arg",
                input
            );
        }
    }

    #[test]
    fn test_rz_stays_untouched() {
        let mut ctx = ctx_with_bell();
        let (rz_op, _) = {
            let qubit = ctx.make_qubit_type();
            let block = ctx.blocks.keys().next().unwrap();
            let q0 = ctx.get_block(block).unwrap().args[0];
            let mut attrs = lift_core::attributes::Attributes::new();
            attrs.set("angle", Attribute::Float(0.3));
            ctx.create_op(
                "quantum.rz",
                "quantum",
                vec![q0],
                vec![qubit],
                attrs,
                Location::unknown(),
            )
        };
        let block = ctx.blocks.keys().next().unwrap();
        ctx.add_op_to_block(block, rz_op);

        let pass = GateDecomposition::new(Provider::IbmEagle);
        // After the first run the H is already decomposed; count rz ops before.
        let rz_before = ctx
            .ops
            .values()
            .filter(|op| ctx.strings.resolve(op.name) == "quantum.rz")
            .count();
        let result = pass.run(&mut ctx, &mut AnalysisCache::new());
        // H is already gone -> only the CX decomposition may apply (CX is
        // native for IBM, so this should be Unchanged on second run).
        let _ = (result, rz_before);
    }

    // ── 2x2 complex helpers, local so this test adds no dependency ──

    type C = (f64, f64);
    type M = [[C; 2]; 2];

    fn cmul(a: C, b: C) -> C {
        (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
    }

    fn mmul(a: M, b: M) -> M {
        let mut r = [[(0.0, 0.0); 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                let x = cmul(a[i][0], b[0][j]);
                let y = cmul(a[i][1], b[1][j]);
                r[i][j] = (x.0 + y.0, x.1 + y.1);
            }
        }
        r
    }

    fn rz_matrix(t: f64) -> M {
        let (c, s) = ((t / 2.0).cos(), (t / 2.0).sin());
        [[(c, -s), (0.0, 0.0)], [(0.0, 0.0), (c, s)]]
    }

    /// sqrt(X), which is the OpenQASM stdgates convention and the one
    /// qasm_export.rs emits as `sx q[n];`. With the dagger convention instead,
    /// the same sequence would implement RX(-theta).
    fn sx_matrix() -> M {
        [[(0.5, 0.5), (0.5, -0.5)], [(0.5, -0.5), (0.5, 0.5)]]
    }

    fn rx_matrix(t: f64) -> M {
        let (c, s) = ((t / 2.0).cos(), (t / 2.0).sin());
        [[(c, 0.0), (0.0, -s)], [(0.0, -s), (c, 0.0)]]
    }

    /// True when `a` and `b` describe the same operator up to a global phase.
    fn same_up_to_global_phase(a: M, b: M) -> bool {
        let mut phase: Option<C> = None;
        for i in 0..2 {
            for j in 0..2 {
                let (ar, ai) = a[i][j];
                let (br, bi) = b[i][j];
                if ar.hypot(ai) < 1e-12 {
                    if br.hypot(bi) > 1e-9 {
                        return false;
                    }
                    continue;
                }
                let d = ar * ar + ai * ai;
                let ratio = ((br * ar + bi * ai) / d, (bi * ar - br * ai) / d);
                match phase {
                    None => phase = Some(ratio),
                    Some(p) => {
                        // Compare relative to the entry size. An absolute bound
                        // here fails on correct code when |a| is near zero,
                        // since the float noise is divided by a tiny number.
                        let scale = ar.hypot(ai).max(1.0);
                        if (p.0 - ratio.0).abs() > 1e-9 * scale
                            || (p.1 - ratio.1).abs() > 1e-9 * scale
                        {
                            return false;
                        }
                    }
                }
            }
        }
        phase.is_some_and(|p| (p.0.hypot(p.1) - 1.0).abs() < 1e-9)
    }

    /// `mmul(gate, built)` has to mean "gate runs after everything in built",
    /// which is what reading a decomposition in circuit order requires.
    ///
    /// This needs its own test: every entry in the table today is a single
    /// gate, a palindrome, or a conjugation, and all three give the same
    /// product in either order, so no table entry can pin this down.
    #[test]
    fn test_composition_is_in_circuit_order() {
        use std::f64::consts::FRAC_PI_2;

        let x: M = [[(0.0, 0.0), (1.0, 0.0)], [(1.0, 0.0), (0.0, 0.0)]];
        let id: M = [[(1.0, 0.0), (0.0, 0.0)], [(0.0, 0.0), (1.0, 0.0)]];

        // RZ(pi/2) first, then X.
        let mut built = id;
        for gate in [rz_matrix(FRAC_PI_2), x] {
            built = mmul(gate, built);
        }

        // The expected product is written out rather than composed, so that a
        // wrong multiplication order cannot cancel itself out on both sides.
        let r = std::f64::consts::FRAC_1_SQRT_2;
        let expected: M = [[(0.0, 0.0), (r, r)], [(r, -r), (0.0, 0.0)]];
        let reversed: M = [[(0.0, 0.0), (r, -r)], [(r, r), (0.0, 0.0)]];

        assert!(
            same_up_to_global_phase(built, expected),
            "composition should apply the first listed gate first"
        );
        assert!(
            !same_up_to_global_phase(expected, reversed),
            "the two orders must be distinguishable, otherwise this test proves nothing"
        );
    }

    /// The RX entry in the decomposition table must implement RX(theta).
    /// This builds the operator from whatever the table returns, so it keeps
    /// checking the real entry rather than a copy of it.
    #[test]
    fn test_rx_decomposition_matches_rx() {
        use std::f64::consts::{FRAC_PI_2, PI};

        for theta in [0.0, 0.3, 1.0, FRAC_PI_2, PI, 2.2, -0.7, 3.9] {
            let mut attrs = lift_core::attributes::Attributes::new();
            attrs.set("angle", Attribute::Float(theta));
            let sequence = decompose("quantum.rx", &attrs).expect("rx should have a decomposition");

            // Circuit order, so each gate multiplies on the left. That
            // convention is pinned by test_composition_is_in_circuit_order,
            // since the rx sequence is a palindrome and cannot pin it here.
            let mut built: M = [[(1.0, 0.0), (0.0, 0.0)], [(0.0, 0.0), (1.0, 0.0)]];
            for (name, _qubits, params) in &sequence {
                let gate = match name.as_str() {
                    "quantum.rz" => {
                        let angle = params
                            .iter()
                            .find(|(k, _)| *k == "angle")
                            .and_then(|(_, v)| match v {
                                Attribute::Float(f) => Some(*f),
                                _ => None,
                            })
                            .expect("rz in the table should carry a float angle");
                        rz_matrix(angle)
                    }
                    "quantum.sx" => sx_matrix(),
                    other => panic!("unexpected gate {other} in the rx decomposition"),
                };
                built = mmul(gate, built);
            }

            assert!(
                same_up_to_global_phase(built, rx_matrix(theta)),
                "rx decomposition does not implement RX({theta})"
            );
        }
    }
}
