use crate::blocks::BlockKey;
use crate::context::Context;
use crate::dialect::DialectRegistry;
use crate::operations::OpKey;
use crate::values::ValueKey;
use std::collections::HashSet;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum VerifyError {
    #[error("SSA violation: value {0:?} used but not defined")]
    UndefinedValue(ValueKey),

    #[error("SSA violation: value {0:?} defined more than once")]
    MultipleDefinition(ValueKey),

    #[error("Dominance violation: value {0:?} used before definition in block {1:?}")]
    DominanceViolation(ValueKey, BlockKey),

    #[error("Type mismatch in operation {op:?}: expected {expected}, got {actual}")]
    TypeMismatch {
        op: OpKey,
        expected: String,
        actual: String,
    },

    #[error("Linearity violation: qubit value {0:?} consumed more than once")]
    LinearityViolation(ValueKey),

    #[error("Linearity violation: qubit {0:?} not consumed (leaked)")]
    QubitLeaked(ValueKey),

    #[error("Branch linearity: arms consume different qubit sets at block {0:?}")]
    BranchLinearityMismatch(BlockKey),

    #[error("Dangling reference: {0}")]
    DanglingReference(String),

    #[error("Empty block {0:?} has no terminator")]
    MissingTerminator(BlockKey),

    #[error("Operation {0:?} has no parent block")]
    OrphanedOperation(OpKey),

    #[error("Block {0:?} has no parent region")]
    OrphanedBlock(BlockKey),

    #[error("Invalid operation: {0}")]
    InvalidOperation(String),

    #[error("Semantic error in operation {op:?}: {message}")]
    SemanticError { op: OpKey, message: String },
}

pub struct Verifier<'a> {
    ctx: &'a Context,
    errors: Vec<VerifyError>,
    defined: HashSet<ValueKey>,
    consumed_qubits: HashSet<ValueKey>,
}

impl<'a> Verifier<'a> {
    pub fn new(ctx: &'a Context) -> Self {
        Self {
            ctx,
            errors: Vec::new(),
            defined: HashSet::new(),
            consumed_qubits: HashSet::new(),
        }
    }

    pub fn verify_all(&mut self) -> Result<(), Vec<VerifyError>> {
        self.verify_handles()?;
        self.verify_ssa();
        self.verify_dominance();
        self.verify_function_scope();
        self.verify_well_formedness();
        self.verify_function_returns();
        self.verify_linearity();

        if self.errors.is_empty() {
            Ok(())
        } else {
            Err(std::mem::take(&mut self.errors))
        }
    }

    /// Runs SSA, well-formedness, linearity, and semantic (dialect) checks.
    pub fn verify_all_with_dialects(
        &mut self,
        registry: &DialectRegistry,
    ) -> Result<(), Vec<VerifyError>> {
        self.verify_handles()?;
        self.verify_ssa();
        self.verify_dominance();
        self.verify_function_scope();
        self.verify_well_formedness();
        self.verify_function_returns();
        self.verify_linearity();
        self.verify_semantics(registry);

        if self.errors.is_empty() {
            Ok(())
        } else {
            Err(std::mem::take(&mut self.errors))
        }
    }

    /// Validates each operation against its dialect's signature: the number of
    /// inputs/results and, where the dialect provides it, type compatibility.
    fn verify_semantics(&mut self, registry: &DialectRegistry) {
        for (op_key, op) in &self.ctx.ops {
            let dialect_name = self.ctx.strings.resolve(op.dialect);
            let op_name = self.ctx.strings.resolve(op.name);

            let dialect = match registry.get(dialect_name) {
                Some(d) => d,
                None => {
                    // Unknown dialect: skip semantic checks (core ops are
                    // validated by the core dialect when registered).
                    continue;
                }
            };

            if let Err(msg) = dialect.verify_op(op_name, op.inputs.len(), op.results.len()) {
                self.errors.push(VerifyError::SemanticError {
                    op: op_key,
                    message: msg,
                });
                continue;
            }
            if let Err(message) = dialect.verify_op_types(self.ctx, op) {
                self.errors.push(VerifyError::SemanticError {
                    op: op_key,
                    message,
                });
            }
        }
    }

    fn verify_ssa(&mut self) {
        let mut all_defined: HashSet<ValueKey> = HashSet::new();

        // Collect all defined values from block args
        for (block_key, block) in &self.ctx.blocks {
            for &arg_key in &block.args {
                if !all_defined.insert(arg_key) {
                    self.errors.push(VerifyError::MultipleDefinition(arg_key));
                }
            }
            let _ = block_key;
        }

        // Collect all defined values from operation results
        for (_op_key, op) in &self.ctx.ops {
            for &result_key in &op.results {
                if !all_defined.insert(result_key) {
                    self.errors
                        .push(VerifyError::MultipleDefinition(result_key));
                }
            }
        }

        // Verify all uses are defined
        for (_op_key, op) in &self.ctx.ops {
            for &input_key in &op.inputs {
                if !all_defined.contains(&input_key) {
                    self.errors.push(VerifyError::UndefinedValue(input_key));
                }
            }
        }

        self.defined = all_defined;
    }

    // Validate public integer handles before any infallible interner access.
    fn verify_handles(&self) -> Result<(), Vec<VerifyError>> {
        use crate::{attributes::Attribute, types::CoreType};
        let string = |id| self.ctx.strings.try_resolve(id).is_some();
        let ty = |id| self.ctx.types.try_resolve(id).is_some();
        let mut valid = self.ctx.values.values().all(|v| ty(v.ty));
        for i in 0..self.ctx.types.len() {
            let kind =
                self.ctx
                    .types
                    .resolve(crate::types::TypeId(crate::interning::TypeInternId(
                        i as u32,
                    )));
            let preceding = |id: crate::types::TypeId| (id.0 .0 as usize) < i;
            valid &= match kind {
                CoreType::Tuple(ids) => ids.iter().all(|id| preceding(*id)),
                CoreType::Function { params, returns } => {
                    params.iter().chain(returns).all(|id| preceding(*id))
                }
                CoreType::Opaque { dialect, name, .. } => string(*dialect) && string(*name),
                _ => true,
            };
        }
        let mut attrs = Vec::new();
        for op in self.ctx.ops.values() {
            valid &= string(op.name) && string(op.dialect);
            attrs.extend(op.attrs.iter().map(|(_, v)| (v, 0usize)));
        }
        for module in &self.ctx.modules {
            valid &= string(module.name);
            for f in &module.functions {
                valid &= string(f.name) && f.params.iter().chain(&f.returns).all(|id| ty(*id));
            }
        }
        while let Some((attr, depth)) = attrs.pop() {
            if depth >= 64 {
                valid = false;
                break;
            }
            match attr {
                Attribute::String(id) => valid &= string(*id),
                Attribute::Type(id) => valid &= ty(*id),
                Attribute::Float(value) => valid &= value.is_finite(),
                Attribute::Array(a) => attrs.extend(a.iter().map(|a| (a, depth + 1))),
                Attribute::Dict(a) => attrs.extend(a.values().map(|a| (a, depth + 1))),
                _ => {}
            }
        }
        if valid {
            Ok(())
        } else {
            Err(vec![VerifyError::InvalidOperation(
                "invalid/cyclic interned handle or excessive attribute nesting".into(),
            )])
        }
    }

    /// Reject references between functions while permitting captures within
    /// nested regions. This does not replace cross-block dominance checking.
    fn verify_function_scope(&mut self) {
        use std::collections::HashMap;

        let mut value_owners = HashMap::new();
        let mut op_owners = HashMap::new();
        let functions = self.ctx.modules.iter().flat_map(|m| m.functions.iter());
        for (function_id, function) in functions.enumerate() {
            let mut regions: Vec<_> = function.body.into_iter().collect();
            let mut visited = HashSet::new();
            while let Some(region_key) = regions.pop() {
                if !visited.insert(region_key) {
                    continue;
                }
                let Some(region) = self.ctx.regions.get(region_key) else {
                    continue;
                };
                for block in region
                    .blocks
                    .iter()
                    .filter_map(|key| self.ctx.blocks.get(*key))
                {
                    for &arg in &block.args {
                        value_owners.insert(arg, function_id);
                    }
                    for &op_key in &block.ops {
                        let Some(op) = self.ctx.ops.get(op_key) else {
                            continue;
                        };
                        op_owners.insert(op_key, function_id);
                        for &result in &op.results {
                            value_owners.insert(result, function_id);
                        }
                        regions.extend(op.regions.iter().copied());
                    }
                }
            }
        }
        for (op_key, function_id) in op_owners {
            let op = &self.ctx.ops[op_key];
            for &input in &op.inputs {
                if value_owners
                    .get(&input)
                    .is_some_and(|owner| *owner != function_id)
                {
                    self.errors.push(VerifyError::InvalidOperation(format!(
                        "operation {:?} uses value {:?} from a different function",
                        op_key, input
                    )));
                }
            }
        }
    }

    /// Checks that every op's inputs are defined before that op runs, within
    /// its own block's program order (block args count as defined from the
    /// start). `verify_ssa` only checks that a used value is defined
    /// *somewhere* in the whole context, with no ordering — accepting a
    /// value consumed by an op that appears before the op that defines it.
    ///
    /// Only values this same block itself defines (its own args, or results
    /// of its own ops) are checked for ordering here: a value owned by a
    /// different block is not checked for dominance here. Function scope is
    /// checked separately; complete cross-block dominance remains unsupported.
    fn verify_dominance(&mut self) {
        use std::collections::HashMap;

        let mut owner_block: HashMap<ValueKey, BlockKey> = HashMap::new();
        for (block_key, block) in &self.ctx.blocks {
            for &arg in &block.args {
                owner_block.insert(arg, block_key);
            }
            for &op_key in &block.ops {
                if let Some(op) = self.ctx.ops.get(op_key) {
                    for &result in &op.results {
                        owner_block.insert(result, block_key);
                    }
                }
            }
        }

        for (block_key, block) in &self.ctx.blocks {
            let mut visible: HashSet<ValueKey> = block.args.iter().copied().collect();
            for &op_key in &block.ops {
                let Some(op) = self.ctx.ops.get(op_key) else {
                    continue;
                };
                for &input in &op.inputs {
                    if owner_block.get(&input) == Some(&block_key) && !visible.contains(&input) {
                        self.errors
                            .push(VerifyError::DominanceViolation(input, block_key));
                    }
                    if let Some(&owner) = owner_block.get(&input) {
                        if owner != block_key && !self.lexically_dominates(owner, input, block_key)
                        {
                            self.errors
                                .push(VerifyError::DominanceViolation(input, block_key));
                        }
                    }
                }
                for &result in &op.results {
                    visible.insert(result);
                }
            }
        }
    }

    fn verify_well_formedness(&mut self) {
        // Index membership once: scanning a block for every operation makes
        // verification quadratic on large, single-block model graphs.
        let membership: HashSet<_> = self
            .ctx
            .blocks
            .iter()
            .flat_map(|(block, data)| data.ops.iter().copied().map(move |op| (block, op)))
            .collect();
        // Verify all operation inputs reference valid values
        for (op_key, op) in &self.ctx.ops {
            for &input in &op.inputs {
                if !self.ctx.values.contains_key(input) {
                    self.errors.push(VerifyError::DanglingReference(format!(
                        "Operation {:?} references non-existent value {:?}",
                        op_key, input
                    )));
                }
            }
            for (index, &result) in op.results.iter().enumerate() {
                if !self.ctx.values.contains_key(result) {
                    self.errors.push(VerifyError::DanglingReference(format!(
                        "Operation {:?} references non-existent result {:?}",
                        op_key, result
                    )));
                } else if !matches!(self.ctx.values[result].def,
                    crate::values::DefSite::OpResult { op, result_index }
                    if op == op_key && result_index as usize == index)
                {
                    self.errors.push(VerifyError::DanglingReference(format!(
                        "result {result:?} does not point back to operation {op_key:?}"
                    )));
                }
            }
            if let Some(parent) = op.parent_block {
                if !membership.contains(&(parent, op_key)) {
                    self.errors.push(VerifyError::OrphanedOperation(op_key));
                }
            }
            for &region in &op.regions {
                if !self.ctx.regions.contains_key(region) {
                    self.errors.push(VerifyError::DanglingReference(format!(
                        "Operation {:?} references non-existent region {:?}",
                        op_key, region
                    )));
                }
            }
        }

        // Verify blocks reference valid operations
        for (block_key, block) in &self.ctx.blocks {
            let mut attached = HashSet::new();
            for &op in &block.ops {
                if !attached.insert(op) {
                    self.errors.push(VerifyError::InvalidOperation(format!(
                        "operation {op:?} is listed twice in block {block_key:?}"
                    )));
                }
            }
            for (index, &arg) in block.args.iter().enumerate() {
                if !self.ctx.values.get(arg).is_some_and(|value| {
                    matches!(value.def,
                    crate::values::DefSite::BlockArg { block, arg_index }
                    if block == block_key && arg_index as usize == index)
                }) {
                    self.errors.push(VerifyError::DanglingReference(format!(
                        "invalid argument {arg:?} in block {block_key:?}"
                    )));
                }
            }
            for &op in &block.ops {
                if !self.ctx.ops.contains_key(op) {
                    self.errors.push(VerifyError::DanglingReference(format!(
                        "Block {:?} references non-existent operation {:?}",
                        block_key, op
                    )));
                } else if self.ctx.ops[op].parent_block != Some(block_key) {
                    self.errors.push(VerifyError::OrphanedOperation(op));
                }
            }
        }

        // Verify regions reference valid blocks
        for (region_key, region) in &self.ctx.regions {
            for &block in &region.blocks {
                if !self.ctx.blocks.contains_key(block) {
                    self.errors.push(VerifyError::DanglingReference(format!(
                        "Region {:?} references non-existent block {:?}",
                        region_key, block
                    )));
                }
            }
        }
    }

    fn lexically_dominates(&self, owner: BlockKey, value: ValueKey, mut block: BlockKey) -> bool {
        let mut visited = HashSet::new();
        while visited.insert(block) {
            let Some(container) = self
                .ctx
                .blocks
                .get(block)
                .and_then(|b| b.parent_region)
                .and_then(|r| self.ctx.regions.get(r))
                .and_then(|r| r.parent_op)
            else {
                return false;
            };
            let Some(parent) = self.ctx.ops.get(container).and_then(|op| op.parent_block) else {
                return false;
            };
            if parent == owner {
                let ops = &self.ctx.blocks[owner].ops;
                let Some(value) = self.ctx.values.get(value) else {
                    return false;
                };
                return match value.def {
                    crate::values::DefSite::BlockArg { .. } => true,
                    crate::values::DefSite::OpResult { op, .. } => {
                        match (
                            ops.iter().position(|k| *k == op),
                            ops.iter().position(|k| *k == container),
                        ) {
                            (Some(a), Some(b)) => a < b,
                            _ => false,
                        }
                    }
                };
            }
            block = parent;
        }
        false
    }

    /// Check return operands against the enclosing function's declared results.
    fn verify_function_returns(&mut self) {
        for module in &self.ctx.modules {
            for function in &module.functions {
                let Some(region) = function.body.and_then(|key| self.ctx.regions.get(key)) else {
                    if !function.is_declaration {
                        self.errors.push(VerifyError::InvalidOperation(
                            "function definition has no valid body".into(),
                        ));
                    }
                    continue;
                };
                let Some(entry) = region
                    .blocks
                    .first()
                    .and_then(|key| self.ctx.blocks.get(*key))
                else {
                    self.errors.push(VerifyError::InvalidOperation(
                        "function body has no entry block".into(),
                    ));
                    continue;
                };
                if entry.args.len() != function.params.len()
                    || entry
                        .args
                        .iter()
                        .zip(&function.params)
                        .any(|(arg, ty)| self.ctx.value_type(*arg) != Some(*ty))
                {
                    self.errors.push(VerifyError::InvalidOperation(
                        "function entry arguments do not match its signature".into(),
                    ));
                }
                for block in region
                    .blocks
                    .iter()
                    .filter_map(|key| self.ctx.blocks.get(*key))
                {
                    let is_terminator =
                        |name: &str| matches!(name, "core.return" | "core.br" | "core.cond_br");
                    if !block
                        .ops
                        .last()
                        .and_then(|key| self.ctx.ops.get(*key))
                        .is_some_and(|op| is_terminator(self.ctx.strings.resolve(op.name)))
                    {
                        self.errors.push(VerifyError::InvalidOperation(
                            "function block has no terminator".into(),
                        ));
                    }
                    for (index, &op_key) in block.ops.iter().enumerate() {
                        let Some(op) = self.ctx.ops.get(op_key) else {
                            continue;
                        };
                        if is_terminator(self.ctx.strings.resolve(op.name))
                            && index + 1 != block.ops.len()
                        {
                            self.errors.push(VerifyError::InvalidOperation(
                                "operation follows a terminator".into(),
                            ));
                        }
                        if self.ctx.strings.resolve(op.name) != "core.return" {
                            continue;
                        }
                        if op.inputs.len() != function.returns.len() {
                            self.errors.push(VerifyError::InvalidOperation(format!(
                                "return in function {} has {} operands, expected {}",
                                self.ctx.strings.resolve(function.name),
                                op.inputs.len(),
                                function.returns.len()
                            )));
                        }
                        for (&value, &expected) in op.inputs.iter().zip(&function.returns) {
                            if let Some(actual) = self.ctx.values.get(value).map(|v| v.ty) {
                                if actual != expected {
                                    self.errors.push(VerifyError::TypeMismatch {
                                        op: op_key,
                                        expected: format!("{:?}", self.ctx.resolve_type(expected)),
                                        actual: format!("{:?}", self.ctx.resolve_type(actual)),
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn verify_linearity(&mut self) {
        let mut consumed: HashSet<ValueKey> = HashSet::new();
        let mut all_qubits: HashSet<ValueKey> = HashSet::new();

        // Identify all qubit values
        for (val_key, val) in &self.ctx.values {
            if self.ctx.is_qubit_type(val.ty) {
                all_qubits.insert(val_key);
            }
        }

        // Check each operation's inputs for qubit consumption
        for (_op_key, op) in &self.ctx.ops {
            let op_name = self.ctx.strings.resolve(op.name);

            for &input in &op.inputs {
                if let Some(val) = self.ctx.values.get(input) {
                    if self.ctx.is_qubit_type(val.ty) && !consumed.insert(input) {
                        self.errors.push(VerifyError::LinearityViolation(input));
                    }
                }
            }

            // quantum.measure and quantum.reset consume the qubit
            // All gate operations produce new qubit values (SSA)
            if op_name == "quantum.measure" {
                // Qubit is consumed, classical bit produced — no new qubit
            }
        }

        self.consumed_qubits = consumed;
        for value in all_qubits {
            let owner = match self.ctx.values[value].def {
                crate::values::DefSite::BlockArg { block, .. } => Some(block),
                crate::values::DefSite::OpResult { op, .. } => {
                    self.ctx.ops.get(op).and_then(|op| op.parent_block)
                }
            };
            if owner
                .and_then(|b| self.ctx.blocks.get(b))
                .is_some_and(|b| b.parent_region.is_some())
                && !self.consumed_qubits.contains(&value)
            {
                self.errors.push(VerifyError::QubitLeaked(value));
            }
        }
    }

    pub fn errors(&self) -> &[VerifyError] {
        &self.errors
    }
}

pub fn verify(ctx: &Context) -> Result<(), Vec<VerifyError>> {
    let mut verifier = Verifier::new(ctx);
    verifier.verify_all()
}

/// Verifies a context including dialect-level semantic checks.
pub fn verify_with_dialects(
    ctx: &Context,
    registry: &DialectRegistry,
) -> Result<(), Vec<VerifyError>> {
    let mut verifier = Verifier::new(ctx);
    verifier.verify_all_with_dialects(registry)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty_context_verifies() {
        let ctx = Context::new();
        assert!(verify(&ctx).is_ok());
    }

    #[test]
    fn test_simple_ssa_valid() {
        let mut ctx = Context::new();
        let f32_ty = ctx.make_float_type(32);

        let block = ctx.create_block();
        let arg = ctx.create_block_arg(block, f32_ty);

        let (op, _results) = ctx.create_op(
            "tensor.relu",
            "tensor",
            vec![arg],
            vec![f32_ty],
            crate::attributes::Attributes::new(),
            crate::location::Location::unknown(),
        );
        ctx.add_op_to_block(block, op);

        assert!(verify(&ctx).is_ok());
    }

    /// Regression test: an op consuming a value produced by a *later* op in
    /// the same block (use-before-def / a textbook dominance violation) used
    /// to verify successfully — `verify_ssa` only checked that the value
    /// existed somewhere in the context, never that it was defined before
    /// its use.
    #[test]
    fn test_use_before_def_is_a_dominance_violation() {
        let mut ctx = Context::new();
        let f32_ty = ctx.make_float_type(32);
        let block = ctx.create_block();
        let arg = ctx.create_block_arg(block, f32_ty);

        // Create the op that DEFINES `later_result` first (in slotmap/build
        // order), but only add it to the block AFTER the op that uses it —
        // so in block.ops program order, the use comes before the def.
        let (producer, producer_results) = ctx.create_op(
            "tensor.relu",
            "tensor",
            vec![arg],
            vec![f32_ty],
            crate::attributes::Attributes::new(),
            crate::location::Location::unknown(),
        );
        let (consumer, _) = ctx.create_op(
            "tensor.relu",
            "tensor",
            vec![producer_results[0]],
            vec![f32_ty],
            crate::attributes::Attributes::new(),
            crate::location::Location::unknown(),
        );

        // Program order: consumer, then producer — consumer's input is not
        // yet defined at that point in the block.
        ctx.add_op_to_block(block, consumer);
        ctx.add_op_to_block(block, producer);

        let result = verify(&ctx);
        assert!(result.is_err(), "use-before-def must fail verification");
        let errors = result.unwrap_err();
        assert!(
            errors
                .iter()
                .any(|e| matches!(e, VerifyError::DominanceViolation(_, _))),
            "{:?}",
            errors
        );
    }

    #[test]
    fn test_qubit_linearity_violation() {
        let mut ctx = Context::new();
        let qubit_ty = ctx.make_qubit_type();

        let block = ctx.create_block();
        let q0 = ctx.create_block_arg(block, qubit_ty);

        // First use of q0 — ok
        let (op1, _) = ctx.create_op(
            "quantum.x",
            "quantum",
            vec![q0],
            vec![qubit_ty],
            crate::attributes::Attributes::new(),
            crate::location::Location::unknown(),
        );
        ctx.add_op_to_block(block, op1);

        // Second use of q0 — linearity violation!
        let (op2, _) = ctx.create_op(
            "quantum.h",
            "quantum",
            vec![q0],
            vec![qubit_ty],
            crate::attributes::Attributes::new(),
            crate::location::Location::unknown(),
        );
        ctx.add_op_to_block(block, op2);

        let result = verify(&ctx);
        assert!(result.is_err());
        let errors = result.unwrap_err();
        assert!(errors
            .iter()
            .any(|e| matches!(e, VerifyError::LinearityViolation(_))));
    }

    #[test]
    fn test_semantic_verification_detects_wrong_input_count() {
        use crate::dialect::Dialect;

        #[derive(Debug)]
        struct FakeTensorDialect;
        impl Dialect for FakeTensorDialect {
            fn name(&self) -> &str {
                "tensor"
            }
            fn verify_op(
                &self,
                op_name: &str,
                num_inputs: usize,
                _num_results: usize,
            ) -> Result<(), String> {
                if op_name == "tensor.matmul" && num_inputs != 2 {
                    return Err(format!("matmul expects 2 inputs, got {}", num_inputs));
                }
                Ok(())
            }
        }

        let mut registry = DialectRegistry::new();
        registry.register(Box::new(FakeTensorDialect));

        let mut ctx = Context::new();
        let f32_ty = ctx.make_float_type(32);
        let block = ctx.create_block();
        let a = ctx.create_block_arg(block, f32_ty);
        let b = ctx.create_block_arg(block, f32_ty);
        let c = ctx.create_block_arg(block, f32_ty);

        // matmul with 3 inputs -> should fail semantic check
        let (op, _) = ctx.create_op(
            "tensor.matmul",
            "tensor",
            vec![a, b, c],
            vec![f32_ty],
            crate::attributes::Attributes::new(),
            crate::location::Location::unknown(),
        );
        ctx.add_op_to_block(block, op);

        let result = verify_with_dialects(&ctx, &registry);
        assert!(result.is_err());
        let errors = result.unwrap_err();
        assert!(errors
            .iter()
            .any(|e| matches!(e, VerifyError::SemanticError { .. })));
    }
}
