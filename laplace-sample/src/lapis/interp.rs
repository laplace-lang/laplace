//! Tree-walking interpreter for checked kernels (Phase 2.3).
//!
//! Values are [`Value`]s (nalgebra vectors and matrices). Scopes, outermost
//! first: tuning values (read-only), state variables (kept across
//! iterations), then the locals of the block being run. Built-ins come from
//! the [`Registry`] (which are terminal) and [`Natives`] (what the others
//! do). Runtime errors point at the expression that failed.
//!
//! Arithmetic is written to match the Rust kernels operation for operation
//! (Phase 2.5 equivalence): vector arithmetic is elementwise in index order,
//! scalar-vector arithmetic applies the scalar to each element, and `x ^ 2`
//! with a literal integer 2 is `x * x` (other exponents use `powf`).

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use nalgebra::{DMatrix, DVector};

use super::ast::*;
use super::builtins::{Kind, Registry};
use super::check::{AdaptKind, Checked};
use super::natives::{Ctx, Native, Natives};
use super::types::{ArrayLen, Size, Ty, Value};
use super::LapError;

/// How a step ended (the terminal statement and its arguments).
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    /// `propose(q_new, log_correction)`
    Propose {
        q_new: DVector<f64>,
        log_correction: f64,
    },
    /// `move(q_new)`
    Move { q_new: DVector<f64> },
}

enum Flow {
    Normal,
    Return(Value),
    End(Outcome),
    /// `break;`, travelling out to the innermost loop, which consumes it.
    Break,
    /// `continue;`, likewise.
    Continue,
}

/// The names one block declares. A scope holds a handful, so a scan beats
/// hashing. Names and tuning values are borrowed for as long as the step
/// runs: a dense metric is never copied to be read.
#[derive(Default)]
pub(crate) struct Scope<'k>(Vec<(&'k str, Cow<'k, Value>)>);

impl<'k> Scope<'k> {
    fn new() -> Self {
        Self::default()
    }

    fn get(&self, name: &str) -> Option<&Value> {
        self.0.iter().find(|(n, _)| *n == name).map(|(_, v)| &**v)
    }

    fn get_mut(&mut self, name: &str) -> Option<&mut Value> {
        self.0
            .iter_mut()
            .find(|(n, _)| *n == name)
            .map(|(_, v)| v.to_mut())
    }

    fn insert(&mut self, name: &'k str, value: Value) {
        match self.get_mut(name) {
            Some(slot) => *slot = value,
            None => self.0.push((name, Cow::Owned(value))),
        }
    }

    fn take(&mut self, name: &str) -> Option<Value> {
        let at = self.0.iter().position(|(n, _)| *n == name)?;
        Some(self.0.swap_remove(at).1.into_owned())
    }
}

/// The innermost variable called `name`.
fn find<'s>(scopes: &'s [Scope<'_>], name: &str) -> Option<&'s Value> {
    scopes.iter().rev().find_map(|s| s.get(name))
}

/// A number written out or held by a variable, read where it is: most
/// operands and nearly every index.
fn plain_number(e: &Expr, scopes: &[Scope<'_>]) -> Option<Value> {
    match &e.kind {
        ExprKind::Int(i) => Some(Value::Int(*i)),
        ExprKind::Real(x) => Some(Value::Real(*x)),
        ExprKind::Var(name) => match find(scopes, name)? {
            Value::Int(i) => Some(Value::Int(*i)),
            Value::Real(x) => Some(Value::Real(*x)),
            _ => None,
        },
        _ => None,
    }
}

thread_local! {
    /// How much of this thread's stack nested user-function calls may take,
    /// in bytes: by default half of what a Rust thread has. Running out ends
    /// the whole process, not just the chain. Counting calls instead would
    /// not do: how much one takes depends on its body and on the build.
    static CALL_STACK: std::cell::Cell<usize> = const { std::cell::Cell::new(1 << 20) };
}

/// Let nested user-function calls take `bytes` of this thread's stack.
pub(crate) fn allow_call_stack(bytes: usize) {
    CALL_STACK.set(bytes);
}

pub struct Interp {
    pub checked: Arc<Checked>,
    reg: Registry,
    natives: Natives,
    /// Function name -> index in `checked.kernel.functions`.
    funs: HashMap<String, usize>,
    /// `stat()` values reported by the step running now (E3).
    stats: std::cell::RefCell<Vec<(String, f64)>>,
    /// How deep in user-function calls the interpreter is: a function sees
    /// only its parameters, so only at depth 0 is `scopes[1]` the state.
    fn_depth: std::cell::Cell<usize>,
    /// Where on the stack the outermost user-function call started.
    stack_base: std::cell::Cell<usize>,
    /// The file of each user function being run, innermost last: `Some`
    /// for a shared function from another file (A5).
    fn_files: std::cell::RefCell<Vec<Option<String>>>,
    /// JAX step 4's conformance harness: when `Some`, every value a random
    /// built-in (`*_rng`) returns, in call order (see
    /// [`Interp::record_draws`]).
    draws: std::cell::RefCell<Option<Vec<Value>>>,
}

impl Interp {
    pub fn new(checked: Arc<Checked>) -> Self {
        let funs = checked
            .kernel
            .functions
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i))
            .collect();
        Self {
            checked,
            reg: Registry::standard(),
            natives: Natives::standard(),
            funs,
            stats: Default::default(),
            fn_depth: Default::default(),
            stack_base: Default::default(),
            fn_files: Default::default(),
            draws: Default::default(),
        }
    }

    /// Start (`true`, an empty tape) or stop recording what the random
    /// built-ins return. The JAX backend's conformance test replays a
    /// step's tape in the compiled step: the documented draw order makes
    /// the two sequences the same, call for call.
    pub fn record_draws(&self, on: bool) {
        *self.draws.borrow_mut() = on.then(Vec::new);
    }

    /// Add a value to the tape, if recording (the step's accept uniform).
    pub fn record(&self, v: Value) {
        if let Some(t) = self.draws.borrow_mut().as_mut() {
            t.push(v);
        }
    }

    /// The tape so far, emptied (recording goes on).
    pub fn take_draws(&self) -> Vec<Value> {
        self.draws
            .borrow_mut()
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    fn err(&self, span: Span, msg: impl Into<String>) -> LapError {
        // Inside a package-level shared function (A5), spans are in its file.
        match self.fn_files.borrow().last() {
            Some(Some(f)) => LapError::new(f, span, msg),
            _ => LapError::new(&self.checked.file, span, msg),
        }
    }

    /// Tuning defaults, in declaration order: initializers evaluated with no
    /// chain (the checker allows only chain-free expressions there); an
    /// `@adapt(metric)` value without one is all ones (the identity for a
    /// dense one).
    pub fn tuning_defaults(&self, dim: usize) -> Result<Vec<Value>, LapError> {
        let mut ctx = Ctx {
            dim,
            state: None,
            ev: None,
            rng: None,
            metric: None,
            phase: Default::default(),
            population: None,
        };
        let mut scopes: Vec<Scope> = vec![Scope::new()];
        let mut out = vec![];
        for (d, info) in self.checked.kernel.tuning.iter().zip(&self.checked.tuning) {
            let v = match &d.init {
                Some(e) => {
                    let v = self.eval(e, &mut scopes, &mut ctx)?;
                    self.conform(&d.ty, v, &mut scopes, &mut ctx, d.span, &d.name)?
                }
                None if info.adapt == Some(AdaptKind::Metric) => {
                    if self.checked.metric_dense {
                        Value::Matrix(nalgebra::DMatrix::identity(dim, dim))
                    } else {
                        Value::Vector(DVector::from_element(dim, 1.0))
                    }
                }
                None => {
                    return Err(
                        self.err(d.span, format!("tuning value `{}` has no default", d.name))
                    )
                }
            };
            scopes[0].insert(&d.name, v.clone());
            out.push(v);
        }
        Ok(out)
    }

    /// Check a tuning value against its declared type and bounds (for
    /// `--set` and for adaptation).
    pub fn check_tuning(&self, index: usize, v: &Value, dim: usize) -> Result<Value, String> {
        let d = &self.checked.kernel.tuning[index];
        let mut ctx = Ctx {
            dim,
            state: None,
            ev: None,
            rng: None,
            metric: None,
            phase: Default::default(),
            population: None,
        };
        let mut scopes = vec![Scope::new()];
        let v = self
            .conform(&d.ty, v.clone(), &mut scopes, &mut ctx, d.span, &d.name)
            .map_err(|e| e.message)?;
        self.check_bounds(&d.bounds, &v, &mut scopes, &mut ctx, &d.name)
            .map_err(|e| e.message)?;
        Ok(v)
    }

    /// The tuning values (borrowed) and an empty scope for the state.
    fn base_scopes<'k>(&'k self, tuning: &'k [Value]) -> Vec<Scope<'k>> {
        let declared = &self.checked.kernel.tuning;
        let tuning = declared
            .iter()
            .zip(tuning)
            .map(|(d, v)| (d.name.as_str(), Cow::Borrowed(v)))
            .collect();
        vec![Scope(tuning), Scope::new()]
    }

    /// Initial state variables (their initializers, then `init { }`).
    /// Uninitialised state variables start at zero (NaN for reals, as in
    /// Stan, would make an `init`-less kernel fail on first use).
    pub fn init_state(
        &self,
        ctx: &mut Ctx<'_, '_>,
        tuning: &[Value],
    ) -> Result<Vec<Value>, LapError> {
        let k = &self.checked.kernel;
        let mut scopes = self.base_scopes(tuning);
        for d in &k.state {
            let v = match &d.init {
                Some(e) => {
                    let v = self.eval(e, &mut scopes, ctx)?;
                    self.conform(&d.ty, v, &mut scopes, ctx, d.span, &d.name)?
                }
                None => self.zero(&d.ty, &mut scopes, ctx, d.span)?,
            };
            scopes[1].insert(&d.name, v);
        }
        if let Some(b) = &k.init {
            match self.block(b, &mut scopes, ctx)? {
                Flow::Normal => {}
                _ => unreachable!("checked: no return/terminal in init"),
            }
        }
        Ok(k.state
            .iter()
            .map(|d| scopes[1].take(&d.name).expect("declared above"))
            .collect())
    }

    /// Run `step { }` once. State variables are updated in place.
    pub fn step(
        &self,
        ctx: &mut Ctx<'_, '_>,
        tuning: &[Value],
        state: &mut [Value],
    ) -> Result<Outcome, LapError> {
        let k = &self.checked.kernel;
        let step = k.step.as_ref().expect("checked: has step");
        // The state moves into the step's scope and back, never copied: a
        // growable archive (E4) can be large.
        let mut scopes = self.base_scopes(tuning);
        for (d, slot) in k.state.iter().zip(state.iter_mut()) {
            scopes[1].insert(&d.name, std::mem::replace(slot, Value::Void));
        }
        self.stats.borrow_mut().clear();
        let flow = self.block(step, &mut scopes, ctx);
        for (d, slot) in k.state.iter().zip(state.iter_mut()) {
            if let Some(v) = scopes[1].take(&d.name) {
                *slot = v;
            }
        }
        match flow? {
            Flow::End(o) => Ok(o),
            _ => Err(self.err(step.span, "step finished without propose() or move()")),
        }
    }

    /// The `stat()` values the last [`Interp::step`] reported.
    pub fn take_stats(&self) -> Vec<(String, f64)> {
        std::mem::take(&mut *self.stats.borrow_mut())
    }

    // ---- statements ------------------------------------------------------------

    fn block<'k>(
        &self,
        b: &'k Block,
        scopes: &mut Vec<Scope<'k>>,
        ctx: &mut Ctx<'_, '_>,
    ) -> Result<Flow, LapError> {
        scopes.push(Scope::new());
        let mut out = Flow::Normal;
        for s in &b.stmts {
            match self.stmt(s, scopes, ctx) {
                Ok(Flow::Normal) => {}
                Ok(f) => {
                    out = f;
                    break;
                }
                Err(e) => {
                    scopes.pop();
                    return Err(e);
                }
            }
        }
        scopes.pop();
        Ok(out)
    }

    fn scoped<'k>(
        &self,
        s: &'k Stmt,
        scopes: &mut Vec<Scope<'k>>,
        ctx: &mut Ctx<'_, '_>,
    ) -> Result<Flow, LapError> {
        scopes.push(Scope::new());
        let r = self.stmt(s, scopes, ctx);
        scopes.pop();
        r
    }

    fn stmt<'k>(
        &self,
        s: &'k Stmt,
        scopes: &mut Vec<Scope<'k>>,
        ctx: &mut Ctx<'_, '_>,
    ) -> Result<Flow, LapError> {
        match s {
            Stmt::Decl(d) => {
                let v = match &d.init {
                    Some(e) => {
                        let v = self.eval(e, scopes, ctx)?;
                        self.conform(&d.ty, v, scopes, ctx, e.span, &d.name)?
                    }
                    None => self.zero(&d.ty, scopes, ctx, d.span)?,
                };
                if d.init.is_some() {
                    self.check_bounds(&d.bounds, &v, scopes, ctx, &d.name)?;
                }
                scopes.last_mut().unwrap().insert(&d.name, v);
                Ok(Flow::Normal)
            }
            Stmt::Block(b) => self.block(b, scopes, ctx),
            Stmt::Expr(e) => {
                if let ExprKind::Call { name, args, .. } = &e.kind {
                    if name == "append" {
                        // Checked: append(variable, value of its element type).
                        let ExprKind::Var(a) = &args[0].kind else {
                            return Err(self.err(e.span, "append(): needs an array variable"));
                        };
                        let x = self.eval(&args[1], scopes, ctx)?;
                        self.warmup_guard(a, scopes, ctx, e.span)?;
                        let slot = scopes
                            .iter_mut()
                            .rev()
                            .find_map(|s| s.get_mut(a))
                            .ok_or_else(|| self.err(e.span, format!("unknown variable `{a}`")))?;
                        let Value::Array {
                            elem,
                            items,
                            capacity,
                        } = slot
                        else {
                            return Err(self.err(e.span, format!("`{a}` is not an array")));
                        };
                        if !elem.accepts(&x.ty()) {
                            return Err(self.err(
                                args[1].span,
                                format!("append(): `{a}` holds {elem}, this is a {}", x.ty()),
                            ));
                        }
                        if let Some(c) = capacity.map(ArrayLen::max) {
                            if items.len() >= c {
                                return Err(self.err(
                                    e.span,
                                    format!(
                                        "append(): `{a}` is full: kernel `{}` declared it to hold \
                                         at most {c} elements. help: raise the capacity in its \
                                         declaration (`array[<= N] ...`), or with --set if it \
                                         names a tuning value",
                                        self.checked.kernel.name
                                    ),
                                ));
                            }
                        }
                        let x = self.fit(elem, x, a, args[1].span)?;
                        items.push(x);
                        return Ok(Flow::Normal);
                    }
                    if name == "print" {
                        // Rough edge 56: a debugging line on stderr.
                        let mut line = String::new();
                        for a in args {
                            match &a.kind {
                                ExprKind::Str(s) => line.push_str(s),
                                _ => line.push_str(&show_value(&self.eval(a, scopes, ctx)?)),
                            }
                        }
                        eprintln!("{line}");
                        return Ok(Flow::Normal);
                    }
                    if name == "stat" {
                        // Checked: stat("literal name", real).
                        let ExprKind::Str(stat) = &args[0].kind else {
                            return Err(self.err(e.span, "stat(): the name must be a string"));
                        };
                        let v = self.real(&args[1], scopes, ctx)?;
                        let mut stats = self.stats.borrow_mut();
                        match stats.iter_mut().find(|(n, _)| n == stat) {
                            Some(slot) => slot.1 = v,
                            None => stats.push((stat.clone(), v)),
                        }
                        return Ok(Flow::Normal);
                    }
                    if let Some(entry) = self.reg.get(name) {
                        if matches!(entry.kind, Kind::Function { terminal: true, .. }) {
                            let vals = self.args(args, scopes, ctx)?;
                            return Ok(Flow::End(self.terminal(name, vals, e.span, ctx.dim)?));
                        }
                    }
                }
                self.eval(e, scopes, ctx)?;
                Ok(Flow::Normal)
            }
            Stmt::Assign {
                target, op, value, ..
            } => {
                let v = self.eval(value, scopes, ctx)?;
                let v = match op {
                    AssignOp::Set => v,
                    _ => {
                        let cur = self.lookup(&target.name, scopes, ctx, target.span)?;
                        let cur = if let Some(slice) = &target.slice {
                            let idx = self.slice_indices(slice, scopes, ctx)?;
                            self.slice(&cur, &idx, target.span)?
                        } else if target.index.is_empty() {
                            cur
                        } else {
                            let idx = self.indices(&target.index, scopes, ctx)?;
                            self.index(&cur, &idx, target.span)?
                        };
                        let bop = match op {
                            AssignOp::Add => BinOp::Add,
                            AssignOp::Sub => BinOp::Sub,
                            AssignOp::Mul => BinOp::Mul,
                            _ => BinOp::Div,
                        };
                        self.binop(bop, cur, v, value.span)?
                    }
                };
                self.assign(target, v, scopes, ctx)?;
                Ok(Flow::Normal)
            }
            Stmt::Destructure { targets, value, .. } => {
                let Value::Tuple(vals) = self.eval(value, scopes, ctx)? else {
                    return Err(self.err(value.span, "destructuring needs a tuple"));
                };
                if vals.len() != targets.len() {
                    return Err(self.err(value.span, "tuple size does not match"));
                }
                for (t, v) in targets.iter().zip(vals) {
                    match t {
                        DestructTarget::Declare(ty, name, sp) => {
                            let v = self.conform(ty, v, scopes, ctx, *sp, name)?;
                            scopes.last_mut().unwrap().insert(name, v);
                        }
                        DestructTarget::Existing(name, sp) => {
                            let lv = LValue::plain(name.clone(), *sp);
                            self.assign(&lv, v, scopes, ctx)?;
                        }
                    }
                }
                Ok(Flow::Normal)
            }
            Stmt::If {
                cond, then, els, ..
            } => {
                if self.truthy(cond, scopes, ctx)? {
                    self.scoped(then, scopes, ctx)
                } else if let Some(e) = els {
                    self.scoped(e, scopes, ctx)
                } else {
                    Ok(Flow::Normal)
                }
            }
            Stmt::For {
                var, lo, hi, body, ..
            } => {
                let lo = self.int(lo, scopes, ctx)?;
                let hi = self.int(hi, scopes, ctx)?;
                for i in lo..=hi {
                    scopes.push(Scope(vec![(var, Cow::Owned(Value::Int(i)))]));
                    let f = self.stmt(body, scopes, ctx);
                    scopes.pop();
                    match f? {
                        Flow::Normal | Flow::Continue => {}
                        Flow::Break => break,
                        other => return Ok(other),
                    }
                }
                Ok(Flow::Normal)
            }
            Stmt::While { cond, body, .. } => {
                while self.truthy(cond, scopes, ctx)? {
                    match self.scoped(body, scopes, ctx)? {
                        Flow::Normal | Flow::Continue => {}
                        Flow::Break => break,
                        other => return Ok(other),
                    }
                }
                Ok(Flow::Normal)
            }
            // The checker allows these only inside a loop, which consumes them.
            Stmt::Break(_) => Ok(Flow::Break),
            Stmt::Continue(_) => Ok(Flow::Continue),
            Stmt::Return(e, _) => Ok(Flow::Return(match e {
                Some(e) => self.eval(e, scopes, ctx)?,
                None => Value::Void,
            })),
        }
    }

    fn terminal(
        &self,
        name: &str,
        vals: Vec<Value>,
        span: Span,
        dim: usize,
    ) -> Result<Outcome, LapError> {
        let q_new = match vals.first() {
            Some(Value::Vector(v)) if v.len() == dim => v.clone(),
            Some(Value::Vector(v)) => {
                return Err(self.err(
                    span,
                    format!(
                        "{name}(): q_new has {} elements, the block has {dim}",
                        v.len()
                    ),
                ))
            }
            _ => return Err(self.err(span, format!("{name}(): q_new must be a vector"))),
        };
        Ok(match name {
            "propose" => Outcome::Propose {
                q_new,
                log_correction: vals[1]
                    .as_real()
                    .ok_or_else(|| self.err(span, "propose(): log_correction must be a number"))?,
            },
            _ => Outcome::Move { q_new },
        })
    }

    fn assign(
        &self,
        lv: &LValue,
        v: Value,
        scopes: &mut Vec<Scope<'_>>,
        ctx: &mut Ctx<'_, '_>,
    ) -> Result<(), LapError> {
        if let Some(slice) = &lv.slice {
            let idx = self.slice_indices(slice, scopes, ctx)?;
            self.warmup_guard(&lv.name, scopes, ctx, lv.span)?;
            let slot = scopes
                .iter_mut()
                .rev()
                .find_map(|s| s.get_mut(&lv.name))
                .ok_or_else(|| self.err(lv.span, format!("unknown variable `{}`", lv.name)))?;
            return self.set_slice(slot, &idx, v, &lv.name, lv.span);
        }
        let idx = if lv.index.is_empty() {
            vec![]
        } else {
            self.indices(&lv.index, scopes, ctx)?
        };
        self.warmup_guard(&lv.name, scopes, ctx, lv.span)?;
        let slot = scopes
            .iter_mut()
            .rev()
            .find_map(|s| s.get_mut(&lv.name))
            .ok_or_else(|| self.err(lv.span, format!("unknown variable `{}`", lv.name)))?;
        // E4: a[i] = x replaces an element, a[i, ...] = x indexes into it.
        let (slot, idx) = self.array_slot(slot, &idx, lv.span)?;
        if idx.is_empty() {
            // A whole array: every element must fit the declared element
            // type, which the variable keeps.
            if let Value::Array { elem, capacity, .. } = &*slot {
                let Value::Array { items, .. } = v else {
                    return Err(self.err(lv.span, format!("`{}` is an array", lv.name)));
                };
                if let Some(x) = items.iter().find(|x| !elem.accepts(&x.ty())) {
                    return Err(self.err(
                        lv.span,
                        format!("`{}` holds {elem}, the value has a {}", lv.name, x.ty()),
                    ));
                }
                // The variable keeps its own capacity, whatever the value's.
                let ty = Ty::Array(Box::new(elem.clone()), *capacity);
                *slot = self.fit(
                    &ty,
                    Value::Array {
                        elem: elem.clone(),
                        items,
                        capacity: None,
                    },
                    &lv.name,
                    lv.span,
                )?;
                return Ok(());
            }
            let same_shape = match (&*slot, &v) {
                (Value::Vector(a), Value::Vector(b)) => a.len() == b.len(),
                (Value::Matrix(a), Value::Matrix(b)) => a.shape() == b.shape(),
                _ => true,
            };
            if !same_shape {
                return Err(self.err(lv.span, format!("size mismatch assigning to `{}`", lv.name)));
            }
            *slot = match (&*slot, v) {
                (Value::Real(_), Value::Int(i)) => Value::Real(i as f64),
                (_, v) => v,
            };
            return Ok(());
        }
        let x = v
            .as_real()
            .ok_or_else(|| self.err(lv.span, "an indexed element must be assigned a number"))?;
        match (slot, idx) {
            (Value::Vector(vec), [i]) => {
                let i = self.pos(*i, vec.len(), lv.span)?;
                vec[i] = x;
            }
            (Value::Matrix(m), [i, j]) => {
                let (r, c) = (
                    self.pos(*i, m.nrows(), lv.span)?,
                    self.pos(*j, m.ncols(), lv.span)?,
                );
                m[(r, c)] = x;
            }
            _ => return Err(self.err(lv.span, "bad index")),
        }
        Ok(())
    }

    /// E4: a write to a `@warmup` state field after warmup is an error
    /// naming the kernel, the field and the iteration. Only the step's own
    /// scopes can hold the state (a function sees just its parameters, and
    /// `init { }` runs before warmup), so a local of the same name in an
    /// inner scope shadows it and is fine to write.
    fn warmup_guard(
        &self,
        name: &str,
        scopes: &[Scope<'_>],
        ctx: &Ctx<'_, '_>,
        span: Span,
    ) -> Result<(), LapError> {
        if ctx.phase.is_warmup
            || self.fn_depth.get() > 0
            || !self.checked.warmup_fields.iter().any(|f| f == name)
        {
            return Ok(());
        }
        let holder = scopes.iter().rposition(|s| s.get(name).is_some());
        if holder == Some(1) && scopes.len() >= 2 {
            return Err(self.err(
                span,
                format!(
                    "kernel `{}`: `{name}` is a @warmup field, written at iteration {} after \
                     warmup ended. A @warmup field is frozen once warmup ends, so the draws come \
                     from one fixed kernel; guard the write with `if (is_warmup)`",
                    self.checked.kernel.name, ctx.phase.iteration
                ),
            ));
        }
        Ok(())
    }

    /// Walks `idx` into nested arrays: the element slot the remaining
    /// (vector or matrix) indices apply to.
    fn array_slot<'v, 'i>(
        &self,
        slot: &'v mut Value,
        idx: &'i [i64],
        span: Span,
    ) -> Result<(&'v mut Value, &'i [i64]), LapError> {
        match (slot, idx) {
            (Value::Array { items, .. }, [i, rest @ ..]) => {
                let p = self.pos(*i, items.len(), span)?;
                self.array_slot(&mut items[p], rest, span)
            }
            (slot, idx) => Ok((slot, idx)),
        }
    }

    /// A declared type with its sizes evaluated: an array's element type,
    /// kept so an empty array still knows what it holds.
    fn runtime_ty(
        &self,
        t: &TypeExpr,
        scopes: &mut Vec<Scope<'_>>,
        ctx: &mut Ctx<'_, '_>,
    ) -> Result<Ty, LapError> {
        Ok(match t {
            TypeExpr::Void => Ty::Void,
            TypeExpr::Int => Ty::Int,
            TypeExpr::Real => Ty::Real,
            TypeExpr::Vector(Some(n)) => Ty::Vector(Size::Known(self.size_of(n, scopes, ctx)?)),
            TypeExpr::Vector(None) => Ty::Vector(Size::Unknown),
            TypeExpr::Matrix(Some((r, c))) => Ty::Matrix(
                Size::Known(self.size_of(r, scopes, ctx)?),
                Size::Known(self.size_of(c, scopes, ctx)?),
            ),
            TypeExpr::Matrix(None) => Ty::Matrix(Size::Unknown, Size::Unknown),
            TypeExpr::Tuple(ts) => Ty::Tuple(
                ts.iter()
                    .map(|t| self.runtime_ty(t, scopes, ctx))
                    .collect::<Result<_, _>>()?,
            ),
            TypeExpr::Array(t, size) => Ty::Array(
                Box::new(self.runtime_ty(t, scopes, ctx)?),
                match size {
                    Some(c) => {
                        let what = if c.fixed { "length" } else { "capacity" };
                        let n = self.capacity_of(&c.expr, what, scopes, ctx)?;
                        Some(if c.fixed {
                            ArrayLen::Exactly(n)
                        } else {
                            ArrayLen::AtMost(n)
                        })
                    }
                    None => None,
                },
            ),
        })
    }

    // ---- values ------------------------------------------------------------------

    /// `array[<= N] T` (JAX step 0) or `array[N] T` (S8, `what` is
    /// "length"): `N`, evaluated when the array is declared. The checker
    /// has already refused a constant below 1.
    fn capacity_of(
        &self,
        e: &Expr,
        what: &str,
        scopes: &mut Vec<Scope<'_>>,
        ctx: &mut Ctx<'_, '_>,
    ) -> Result<usize, LapError> {
        let n = self.int(e, scopes, ctx)?;
        match usize::try_from(n) {
            Ok(n) if n >= 1 => Ok(n),
            _ => Err(self.err(
                e.span,
                format!("{what} {n}: an array's {what} must be at least 1"),
            )),
        }
    }

    /// A value stored where `ty` is declared, after the type check: `int`
    /// promotes to `real`, and an array takes `ty`'s capacity, at every
    /// nesting level, refusing one with more elements than that.
    fn fit(&self, ty: &Ty, v: Value, name: &str, span: Span) -> Result<Value, LapError> {
        match (ty, v) {
            (Ty::Real, Value::Int(i)) => Ok(Value::Real(i as f64)),
            (Ty::Array(elem, capacity), Value::Array { items, .. }) => {
                if let Some(ArrayLen::Exactly(n)) = *capacity {
                    if items.len() != n {
                        return Err(self.err(
                            span,
                            format!(
                                "`{name}` is declared `array[{n}]` and holds exactly {n} \
                                 elements; the value has {}. help: declare it `array[<= N]` \
                                 if its length changes",
                                items.len()
                            ),
                        ));
                    }
                }
                if let Some(ArrayLen::AtMost(c)) = *capacity {
                    if items.len() > c {
                        return Err(self.err(
                            span,
                            format!(
                                "`{name}` holds at most {c} elements (a capacity kernel `{}` \
                                 declared), the value has {}. help: raise the capacity in its \
                                 declaration (`array[<= N] ...`), or with --set if it names a \
                                 tuning value",
                                self.checked.kernel.name,
                                items.len()
                            ),
                        ));
                    }
                }
                let items = items
                    .into_iter()
                    .map(|x| self.fit(elem, x, name, span))
                    .collect::<Result<_, _>>()?;
                Ok(Value::Array {
                    elem: (**elem).clone(),
                    items,
                    capacity: *capacity,
                })
            }
            (Ty::Tuple(ts), Value::Tuple(vs)) => Ok(Value::Tuple(
                ts.iter()
                    .zip(vs)
                    .map(|(t, x)| self.fit(t, x, name, span))
                    .collect::<Result<_, _>>()?,
            )),
            (_, v) => Ok(v),
        }
    }

    fn size_of(
        &self,
        e: &Expr,
        scopes: &mut Vec<Scope<'_>>,
        ctx: &mut Ctx<'_, '_>,
    ) -> Result<usize, LapError> {
        let n = self.int(e, scopes, ctx)?;
        usize::try_from(n).map_err(|_| self.err(e.span, format!("size {n} is negative")))
    }

    /// Promote and size-check a value for a declared type.
    fn conform(
        &self,
        ty: &TypeExpr,
        v: Value,
        scopes: &mut Vec<Scope<'_>>,
        ctx: &mut Ctx<'_, '_>,
        span: Span,
        name: &str,
    ) -> Result<Value, LapError> {
        match (ty, v) {
            (TypeExpr::Real, Value::Int(i)) => Ok(Value::Real(i as f64)),
            (TypeExpr::Vector(Some(n)), Value::Vector(x)) => {
                let n = self.size_of(n, scopes, ctx)?;
                if x.len() != n {
                    return Err(self.err(
                        span,
                        format!(
                            "`{name}` is a vector[{n}] but the value has {} elements",
                            x.len()
                        ),
                    ));
                }
                Ok(Value::Vector(x))
            }
            (TypeExpr::Matrix(Some((r, c))), Value::Matrix(m)) => {
                let (r, c) = (self.size_of(r, scopes, ctx)?, self.size_of(c, scopes, ctx)?);
                if m.shape() != (r, c) {
                    return Err(self.err(
                        span,
                        format!(
                            "`{name}` is a matrix[{r}, {c}] but the value is {:?}",
                            m.shape()
                        ),
                    ));
                }
                Ok(Value::Matrix(m))
            }
            (TypeExpr::Array(..), Value::Array { items, .. }) => {
                let declared = self.runtime_ty(ty, scopes, ctx)?;
                let Ty::Array(elem, _) = &declared else {
                    unreachable!()
                };
                if let Some(x) = items.iter().find(|x| !elem.accepts(&x.ty())) {
                    return Err(self.err(
                        span,
                        format!("`{name}` holds {elem}, the value has a {}", x.ty()),
                    ));
                }
                let elem = (**elem).clone();
                self.fit(
                    &declared,
                    Value::Array {
                        elem,
                        items,
                        capacity: None,
                    },
                    name,
                    span,
                )
            }
            (TypeExpr::Tuple(ts), Value::Tuple(vs)) => Ok(Value::Tuple(
                ts.iter()
                    .zip(vs)
                    .map(|(t, v)| self.conform(t, v, scopes, ctx, span, name))
                    .collect::<Result<_, _>>()?,
            )),
            (_, v) => Ok(v),
        }
    }

    fn zero(
        &self,
        ty: &TypeExpr,
        scopes: &mut Vec<Scope<'_>>,
        ctx: &mut Ctx<'_, '_>,
        span: Span,
    ) -> Result<Value, LapError> {
        Ok(match ty {
            TypeExpr::Int => Value::Int(0),
            TypeExpr::Real => Value::Real(0.0),
            TypeExpr::Vector(Some(n)) => {
                Value::Vector(DVector::zeros(self.size_of(n, scopes, ctx)?))
            }
            TypeExpr::Matrix(Some((r, c))) => {
                let (r, c) = (self.size_of(r, scopes, ctx)?, self.size_of(c, scopes, ctx)?);
                Value::Matrix(DMatrix::zeros(r, c))
            }
            TypeExpr::Tuple(ts) => Value::Tuple(
                ts.iter()
                    .map(|t| self.zero(t, scopes, ctx, span))
                    .collect::<Result<_, _>>()?,
            ),
            TypeExpr::Array(inner, _) => {
                let Ty::Array(elem, capacity) = self.runtime_ty(ty, scopes, ctx)? else {
                    unreachable!()
                };
                // S8: `array[N]` starts with N elements, each as a
                // declaration without a value would start.
                let items = match capacity {
                    Some(ArrayLen::Exactly(n)) => {
                        let z = self.zero(inner, scopes, ctx, span)?;
                        vec![z; n]
                    }
                    _ => vec![],
                };
                Value::Array {
                    elem: *elem,
                    items,
                    capacity,
                }
            }
            _ => return Err(self.err(span, "cannot create a value of this type")),
        })
    }

    fn check_bounds(
        &self,
        b: &Bounds,
        v: &Value,
        scopes: &mut Vec<Scope<'_>>,
        ctx: &mut Ctx<'_, '_>,
        name: &str,
    ) -> Result<(), LapError> {
        let elems: Vec<f64> = match v {
            Value::Int(i) => vec![*i as f64],
            Value::Real(x) => vec![*x],
            Value::Vector(x) => x.iter().copied().collect(),
            Value::Matrix(m) => m.iter().copied().collect(),
            _ => return Ok(()),
        };
        if let Some(lo) = &b.lower {
            let lo_v = self.real(lo, scopes, ctx)?;
            if let Some(x) = elems.iter().find(|x| x.is_nan() || **x < lo_v) {
                return Err(self.err(lo.span, format!("`{name}` must be >= {lo_v}, got {x}")));
            }
        }
        if let Some(hi) = &b.upper {
            let hi_v = self.real(hi, scopes, ctx)?;
            if let Some(x) = elems.iter().find(|x| x.is_nan() || **x > hi_v) {
                return Err(self.err(hi.span, format!("`{name}` must be <= {hi_v}, got {x}")));
            }
        }
        Ok(())
    }

    fn lookup(
        &self,
        name: &str,
        scopes: &[Scope<'_>],
        ctx: &mut Ctx<'_, '_>,
        span: Span,
    ) -> Result<Value, LapError> {
        if let Some(v) = find(scopes, name) {
            return Ok(v.clone());
        }
        match self.natives.get(name) {
            Some(Native::Value(get)) => {
                get(ctx).map_err(|m| self.err(span, format!("`{name}`: {m}")))
            }
            _ if laplace_sampler_syntax::lapis::builtins::POPULATION_CONTEXT.contains(&name) => {
                match ctx.population.and_then(|p| p.value(name)) {
                    Some(v) => Ok(v),
                    None => Err(self.err(
                        span,
                        format!(
                            "`{name}`: this kernel `uses population` and runs only in a \
                             population (a .lapsampler with `population {{ size = N; }}`)"
                        ),
                    )),
                }
            }
            _ => Err(self.err(span, format!("unknown name `{name}`"))),
        }
    }

    fn truthy(
        &self,
        e: &Expr,
        scopes: &mut Vec<Scope<'_>>,
        ctx: &mut Ctx<'_, '_>,
    ) -> Result<bool, LapError> {
        Ok(self.real(e, scopes, ctx)? != 0.0)
    }

    fn real(
        &self,
        e: &Expr,
        scopes: &mut Vec<Scope<'_>>,
        ctx: &mut Ctx<'_, '_>,
    ) -> Result<f64, LapError> {
        if let Some(x) = plain_number(e, scopes).and_then(|v| v.as_real()) {
            return Ok(x);
        }
        let v = self.eval(e, scopes, ctx)?;
        v.as_real()
            .ok_or_else(|| self.err(e.span, format!("expected a number, got {}", v.type_name())))
    }

    fn int(
        &self,
        e: &Expr,
        scopes: &mut Vec<Scope<'_>>,
        ctx: &mut Ctx<'_, '_>,
    ) -> Result<i64, LapError> {
        if let Some(x) = plain_number(e, scopes).and_then(|v| v.as_int()) {
            return Ok(x);
        }
        let v = self.eval(e, scopes, ctx)?;
        v.as_int()
            .ok_or_else(|| self.err(e.span, format!("expected an int, got {}", v.type_name())))
    }

    fn indices(
        &self,
        idx: &[Expr],
        scopes: &mut Vec<Scope<'_>>,
        ctx: &mut Ctx<'_, '_>,
    ) -> Result<Vec<i64>, LapError> {
        idx.iter().map(|e| self.int(e, scopes, ctx)).collect()
    }

    /// 1-based index -> 0-based position, bounds-checked.
    fn pos(&self, i: i64, len: usize, span: Span) -> Result<usize, LapError> {
        if i >= 1 && (i as usize) <= len {
            Ok(i as usize - 1)
        } else {
            Err(self.err(span, format!("index {i} out of range 1..{len}")))
        }
    }

    /// `v[idx]` with an `array[] int idx` (Stan's multiple indexing, a
    /// read; the checker allows it only on a vector): the elements at
    /// those positions, as a vector. `None` when this is not that case,
    /// without evaluating anything: the index is an array only when it is
    /// typed as one, so a variable or call of array type is looked up.
    fn multi_index(
        &self,
        b: &Expr,
        idx: &[Expr],
        base: Option<&Value>,
        scopes: &mut Vec<Scope<'_>>,
        ctx: &mut Ctx<'_, '_>,
        span: Span,
    ) -> Result<Option<Value>, LapError> {
        let [i] = idx else { return Ok(None) };
        // Only a variable can hold an array of indices here: a call
        // returning one is not a case laplace has (and would be evaluated
        // twice otherwise).
        let ExprKind::Var(name) = &i.kind else {
            return Ok(None);
        };
        let is_array = find(scopes, name).is_some_and(|v| matches!(v, Value::Array { .. }));
        if !is_array {
            return Ok(None);
        }
        let iv = self.eval(i, scopes, ctx)?;
        let owned;
        let base = match base {
            Some(v) => v,
            None => {
                owned = self.eval(b, scopes, ctx)?;
                &owned
            }
        };
        let (Value::Vector(v), Value::Array { items, .. }) = (base, &iv) else {
            return Err(self.err(span, "v[idx] with an array of indices needs a vector"));
        };
        let mut out = Vec::with_capacity(items.len());
        for it in items {
            let k = it
                .as_int()
                .ok_or_else(|| self.err(i.span, "an index must be an int"))?;
            out.push(v[self.pos(k, v.len(), span)?]);
        }
        Ok(Some(Value::Vector(nalgebra::DVector::from_vec(out))))
    }

    fn index(&self, base: &Value, idx: &[i64], span: Span) -> Result<Value, LapError> {
        match (base, idx) {
            (Value::Array { items, .. }, [i, rest @ ..]) => {
                let x = &items[self.pos(*i, items.len(), span)?];
                if rest.is_empty() {
                    Ok(x.clone())
                } else {
                    self.index(x, rest, span)
                }
            }
            (Value::Vector(v), [i]) => Ok(Value::Real(v[self.pos(*i, v.len(), span)?])),
            (Value::Matrix(m), [i, j]) => Ok(Value::Real(
                m[(
                    self.pos(*i, m.nrows(), span)?,
                    self.pos(*j, m.ncols(), span)?,
                )],
            )),
            _ => Err(self.err(span, "bad index")),
        }
    }

    /// S7: the positions of a slice, evaluated (an open end stays open).
    fn slice_indices(
        &self,
        idx: &[Idx],
        scopes: &mut Vec<Scope<'_>>,
        ctx: &mut Ctx<'_, '_>,
    ) -> Result<Vec<RtIdx>, LapError> {
        idx.iter()
            .map(|i| {
                Ok(match i {
                    Idx::At(e) => RtIdx::At(self.int(e, scopes, ctx)?),
                    Idx::Range(lo, hi) => RtIdx::Range(
                        match lo {
                            Some(e) => self.int(e, scopes, ctx)?,
                            None => 1,
                        },
                        match hi {
                            Some(e) => Some(self.int(e, scopes, ctx)?),
                            None => None,
                        },
                    ),
                })
            })
            .collect()
    }

    /// A range over `len` elements as (0-based start, count): inclusive and
    /// 1-based; `hi < lo` is empty anywhere, as in Stan.
    fn range(
        &self,
        lo: i64,
        hi: Option<i64>,
        len: usize,
        span: Span,
    ) -> Result<(usize, usize), LapError> {
        let hi = hi.unwrap_or(len as i64);
        if hi < lo {
            return Ok((0, 0));
        }
        if lo < 1 || hi > len as i64 {
            return Err(self.err(span, format!("slice {lo}:{hi} out of range 1..{len}")));
        }
        Ok((lo as usize - 1, (hi - lo + 1) as usize))
    }

    /// S7: `base[...]` with a range.
    fn slice(&self, base: &Value, idx: &[RtIdx], span: Span) -> Result<Value, LapError> {
        match (base, idx) {
            (Value::Array { items, .. }, [RtIdx::At(i), rest @ ..]) => {
                let x = &items[self.pos(*i, items.len(), span)?];
                self.slice(x, rest, span)
            }
            (Value::Array { elem, items, .. }, [RtIdx::Range(lo, hi)]) => {
                let (s, n) = self.range(*lo, *hi, items.len(), span)?;
                Ok(Value::Array {
                    elem: elem.clone(),
                    items: items[s..s + n].to_vec(),
                    capacity: None,
                })
            }
            (Value::Vector(v), [RtIdx::Range(lo, hi)]) => {
                let (s, n) = self.range(*lo, *hi, v.len(), span)?;
                Ok(Value::Vector(v.rows(s, n).into_owned()))
            }
            (Value::Matrix(m), [RtIdx::Range(lo, hi)]) => {
                let (s, n) = self.range(*lo, *hi, m.nrows(), span)?;
                Ok(Value::Matrix(m.rows(s, n).into_owned()))
            }
            (Value::Matrix(m), [RtIdx::Range(lo, hi), RtIdx::At(j)]) => {
                let (s, n) = self.range(*lo, *hi, m.nrows(), span)?;
                let j = self.pos(*j, m.ncols(), span)?;
                Ok(Value::Vector(m.view((s, j), (n, 1)).column(0).into_owned()))
            }
            (Value::Matrix(m), [RtIdx::Range(lo, hi), RtIdx::Range(lo2, hi2)]) => {
                let (s, n) = self.range(*lo, *hi, m.nrows(), span)?;
                let (s2, n2) = self.range(*lo2, *hi2, m.ncols(), span)?;
                Ok(Value::Matrix(m.view((s, s2), (n, n2)).into_owned()))
            }
            _ => Err(self.err(span, "bad slice")),
        }
    }

    /// S7: `slot[...] = v` with a range: the value has the slice's shape.
    fn set_slice(
        &self,
        slot: &mut Value,
        idx: &[RtIdx],
        v: Value,
        name: &str,
        span: Span,
    ) -> Result<(), LapError> {
        let mismatch = |want: String, got: String| {
            self.err(
                span,
                format!(
                    "size mismatch assigning to a slice of `{name}`: it is {want}, the value {got}"
                ),
            )
        };
        match (slot, idx) {
            (Value::Array { items, .. }, [RtIdx::At(i), rest @ ..]) => {
                let p = self.pos(*i, items.len(), span)?;
                self.set_slice(&mut items[p], rest, v, name, span)
            }
            (Value::Array { elem, items, .. }, [RtIdx::Range(lo, hi)]) => {
                let (s, n) = self.range(*lo, *hi, items.len(), span)?;
                let Value::Array { items: new, .. } = v else {
                    return Err(self.err(span, format!("a slice of `{name}` is an array")));
                };
                if new.len() != n {
                    return Err(mismatch(
                        format!("{n} elements"),
                        format!("has {}", new.len()),
                    ));
                }
                if let Some(x) = new.iter().find(|x| !elem.accepts(&x.ty())) {
                    return Err(self.err(
                        span,
                        format!("`{name}` holds {elem}, the value has a {}", x.ty()),
                    ));
                }
                let elem = elem.clone();
                for (k, x) in new.into_iter().enumerate() {
                    items[s + k] = self.fit(&elem, x, name, span)?;
                }
                Ok(())
            }
            (Value::Vector(vec), [RtIdx::Range(lo, hi)]) => {
                let (s, n) = self.range(*lo, *hi, vec.len(), span)?;
                let Value::Vector(x) = v else {
                    return Err(mismatch(
                        format!("a vector[{n}]"),
                        format!("is a {}", v.type_name()),
                    ));
                };
                if x.len() != n {
                    return Err(mismatch(
                        format!("a vector[{n}]"),
                        format!("has {}", x.len()),
                    ));
                }
                vec.rows_mut(s, n).copy_from(&x);
                Ok(())
            }
            (Value::Matrix(m), [RtIdx::Range(lo, hi)]) => {
                let (s, n) = self.range(*lo, *hi, m.nrows(), span)?;
                let c = m.ncols();
                match v {
                    Value::Matrix(x) if x.shape() == (n, c) => {
                        m.rows_mut(s, n).copy_from(&x);
                        Ok(())
                    }
                    v => Err(mismatch(
                        format!("a matrix[{n}, {c}]"),
                        format!("is {}", show_shape(&v)),
                    )),
                }
            }
            (Value::Matrix(m), [RtIdx::Range(lo, hi), RtIdx::At(j)]) => {
                let (s, n) = self.range(*lo, *hi, m.nrows(), span)?;
                let j = self.pos(*j, m.ncols(), span)?;
                match v {
                    Value::Vector(x) if x.len() == n => {
                        m.view_mut((s, j), (n, 1)).column_mut(0).copy_from(&x);
                        Ok(())
                    }
                    v => Err(mismatch(
                        format!("a vector[{n}]"),
                        format!("is {}", show_shape(&v)),
                    )),
                }
            }
            (Value::Matrix(m), [RtIdx::Range(lo, hi), RtIdx::Range(lo2, hi2)]) => {
                let (s, n) = self.range(*lo, *hi, m.nrows(), span)?;
                let (s2, n2) = self.range(*lo2, *hi2, m.ncols(), span)?;
                match v {
                    Value::Matrix(x) if x.shape() == (n, n2) => {
                        m.view_mut((s, s2), (n, n2)).copy_from(&x);
                        Ok(())
                    }
                    v => Err(mismatch(
                        format!("a matrix[{n}, {n2}]"),
                        format!("is {}", show_shape(&v)),
                    )),
                }
            }
            _ => Err(self.err(span, "bad slice")),
        }
    }

    fn args(
        &self,
        args: &[Expr],
        scopes: &mut Vec<Scope<'_>>,
        ctx: &mut Ctx<'_, '_>,
    ) -> Result<Vec<Value>, LapError> {
        args.iter().map(|a| self.eval(a, scopes, ctx)).collect()
    }

    pub(crate) fn eval(
        &self,
        e: &Expr,
        scopes: &mut Vec<Scope<'_>>,
        ctx: &mut Ctx<'_, '_>,
    ) -> Result<Value, LapError> {
        match &e.kind {
            ExprKind::Int(i) => Ok(Value::Int(*i)),
            ExprKind::Real(x) => Ok(Value::Real(*x)),
            ExprKind::Str(_) => Err(self.err(
                e.span,
                "a string is only a statistic's name in stat(\"name\", v)",
            )),
            ExprKind::Var(name) => self.lookup(name, scopes, ctx, e.span),
            ExprKind::Tuple(es) => Ok(Value::Tuple(self.args(es, scopes, ctx)?)),
            ExprKind::TupleIndex(b, n) => match self.eval(b, scopes, ctx)? {
                Value::Tuple(mut vs) if *n >= 1 && *n <= vs.len() => Ok(vs.swap_remove(n - 1)),
                _ => Err(self.err(e.span, format!(".{n} is out of range"))),
            },
            ExprKind::Index(b, idx) => {
                // A variable is indexed where it is, not copied first.
                if let ExprKind::Var(n) = &b.kind {
                    if let Some(found) = self.multi_index(b, idx, None, scopes, ctx, e.span)? {
                        return Ok(found);
                    }
                    let idx = self.indices(idx, scopes, ctx)?;
                    if let Some(v) = find(scopes, n) {
                        return self.index(v, &idx, e.span);
                    }
                    // C3: `others[i, j]`, `shared_archive[...]` in place.
                    if let Some(v) = ctx.population.and_then(|p| p.get(n)) {
                        return self.index(v, &idx, e.span);
                    }
                    if let ("metric", Some(m)) = (n.as_str(), ctx.metric) {
                        return self.index(m, &idx, e.span);
                    }
                    if let (Some(xs), [i]) = (ctx.context_vector(n), &idx[..]) {
                        return Ok(Value::Real(xs[self.pos(*i, xs.len(), e.span)?]));
                    }
                    let base = self.eval(b, scopes, ctx)?;
                    return self.index(&base, &idx, e.span);
                }
                // The base first, then the indices: the documented draw order.
                let base = self.eval(b, scopes, ctx)?;
                if let Some(found) = self.multi_index(b, idx, Some(&base), scopes, ctx, e.span)? {
                    return Ok(found);
                }
                let idx = self.indices(idx, scopes, ctx)?;
                self.index(&base, &idx, e.span)
            }
            ExprKind::Slice(b, idx) => {
                let base = self.eval(b, scopes, ctx)?;
                let idx = self.slice_indices(idx, scopes, ctx)?;
                self.slice(&base, &idx, e.span)
            }
            ExprKind::Cond(c, a, b) => {
                // Only the branch taken is evaluated, as in Stan.
                let v = if self.truthy(c, scopes, ctx)? {
                    self.eval(a, scopes, ctx)?
                } else {
                    self.eval(b, scopes, ctx)?
                };
                match v {
                    Value::Int(i) => {
                        let file = match self.fn_files.borrow().last() {
                            Some(Some(f)) => f.clone(),
                            _ => self.checked.file.clone(),
                        };
                        let at = (file, e.span.line, e.span.col);
                        Ok(if self.checked.real_conds.contains(&at) {
                            Value::Real(i as f64)
                        } else {
                            v
                        })
                    }
                    v => Ok(v),
                }
            }
            ExprKind::Unary(UnOp::Transpose, x) => match self.eval(x, scopes, ctx)? {
                Value::Matrix(m) => Ok(Value::Matrix(m.transpose())),
                v => Err(self.err(e.span, format!("cannot transpose a {}", v.type_name()))),
            },
            ExprKind::Unary(op, x) => {
                let v = self.eval(x, scopes, ctx)?;
                match (op, v) {
                    (UnOp::Neg, Value::Int(i)) => Ok(Value::Int(-i)),
                    (UnOp::Neg, Value::Real(x)) => Ok(Value::Real(-x)),
                    (UnOp::Neg, Value::Vector(v)) => Ok(Value::Vector(-v)),
                    (UnOp::Neg, Value::Matrix(m)) => Ok(Value::Matrix(-m)),
                    (UnOp::Not, v) => {
                        let x = v
                            .as_real()
                            .ok_or_else(|| self.err(e.span, "`!` needs a number"))?;
                        Ok(Value::Int((x == 0.0) as i64))
                    }
                    (_, v) => Err(self.err(e.span, format!("cannot negate a {}", v.type_name()))),
                }
            }
            ExprKind::Binary(BinOp::And, a, b) => Ok(Value::Int(
                (self.truthy(a, scopes, ctx)? && self.truthy(b, scopes, ctx)?) as i64,
            )),
            ExprKind::Binary(BinOp::Or, a, b) => Ok(Value::Int(
                (self.truthy(a, scopes, ctx)? || self.truthy(b, scopes, ctx)?) as i64,
            )),
            ExprKind::Binary(BinOp::Pow, a, b) if b.kind == ExprKind::Int(2) => {
                // x ^ 2 is x * x, exactly as the Rust kernels write it.
                let x = self.real(a, scopes, ctx)?;
                Ok(Value::Real(x * x))
            }
            ExprKind::Binary(op, a, b) => {
                let va = self.eval(a, scopes, ctx)?;
                let vb = self.eval(b, scopes, ctx)?;
                // S6: `A \ b` and matrix `B / A` are these built-ins.
                let solve = match (op, &va, &vb) {
                    (BinOp::LDiv, ..) => Some("mdivide_left"),
                    (BinOp::Div, Value::Matrix(_), Value::Matrix(_)) => Some("mdivide_right"),
                    _ => None,
                };
                if let Some(name) = solve {
                    let Some(Native::Function(call)) = self.natives.get(name) else {
                        return Err(self.err(e.span, format!("`{name}` is missing")));
                    };
                    return call(ctx, &[va, vb])
                        .map_err(|m| self.err(e.span, format!("`{}` ({name}): {m}", op.symbol())));
                }
                // Operators on vectors and matrices are linear algebra.
                if matches!(va, Value::Vector(_) | Value::Matrix(_))
                    || matches!(vb, Value::Vector(_) | Value::Matrix(_))
                {
                    let (ta, tb) = (va.type_name(), vb.type_name());
                    let label = || format!("op {ta} {} {tb}", op.symbol());
                    crate::profile::time(label, move || self.binop(*op, va, vb, e.span))
                } else {
                    self.binop(*op, va, vb, e.span)
                }
            }
            ExprKind::Call { name, args, .. }
                if name == "col"
                    && args.len() == 2
                    && matches!(&args[0].kind, ExprKind::Var(n)
                        if ctx.population.is_some_and(|p| p.get(n).is_some())
                            && !scopes.iter().any(|s| s.get(n).is_some())) =>
            {
                // C3: `col(others, r)` / `col(shared_archive, r)` without
                // copying the matrix (a population name cannot be
                // redeclared, so it is never shadowed; checked anyway).
                let ExprKind::Var(n) = &args[0].kind else {
                    unreachable!()
                };
                let j = self.eval(&args[1], scopes, ctx)?;
                let m = ctx.population.and_then(|p| p.get(n)).expect("matched");
                crate::lapis::natives::col(m, &j)
                    .map_err(|msg| self.err(e.span, format!("`col`: {msg}")))
            }
            ExprKind::Call { name, args, .. } => {
                // size() of an array variable, without copying the array.
                if let (
                    "size",
                    [Expr {
                        kind: ExprKind::Var(n),
                        ..
                    }],
                ) = (name.as_str(), &args[..])
                {
                    if !self.funs.contains_key("size") {
                        if let Some(Value::Array { items, .. }) = find(scopes, n) {
                            return Ok(Value::Int(items.len() as i64));
                        }
                    }
                }
                let vals = self.args(args, scopes, ctx)?;
                if let Some(&i) = self.funs.get(name.as_str()) {
                    let f = &self.checked.kernel.functions[i];
                    return crate::profile::time(
                        || format!("fn {} (inclusive)", f.name),
                        || self.call_user(f, vals, ctx, e.span),
                    );
                }
                match self.natives.get(name) {
                    Some(Native::Function(call)) => {
                        let v =
                            crate::profile::time(|| format!("native {name}"), || call(ctx, &vals))
                                .map_err(|m| self.err(e.span, format!("{name}: {m}")))?;
                        if name.ends_with("_rng") {
                            self.record(v.clone());
                        }
                        Ok(v)
                    }
                    _ => Err(self.err(e.span, format!("`{name}` cannot be called here"))),
                }
            }
        }
    }

    fn call_user(
        &self,
        f: &FunDef,
        vals: Vec<Value>,
        ctx: &mut Ctx<'_, '_>,
        span: Span,
    ) -> Result<Value, LapError> {
        // The address of a local is how far down the stack this call is.
        let marker = 0u8;
        let here = std::ptr::from_ref(&marker).addr();
        if self.fn_depth.get() == 0 {
            self.stack_base.set(here);
        } else if self.stack_base.get().abs_diff(here) > CALL_STACK.get() {
            return Err(self.err(
                span,
                format!(
                    "function `{}` calls itself too deeply: {} calls are nested here. help: give \
                     the recursion a case that returns, or write a loop",
                    f.name,
                    self.fn_depth.get()
                ),
            ));
        }
        // A function sees its parameters, other functions and built-ins.
        let params = f
            .params
            .iter()
            .zip(vals)
            .map(|((t, n), v)| {
                let v = match (t, v) {
                    (TypeExpr::Real, Value::Int(i)) => Value::Real(i as f64),
                    (_, v) => v,
                };
                (n.as_str(), Cow::Owned(v))
            })
            .collect();
        let mut scopes = vec![Scope(params)];
        self.fn_depth.set(self.fn_depth.get() + 1);
        self.fn_files.borrow_mut().push(f.origin.clone());
        let flow = self.block(&f.body, &mut scopes, ctx);
        self.fn_files.borrow_mut().pop();
        self.fn_depth.set(self.fn_depth.get() - 1);
        match flow? {
            Flow::Return(v) => Ok(match (&f.ret, v) {
                (TypeExpr::Real, Value::Int(i)) => Value::Real(i as f64),
                (_, v) => v,
            }),
            Flow::Normal if f.ret == TypeExpr::Void => Ok(Value::Void),
            _ => Err(self.err(
                span,
                format!("function `{}` ended without returning", f.name),
            )),
        }
    }

    fn binop(&self, op: BinOp, a: Value, b: Value, span: Span) -> Result<Value, LapError> {
        use Value::*;
        let sym = op.symbol();
        let mismatch =
            |n: usize, m: usize| self.err(span, format!("size mismatch in `{sym}`: {n} and {m}"));
        let r = match (op, a, b) {
            // integers stay integers (Stan: int / int truncates)
            (BinOp::Add, Int(x), Int(y)) => Int(x.wrapping_add(y)),
            (BinOp::Sub, Int(x), Int(y)) => Int(x.wrapping_sub(y)),
            (BinOp::Mul, Int(x), Int(y)) => Int(x.wrapping_mul(y)),
            (BinOp::Div | BinOp::IntDiv | BinOp::Mod, Int(_), Int(0)) => {
                return Err(self.err(span, "integer division by zero"))
            }
            (BinOp::Div | BinOp::IntDiv, Int(x), Int(y)) => Int(x.wrapping_div(y)),
            (BinOp::Mod, Int(x), Int(y)) => Int(x % y),
            (BinOp::Pow, a, b) => Real(scalar(&a).powf(scalar(&b))),
            (BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge, a, b) => {
                let (x, y) = (scalar(&a), scalar(&b));
                Int(match op {
                    BinOp::Eq => x == y,
                    BinOp::Ne => x != y,
                    BinOp::Lt => x < y,
                    BinOp::Le => x <= y,
                    BinOp::Gt => x > y,
                    _ => x >= y,
                } as i64)
            }
            // scalar op scalar
            (op, a @ (Int(_) | Real(_)), b @ (Int(_) | Real(_))) => {
                Real(arith(op, scalar(&a), scalar(&b)))
            }
            // vector/matrix with vector/matrix, elementwise in index order
            (
                BinOp::Add | BinOp::Sub | BinOp::ElMul | BinOp::ElDiv | BinOp::ElPow,
                Vector(x),
                Vector(y),
            ) => {
                if x.len() != y.len() {
                    return Err(mismatch(x.len(), y.len()));
                }
                Vector(x.zip_map(&y, |p, q| arith(op, p, q)))
            }
            (
                BinOp::Add | BinOp::Sub | BinOp::ElMul | BinOp::ElDiv | BinOp::ElPow,
                Matrix(x),
                Matrix(y),
            ) => {
                if x.shape() != y.shape() {
                    return Err(self.err(span, format!("size mismatch in `{sym}`")));
                }
                Matrix(x.zip_map(&y, |p, q| arith(op, p, q)))
            }
            // scalar with vector/matrix: applied to each element
            (op, s @ (Int(_) | Real(_)), Vector(x)) => {
                let s = scalar(&s);
                Vector(x.map(|v| arith(op, s, v)))
            }
            (op, Vector(x), s @ (Int(_) | Real(_))) => {
                let s = scalar(&s);
                Vector(x.map(|v| arith(op, v, s)))
            }
            (op, s @ (Int(_) | Real(_)), Matrix(x)) => {
                let s = scalar(&s);
                Matrix(x.map(|v| arith(op, s, v)))
            }
            (op, Matrix(x), s @ (Int(_) | Real(_))) => {
                let s = scalar(&s);
                Matrix(x.map(|v| arith(op, v, s)))
            }
            (BinOp::Mul, Matrix(m), Vector(v)) => {
                if m.ncols() != v.len() {
                    return Err(mismatch(m.ncols(), v.len()));
                }
                Vector(m * v)
            }
            (BinOp::Mul, Matrix(a), Matrix(b)) => {
                if a.ncols() != b.nrows() {
                    return Err(mismatch(a.ncols(), b.nrows()));
                }
                Matrix(a * b)
            }
            (_, a, b) => {
                return Err(self.err(
                    span,
                    format!(
                        "`{sym}` is not defined for {} and {}",
                        a.type_name(),
                        b.type_name()
                    ),
                ))
            }
        };
        Ok(r)
    }
}

/// S7: one evaluated position of a slice.
#[derive(Clone, Copy, Debug)]
enum RtIdx {
    At(i64),
    Range(i64, Option<i64>),
}

fn show_shape(v: &Value) -> String {
    match v {
        Value::Vector(x) => format!("a vector[{}]", x.len()),
        Value::Matrix(m) => format!("a matrix[{}, {}]", m.nrows(), m.ncols()),
        v => format!("a {}", v.type_name()),
    }
}

fn scalar(v: &Value) -> f64 {
    v.as_real().unwrap_or(f64::NAN)
}

/// The scalar operation behind an arithmetic operator (`.*` is `*`).
fn arith(op: BinOp, x: f64, y: f64) -> f64 {
    match op {
        BinOp::Add => x + y,
        BinOp::Sub => x - y,
        BinOp::Mul | BinOp::ElMul => x * y,
        BinOp::Div | BinOp::ElDiv => x / y,
        BinOp::Mod => x % y,
        BinOp::Pow | BinOp::ElPow => x.powf(y),
        _ => f64::NAN,
    }
}

/// A value as `print()` writes it: Stan's style, `[1, 2]` for a vector,
/// `[[1, 2], [3, 4]]` for a matrix (by rows).
fn show_value(v: &Value) -> String {
    let list = |xs: Vec<String>| format!("[{}]", xs.join(", "));
    match v {
        Value::Void => String::new(),
        Value::Int(i) => i.to_string(),
        Value::Real(x) => x.to_string(),
        Value::Vector(v) => list(v.iter().map(|x| x.to_string()).collect()),
        Value::Matrix(m) => list(
            (0..m.nrows())
                .map(|r| list((0..m.ncols()).map(|c| m[(r, c)].to_string()).collect()))
                .collect(),
        ),
        Value::Tuple(vs) => format!(
            "({})",
            vs.iter().map(show_value).collect::<Vec<_>>().join(", ")
        ),
        Value::Array { items, .. } => list(items.iter().map(show_value).collect()),
    }
}

#[cfg(test)]
mod print_tests {
    use super::*;

    /// Rough edge 56: how print() writes values.
    #[test]
    fn print_shows_values_as_stan_does() {
        assert_eq!(show_value(&Value::Int(3)), "3");
        assert_eq!(show_value(&Value::Real(0.5)), "0.5");
        assert_eq!(
            show_value(&Value::Vector(nalgebra::DVector::from_vec(vec![1.0, 2.5]))),
            "[1, 2.5]"
        );
        assert_eq!(
            show_value(&Value::Matrix(nalgebra::DMatrix::from_row_slice(
                2,
                2,
                &[1.0, 2.0, 3.0, 4.0]
            ))),
            "[[1, 2], [3, 4]]"
        );
    }
}
