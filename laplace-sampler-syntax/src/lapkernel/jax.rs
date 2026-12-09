//! JAX step 1: what `kernel name : jax { ... }` promises, as tables and
//! syntactic walks the checker uses (`check.rs` applies the rules).
//!
//! A marked kernel, and every function it can reach, must lower to JAX
//! under `jit`: every shape fixed for the whole run, no recursion, and (for
//! now) no population. The marker only *adds* restrictions, so a marked
//! kernel is always a valid kernel for the Rust backend too
//! (`claude-instructions/laplace-jax-backend-spec.md`, section 3).
//!
//! Rules start strict on purpose: relaxing one later breaks no kernel,
//! tightening one would.

use std::collections::{BTreeMap, BTreeSet};

use super::ast::{Block, DestructTarget, Expr, ExprKind, KernelFile, Stmt};

/// The one backend word a kernel may be marked with.
pub const BACKEND: &str = "jax";

/// Built-ins whose result shape is given by some of their `int` arguments,
/// with those arguments' positions (0-based). Under `: jax` each of them
/// must be static (see [`STATIC_HELP`]). A test checks this list against
/// the registry: every built-in documented as returning `vector[n]`,
/// `matrix[r, c]` or `matrix[n, n]` from its arguments is here.
pub const SHAPE_ARGS: &[(&str, &[usize])] = &[
    ("std_normal_rng", &[0]),
    ("rep_vector", &[1]),
    ("rep_matrix", &[1, 2]),
    ("to_matrix", &[1, 2]),
    ("zeros_vector", &[0]),
    ("ones_vector", &[0]),
    ("linspaced_vector", &[0]),
    ("one_hot_vector", &[0]),
    ("head", &[1]),
    ("tail", &[1]),
    ("segment", &[2]),
    ("identity_matrix", &[0]),
];

/// The positions of `name`'s shape-giving arguments, if it has any.
pub fn shape_args(name: &str) -> &'static [usize] {
    SHAPE_ARGS
        .iter()
        .find(|(n, _)| *n == name)
        .map_or(&[], |(_, a)| a)
}

/// What a static size may be built from, for the `help:` of every
/// static-shape error.
pub const STATIC_HELP: &str = "build it from numbers, `dim`, int tuning values without \
     @adapt, rows()/cols()/size() of a vector or matrix, and int locals that are never \
     assigned after their declaration";

/// The functions `k` can reach: called from its tuning and state defaults,
/// `init` or `step`, directly or through other functions. A function
/// nothing calls is not held to the marker's rules (it may belong to
/// another, unmarked kernel of the package).
pub fn reachable(k: &KernelFile) -> BTreeSet<String> {
    let graph = call_graph(k);
    let mut roots = BTreeSet::new();
    for d in k.tuning.iter().chain(&k.state) {
        if let Some(e) = &d.init {
            calls_in_expr(e, &mut roots);
        }
        decl_sizes(&d.ty, &mut |e| calls_in_expr(e, &mut roots));
    }
    for b in k.init.iter().chain(&k.step) {
        calls_in_block(b, &mut roots);
    }
    closure(&graph, roots)
}

/// JAX step 5: the functions reachable from `entry` (a target's log
/// density), `entry` included if `k` defines it.
pub fn reachable_from(k: &KernelFile, entry: &str) -> BTreeSet<String> {
    closure(&call_graph(k), BTreeSet::from([entry.to_string()]))
}

fn closure(
    graph: &BTreeMap<String, BTreeSet<String>>,
    roots: BTreeSet<String>,
) -> BTreeSet<String> {
    let mut seen = BTreeSet::new();
    let mut todo: Vec<String> = roots
        .into_iter()
        .filter(|n| graph.contains_key(n))
        .collect();
    while let Some(f) = todo.pop() {
        if seen.insert(f.clone()) {
            todo.extend(graph[&f].iter().filter(|g| graph.contains_key(*g)).cloned());
        }
    }
    seen
}

/// Every name the kernel calls, built-ins included: in its own sections
/// and in the functions it reaches.
pub fn all_calls(k: &KernelFile, reachable: &BTreeSet<String>) -> BTreeSet<String> {
    let graph = call_graph(k);
    let mut out = BTreeSet::new();
    for d in k.tuning.iter().chain(&k.state) {
        if let Some(e) = &d.init {
            calls_in_expr(e, &mut out);
        }
        decl_sizes(&d.ty, &mut |e| calls_in_expr(e, &mut out));
    }
    for b in k.init.iter().chain(&k.step) {
        calls_in_block(b, &mut out);
    }
    for f in reachable {
        out.extend(graph[f].iter().cloned());
    }
    out
}

/// `kernel k : jax(float32)`: the kernel tolerates single precision.
pub const FLOAT32: &str = "float32";

/// Built-ins that make a kernel HMC-style: float64 only (the spec: energy
/// errors and acceptance ratios need it).
pub const FLOAT64_ONLY: &[&str] = &["leapfrog"];

/// A call cycle among the reachable functions, as the names around it
/// (`f -> g -> f`), if there is one. JAX traces a function by running it,
/// so recursion of data-dependent depth cannot be traced.
pub fn recursion(k: &KernelFile, reachable: &BTreeSet<String>) -> Option<Vec<String>> {
    let graph = call_graph(k);
    // Depth-first search, in name order so the cycle reported is stable.
    fn visit(
        f: &str,
        graph: &BTreeMap<String, BTreeSet<String>>,
        path: &mut Vec<String>,
        done: &mut BTreeSet<String>,
    ) -> Option<Vec<String>> {
        if let Some(i) = path.iter().position(|p| p == f) {
            let mut cycle = path[i..].to_vec();
            cycle.push(f.to_string());
            return Some(cycle);
        }
        if done.contains(f) {
            return None;
        }
        path.push(f.to_string());
        for g in graph.get(f).into_iter().flatten() {
            if graph.contains_key(g) {
                if let Some(c) = visit(g, graph, path, done) {
                    return Some(c);
                }
            }
        }
        path.pop();
        done.insert(f.to_string());
        None
    }
    let mut done = BTreeSet::new();
    for f in reachable {
        if let Some(c) = visit(f, &graph, &mut vec![], &mut done) {
            return Some(c);
        }
    }
    None
}

/// Every name assigned anywhere in `k` (`x = ...`, `x += ...`, `(x, y) =
/// ...`, and `for` loop variables), whatever the scope. A local with one
/// of these names is never static: a name search, deliberately coarse.
pub fn assigned_names(k: &KernelFile) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for b in k
        .init
        .iter()
        .chain(&k.step)
        .chain(k.functions.iter().map(|f| &f.body))
    {
        assigned_in_block(b, &mut out);
    }
    out
}

fn call_graph(k: &KernelFile) -> BTreeMap<String, BTreeSet<String>> {
    let mut g = BTreeMap::new();
    for f in &k.functions {
        let mut calls = BTreeSet::new();
        calls_in_block(&f.body, &mut calls);
        // A redefinition is a check error elsewhere; keep the first.
        g.entry(f.name.clone()).or_insert(calls);
    }
    g
}

fn decl_sizes(t: &super::ast::TypeExpr, f: &mut impl FnMut(&Expr)) {
    use super::ast::TypeExpr;
    match t {
        TypeExpr::Vector(Some(n)) => f(n),
        TypeExpr::Matrix(Some((r, c))) => {
            f(r);
            f(c);
        }
        TypeExpr::Tuple(ts) => ts.iter().for_each(|t| decl_sizes(t, f)),
        TypeExpr::Array(e, cap) => {
            if let Some(c) = cap {
                f(c);
            }
            decl_sizes(e, f);
        }
        _ => {}
    }
}

fn calls_in_block(b: &Block, out: &mut BTreeSet<String>) {
    for s in &b.stmts {
        calls_in_stmt(s, out);
    }
}

fn calls_in_stmt(s: &Stmt, out: &mut BTreeSet<String>) {
    let mut e = |x: &Expr| calls_in_expr(x, out);
    match s {
        Stmt::Decl(d) => {
            decl_sizes(&d.ty, &mut e);
            if let Some(i) = &d.init {
                e(i);
            }
        }
        Stmt::Assign { target, value, .. } => {
            target.index.iter().for_each(&mut e);
            e(value);
        }
        Stmt::Destructure { targets, value, .. } => {
            for t in targets {
                if let DestructTarget::Declare(ty, _, _) = t {
                    decl_sizes(ty, &mut e);
                }
            }
            e(value);
        }
        Stmt::If {
            cond, then, els, ..
        } => {
            e(cond);
            calls_in_stmt(then, out);
            if let Some(s) = els {
                calls_in_stmt(s, out);
            }
        }
        Stmt::For { lo, hi, body, .. } => {
            e(lo);
            e(hi);
            calls_in_stmt(body, out);
        }
        Stmt::While { cond, body, .. } => {
            e(cond);
            calls_in_stmt(body, out);
        }
        Stmt::Return(Some(x), _) | Stmt::Expr(x) => e(x),
        Stmt::Return(None, _) | Stmt::Break(_) | Stmt::Continue(_) => {}
        Stmt::Block(b) => calls_in_block(b, out),
    }
}

fn calls_in_expr(e: &Expr, out: &mut BTreeSet<String>) {
    match &e.kind {
        ExprKind::Call { name, args, .. } => {
            out.insert(name.clone());
            args.iter().for_each(|a| calls_in_expr(a, out));
        }
        ExprKind::Tuple(args) => args.iter().for_each(|a| calls_in_expr(a, out)),
        ExprKind::Binary(_, a, b) => {
            calls_in_expr(a, out);
            calls_in_expr(b, out);
        }
        ExprKind::Unary(_, a) | ExprKind::TupleIndex(a, _) => calls_in_expr(a, out),
        ExprKind::Index(a, idx) => {
            calls_in_expr(a, out);
            idx.iter().for_each(|i| calls_in_expr(i, out));
        }
        ExprKind::Int(_) | ExprKind::Real(_) | ExprKind::Str(_) | ExprKind::Var(_) => {}
    }
}

fn assigned_in_block(b: &Block, out: &mut BTreeSet<String>) {
    for s in &b.stmts {
        assigned_in_stmt(s, out);
    }
}

fn assigned_in_stmt(s: &Stmt, out: &mut BTreeSet<String>) {
    match s {
        Stmt::Assign { target, .. } => {
            out.insert(target.name.clone());
        }
        Stmt::Destructure { targets, .. } => {
            for t in targets {
                if let DestructTarget::Existing(n, _) = t {
                    out.insert(n.clone());
                }
            }
        }
        Stmt::If { then, els, .. } => {
            assigned_in_stmt(then, out);
            if let Some(s) = els {
                assigned_in_stmt(s, out);
            }
        }
        Stmt::For { var, body, .. } => {
            out.insert(var.clone());
            assigned_in_stmt(body, out);
        }
        Stmt::While { body, .. } => assigned_in_stmt(body, out),
        Stmt::Block(b) => assigned_in_block(b, out),
        Stmt::Decl(_) | Stmt::Return(..) | Stmt::Break(_) | Stmt::Continue(_) | Stmt::Expr(_) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::super::builtins::Registry;
    use super::super::parse::parse;
    use super::*;

    /// Every built-in whose documented return shape names one of its own
    /// `int` parameters is listed in [`SHAPE_ARGS`], at that parameter's
    /// position; and every listed one exists.
    #[test]
    fn shape_args_match_the_registry() {
        let reg = Registry::standard();
        for (name, _) in SHAPE_ARGS {
            assert!(reg.get(name).is_some(), "{name} is not a built-in");
        }
        for e in reg.entries() {
            for sig in e.signatures {
                let Some((ret, rest)) = sig.split_once(&format!(" {}(", e.name)) else {
                    continue;
                };
                let params: Vec<&str> = rest
                    .trim_end_matches(')')
                    .split([',', '|'])
                    .map(str::trim)
                    .collect();
                for (i, p) in params.iter().enumerate() {
                    let Some(n) = p.strip_prefix("int ") else {
                        continue;
                    };
                    let sized = ret.contains(&format!("[{n}]"))
                        || ret.contains(&format!("[{n},"))
                        || ret.contains(&format!(", {n}]"));
                    if sized {
                        assert!(
                            shape_args(e.name).contains(&i),
                            "{sig}: `{n}` (argument {i}) gives the result's shape; \
                             add it to SHAPE_ARGS"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn reachability_recursion_and_assignments() {
        let src = "kernel k : jax {\n  functions {\n    real a(real x) { return b(x); }\n    real b(real x) { return x; }\n    real unused(real x) { return unused(x); }\n    real loop1(real x) { return loop2(x); }\n    real loop2(real x) { return loop1(x); }\n  }\n  step {\n    int n = 3;\n    int m = 1;\n    m += 1;\n    for (i in 1:n) { }\n    (n, m) = (1, 2);\n    propose(q, a(1.0));\n  }\n}\n";
        let k = parse("k.lapkernel", src).unwrap();
        assert_eq!(k.backend.as_ref().map(|b| b.0.as_str()), Some("jax"));
        let r = reachable(&k);
        assert_eq!(r, BTreeSet::from(["a".to_string(), "b".to_string()]));
        assert_eq!(recursion(&k, &r), None);
        let all: BTreeSet<String> = k.functions.iter().map(|f| f.name.clone()).collect();
        assert_eq!(
            recursion(&k, &all),
            Some(vec!["loop1".into(), "loop2".into(), "loop1".into()])
        );
        assert_eq!(
            assigned_names(&k),
            BTreeSet::from(["i".into(), "m".into(), "n".into()])
        );
    }
}
