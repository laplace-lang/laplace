//! JAX step 5: a `.lapsampler`'s `target { }` on `--backend jax`.
//!
//! This side reads the data (`--data`: CmdStan-style JSON, or arrays) and checks it
//! against the declarations before anything is compiled: every variable
//! present, of its declared shape, within its bounds. It then works out
//! the parameters' layout on the unconstrained scale, which is Stan's (each
//! parameter in declaration order, a matrix column by column), and the
//! CSV columns (Stan's `name.i.j` names). The functions are compiled to a
//! Python module (`jax_emit::emit_target`) in the cache; `laplace_jax.target`
//! builds the log density around it: unpack, constrain, add the log
//! Jacobian, call the function. The draws come back unconstrained and are
//! constrained here, with the same transforms.
//!
//! The transforms are Stan's: `lower`: `x = a + exp(u)`; `upper`:
//! `x = b - exp(u)`; both: `x = a + (b - a) inv_logit(u)`; S13:
//! `offset`/`multiplier`: `x = m + s u`, and `simplex`, `ordered`,
//! `positive_ordered` and `cholesky_factor_corr` ([`Transform`]).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use laplace::arrays::{is_array_data, python_shape, Arrays, Values};
use serde_json::{json, Value};

use laplace_sampler_syntax::lapis::ast::{BinOp, Constraint, Expr, ExprKind, UnOp};
use laplace_sampler_syntax::lapis::builtins::Registry;
use laplace_sampler_syntax::lapis::jax_emit;
use laplace_sampler_syntax::lapsampler::target::{eval, Num, Shape, TargetSpec, TargetVar};

/// An `offset` or `multiplier`: the data is already filled in, real
/// parameters are read from the draw.
#[derive(Clone, Debug, PartialEq)]
pub enum Scalar {
    Const(f64),
    /// A real parameter declared earlier: its position among the
    /// parameters, and its CSV column.
    Param {
        index: usize,
        column: usize,
    },
    Neg(Box<Scalar>),
    Op(BinOp, Box<Scalar>, Box<Scalar>),
}

impl Scalar {
    /// `e` with the data's values `env` put in. `reals`: the real
    /// parameters before it, name -> (position, column).
    fn new(
        e: &Expr,
        env: &HashMap<String, Num>,
        reals: &HashMap<String, (usize, usize)>,
    ) -> Result<Scalar, String> {
        fn uses(e: &Expr, reals: &HashMap<String, (usize, usize)>) -> bool {
            match &e.kind {
                ExprKind::Var(n) => reals.contains_key(n),
                ExprKind::Unary(_, a) => uses(a, reals),
                ExprKind::Binary(_, a, b) => uses(a, reals) || uses(b, reals),
                _ => false,
            }
        }
        if !uses(e, reals) {
            return Ok(Scalar::Const(eval(e, env)?.as_f64()));
        }
        let sub = |e| Scalar::new(e, env, reals).map(Box::new);
        Ok(match &e.kind {
            ExprKind::Var(n) => {
                let (index, column) = reals[n];
                Scalar::Param { index, column }
            }
            ExprKind::Unary(UnOp::Neg, a) => Scalar::Neg(sub(a)?),
            ExprKind::Binary(op, a, b) => Scalar::Op(*op, sub(a)?, sub(b)?),
            _ => unreachable!("checked"),
        })
    }

    /// Its value at the constrained `columns` written so far.
    fn at(&self, columns: &[f64]) -> f64 {
        match self {
            Scalar::Const(x) => *x,
            Scalar::Param { column, .. } => columns[*column],
            Scalar::Neg(a) => -a.at(columns),
            Scalar::Op(op, a, b) => {
                let (a, b) = (a.at(columns), b.at(columns));
                match op {
                    BinOp::Add => a + b,
                    BinOp::Sub => a - b,
                    BinOp::Mul => a * b,
                    _ => a / b,
                }
            }
        }
    }

    /// For `laplace_jax.target`.
    fn json(&self) -> Value {
        match self {
            Scalar::Const(x) => json!(x),
            Scalar::Param { index, .. } => json!({ "param": index }),
            Scalar::Neg(a) => json!(["-", a.json()]),
            Scalar::Op(op, a, b) => {
                let op = match op {
                    BinOp::Add => "+",
                    BinOp::Sub => "-",
                    BinOp::Mul => "*",
                    _ => "/",
                };
                json!([op, a.json(), b.json()])
            }
        }
    }
}

/// How a parameter gets its constrained value.
#[derive(Clone, Debug, PartialEq)]
pub enum Transform {
    Bounds {
        lower: Option<f64>,
        upper: Option<f64>,
    },
    Affine {
        offset: Option<Scalar>,
        multiplier: Option<Scalar>,
    },
    Simplex,
    Ordered,
    PositiveOrdered,
    CholeskyCorr,
}

/// One parameter.
#[derive(Clone, Debug, PartialEq)]
pub struct ParamLayout {
    pub name: String,
    /// `[]` (real), `[n]` (vector), `[r, c]` (matrix).
    pub shape: Vec<usize>,
    pub transform: Transform,
}

impl ParamLayout {
    fn columns(&self) -> Vec<String> {
        let name = &self.name;
        match self.shape[..] {
            [] => vec![name.clone()],
            [n] => (1..=n).map(|i| format!("{name}.{i}")).collect(),
            [r, c] => (1..=c)
                .flat_map(|j| (1..=r).map(move |i| format!("{name}.{i}.{j}")))
                .collect(),
            _ => unreachable!("reals, vectors and matrices"),
        }
    }

    /// Its CSV columns.
    pub fn size(&self) -> usize {
        self.shape.iter().product()
    }

    /// Its elements on the unconstrained scale.
    pub fn free_size(&self) -> usize {
        match self.transform {
            Transform::Simplex => self.shape[0] - 1,
            Transform::CholeskyCorr => self.shape[0] * (self.shape[0] - 1) / 2,
            _ => self.size(),
        }
    }

    /// The constrained value of `u`, appended to `out`, which holds the
    /// parameters before it.
    fn constrain(&self, u: &[f64], out: &mut Vec<f64>) {
        match &self.transform {
            Transform::Bounds { lower, upper } => {
                out.extend(u.iter().map(|x| constrain(*x, *lower, *upper)));
            }
            Transform::Affine { offset, multiplier } => {
                let m = offset.as_ref().map_or(0.0, |e| e.at(out));
                let s = multiplier.as_ref().map_or(1.0, |e| e.at(out));
                out.extend(u.iter().map(|x| m + s * x));
            }
            Transform::Simplex => simplex(u, out),
            Transform::Ordered | Transform::PositiveOrdered => {
                let mut last = 0.0;
                for (i, &x) in u.iter().enumerate() {
                    last = if i == 0 && self.transform == Transform::Ordered {
                        x
                    } else {
                        last + x.exp()
                    };
                    out.push(last);
                }
            }
            Transform::CholeskyCorr => cholesky_corr(u, self.shape[0], out),
        }
    }
}

/// Stan's simplex (the inverse isometric log-ratio transform): `u`'s
/// K - 1 coordinates on an orthonormal basis of the sum-to-zero vectors,
/// then softmax.
fn simplex(u: &[f64], out: &mut Vec<f64>) {
    let mut z = vec![0.0; u.len() + 1];
    let mut sum = 0.0;
    for i in (1..=u.len()).rev() {
        let n = i as f64;
        let w = u[i - 1] / (n * (n + 1.0)).sqrt();
        sum += w;
        z[i - 1] += sum;
        z[i] -= w * n;
    }
    let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = z.iter().map(|x| (x - max).exp()).sum();
    out.extend(z.iter().map(|x| (x - max).exp() / total));
}

/// Stan's Cholesky factor of a k x k correlation matrix: `tanh(u)` are the
/// canonical partial correlations, row by row. Written column by column.
fn cholesky_corr(u: &[f64], k: usize, out: &mut Vec<f64>) {
    let start = out.len();
    out.resize(start + k * k, 0.0);
    let mut u = u.iter();
    for i in 0..k {
        // 1 - the squares so far in the row, as a product: never negative.
        let mut left = 1.0f64;
        for j in 0..i {
            let z = u.next().expect("k (k - 1) / 2").tanh();
            out[start + j * k + i] = z * left.sqrt();
            left *= 1.0 - z * z;
        }
        out[start + i * k + i] = left.sqrt();
    }
}

/// The parameters, in order.
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub params: Vec<ParamLayout>,
}

impl Layout {
    pub fn dim(&self) -> usize {
        self.params.iter().map(|p| p.free_size()).sum()
    }

    /// Stan's names for the unconstrained elements: as [`Layout::columns`],
    /// but `s.1` ... `s.K-1` for a simplex, and one index for a Cholesky
    /// factor.
    pub fn free_names(&self) -> Vec<String> {
        let mut out = vec![];
        for p in &self.params {
            match p.transform {
                Transform::Simplex | Transform::CholeskyCorr => {
                    out.extend((1..=p.free_size()).map(|i| format!("{}.{i}", p.name)))
                }
                _ => out.extend(p.columns()),
            }
        }
        out
    }

    /// Stan's column names: `mu`, `beta.1`, `m.1.1`, `m.2.1`, ... (a
    /// matrix column by column, as Stan writes it and as the unconstrained
    /// vector holds it).
    pub fn columns(&self) -> Vec<String> {
        self.params.iter().flat_map(ParamLayout::columns).collect()
    }

    /// The constrained values of an unconstrained point, into `out`.
    pub fn constrain(&self, u: &[f64], out: &mut Vec<f64>) {
        out.clear();
        let mut i = 0;
        for p in &self.params {
            let n = p.free_size();
            p.constrain(&u[i..i + n], out);
            i += n;
        }
    }
}

/// Stan's transform of one unconstrained value.
pub fn constrain(u: f64, lower: Option<f64>, upper: Option<f64>) -> f64 {
    match (lower, upper) {
        (None, None) => u,
        (Some(a), None) => a + u.exp(),
        (None, Some(b)) => b - u.exp(),
        (Some(a), Some(b)) => {
            let s = if u > 0.0 {
                1.0 / (1.0 + (-u).exp())
            } else {
                u.exp() / (1.0 + u.exp())
            };
            a + (b - a) * s
        }
    }
}

/// A finite bound, or none (`-inf` as a lower bound is no bound, as in
/// Stan).
fn bound(
    e: Option<&laplace_sampler_syntax::lapis::ast::Expr>,
    env: &HashMap<String, Num>,
    lower: bool,
) -> anyhow::Result<Option<f64>> {
    let Some(e) = e else { return Ok(None) };
    let x = eval(e, env).map_err(anyhow::Error::msg)?.as_f64();
    anyhow::ensure!(!x.is_nan(), "a bound is NaN");
    Ok(match (lower, x) {
        (true, x) if x == f64::NEG_INFINITY => None,
        (false, x) if x == f64::INFINITY => None,
        _ => Some(x),
    })
}

fn size(
    e: &laplace_sampler_syntax::lapis::ast::Expr,
    env: &HashMap<String, Num>,
    what: &str,
) -> anyhow::Result<usize> {
    match eval(e, env).map_err(anyhow::Error::msg)? {
        Num::Int(n) if n >= 0 => Ok(n as usize),
        Num::Int(n) => anyhow::bail!("{what} is {n}, below 0"),
        Num::Real(_) => unreachable!("sizes are checked to be ints"),
    }
}

/// A JSON number (or CmdStan's "inf", "-inf", "NaN" strings) as f64.
fn real_of(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => match s.to_ascii_lowercase().as_str() {
            "inf" | "+inf" | "infinity" | "+infinity" => Some(f64::INFINITY),
            "-inf" | "-infinity" => Some(f64::NEG_INFINITY),
            "nan" => Some(f64::NAN),
            _ => None,
        },
        _ => None,
    }
}

/// An f64 for the child's JSON: non-finite values as strings.
fn real_json(x: f64) -> Value {
    if x.is_finite() {
        json!(x)
    } else if x.is_nan() {
        json!("nan")
    } else if x > 0.0 {
        json!("inf")
    } else {
        json!("-inf")
    }
}

/// Checks one data value against its shape and bounds; returns it in the
/// form the child reads (ints as ints, reals as numbers or strings, a
/// matrix as rows).
struct DataCheck<'a> {
    name: &'a str,
    lower: Option<f64>,
    upper: Option<f64>,
}

impl DataCheck<'_> {
    fn within(&self, x: f64, at: &str) -> anyhow::Result<()> {
        if let Some(a) = self.lower {
            anyhow::ensure!(
                x >= a,
                "--data: `{}`{at} is {x}, below its lower bound {a}",
                self.name
            );
        }
        if let Some(b) = self.upper {
            anyhow::ensure!(
                x <= b,
                "--data: `{}`{at} is {x}, above its upper bound {b}",
                self.name
            );
        }
        Ok(())
    }

    fn value(
        &self,
        shape: &Shape,
        v: &Value,
        env: &HashMap<String, Num>,
        at: &str,
    ) -> anyhow::Result<Value> {
        let name = self.name;
        Ok(match shape {
            Shape::Int => {
                let i = v
                    .as_i64()
                    .or_else(|| {
                        v.as_f64()
                            .filter(|x| x.fract() == 0.0 && x.abs() < 9e15)
                            .map(|x| x as i64)
                    })
                    .ok_or_else(|| {
                        anyhow::anyhow!("--data: `{name}`{at} should be an int, got {v}")
                    })?;
                self.within(i as f64, at)?;
                json!(i)
            }
            Shape::Real => {
                let x = real_of(v).ok_or_else(|| {
                    anyhow::anyhow!("--data: `{name}`{at} should be a number, got {v}")
                })?;
                if !x.is_nan() {
                    self.within(x, at)?;
                }
                real_json(x)
            }
            Shape::Vector(n) => {
                let n = size(n, env, &format!("`{name}`'s size"))?;
                let xs = v.as_array().ok_or_else(|| {
                    anyhow::anyhow!(
                        "--data: `{name}`{at} should be a vector of {n}, got {}",
                        short(v)
                    )
                })?;
                anyhow::ensure!(
                    xs.len() == n,
                    "--data: `{name}`{at} has {} elements; it is declared with {n}",
                    xs.len()
                );
                Value::Array(
                    xs.iter()
                        .enumerate()
                        .map(|(i, x)| self.value(&Shape::Real, x, env, &format!("{at}[{}]", i + 1)))
                        .collect::<anyhow::Result<_>>()?,
                )
            }
            Shape::Matrix(r, c) => {
                let r = size(r, env, &format!("`{name}`'s row count"))?;
                let c = size(c, env, &format!("`{name}`'s column count"))?;
                let rows = v
                    .as_array()
                    .ok_or_else(|| anyhow::anyhow!("--data: `{name}`{at} should be a {r} x {c} matrix (a list of rows), got {}", short(v)))?;
                anyhow::ensure!(
                    rows.len() == r,
                    "--data: `{name}`{at} has {} rows; it is declared with {r}",
                    rows.len()
                );
                let mut out = vec![];
                for (i, row) in rows.iter().enumerate() {
                    let xs = row.as_array().ok_or_else(|| {
                        anyhow::anyhow!(
                            "--data: row {} of `{name}`{at} should be a list of {c} numbers",
                            i + 1
                        )
                    })?;
                    anyhow::ensure!(
                        xs.len() == c,
                        "--data: row {} of `{name}`{at} has {} elements; it is declared with {c} columns",
                        i + 1,
                        xs.len()
                    );
                    out.push(Value::Array(
                        xs.iter()
                            .enumerate()
                            .map(|(j, x)| {
                                self.value(
                                    &Shape::Real,
                                    x,
                                    env,
                                    &format!("{at}[{}, {}]", i + 1, j + 1),
                                )
                            })
                            .collect::<anyhow::Result<_>>()?,
                    ));
                }
                Value::Array(out)
            }
            Shape::Array(e, len) => {
                let xs = v.as_array().ok_or_else(|| {
                    anyhow::anyhow!("--data: `{name}`{at} should be an array, got {}", short(v))
                })?;
                // S8: `array[N]` is checked against the data, as vector[N] is.
                if let Some(n) = len {
                    let n = size(n, env, &format!("`{name}`'s length"))?;
                    anyhow::ensure!(
                        xs.len() == n,
                        "--data: `{name}`{at} has {} elements; it is declared with {n}",
                        xs.len()
                    );
                }
                Value::Array(
                    xs.iter()
                        .enumerate()
                        .map(|(i, x)| self.value(e, x, env, &format!("{at}[{}]", i + 1)))
                        .collect::<anyhow::Result<_>>()?,
                )
            }
        })
    }
}

impl DataCheck<'_> {
    /// [`DataCheck::value`] for many numbers: written to `out` (f64 or i64,
    /// little-endian), returning their shape. None when anything is not as
    /// declared, for `value` to say what; and for an array of arrays, or an
    /// empty one, which go as JSON.
    fn pack(
        &self,
        shape: &Shape,
        v: &Value,
        env: &HashMap<String, Num>,
        out: &mut Vec<u8>,
    ) -> Option<Vec<usize>> {
        let inside =
            |x: f64| self.lower.is_none_or(|a| x >= a) && self.upper.is_none_or(|b| x <= b);
        let mut reals = |v: &Value, n: usize| -> Option<()> {
            let xs = v.as_array().filter(|xs| xs.len() == n)?;
            for x in xs {
                let x = real_of(x).filter(|x| x.is_nan() || inside(*x))?;
                out.extend(x.to_le_bytes());
            }
            Some(())
        };
        match shape {
            Shape::Int => {
                let i = v.as_i64().filter(|i| inside(*i as f64))?;
                out.extend(i.to_le_bytes());
                Some(vec![])
            }
            Shape::Real => {
                let x = real_of(v).filter(|x| x.is_nan() || inside(*x))?;
                out.extend(x.to_le_bytes());
                Some(vec![])
            }
            Shape::Vector(n) => {
                let n = size(n, env, "").ok()?;
                reals(v, n)?;
                Some(vec![n])
            }
            Shape::Matrix(r, c) => {
                let (r, c) = (size(r, env, "").ok()?, size(c, env, "").ok()?);
                let rows = v.as_array().filter(|rows| rows.len() == r)?;
                rows.iter().try_for_each(|row| reals(row, c))?;
                Some(vec![r, c])
            }
            Shape::Array(e, len) => {
                let xs = v.as_array().filter(|xs| !xs.is_empty())?;
                if let Some(n) = len {
                    (size(n, env, "").ok()? == xs.len()).then_some(())?;
                }
                if matches!(**e, Shape::Array(..)) {
                    return None;
                }
                let mut shape = vec![xs.len()];
                for (i, x) in xs.iter().enumerate() {
                    let inner = self.pack(e, x, env, out)?;
                    if i == 0 {
                        shape.extend(inner);
                    }
                }
                Some(shape)
            }
        }
    }
}

fn short(v: &Value) -> String {
    let s = v.to_string();
    if s.len() > 40 {
        format!("{}...", &s[..37])
    } else {
        s
    }
}

fn kind(shape: &Shape) -> Value {
    match shape {
        Shape::Int => json!("int"),
        Shape::Real => json!("real"),
        Shape::Vector(_) => json!("vector"),
        Shape::Matrix(..) => json!("matrix"),
        Shape::Array(e, _) => json!(["array", kind(e)]),
    }
}

/// Check an array's type and shape against `d`'s declaration; returns its
/// shape.
fn array_shape(
    d: &TargetVar,
    info: &laplace::arrays::ArrayInfo,
    env: &HashMap<String, Num>,
) -> anyhow::Result<Vec<usize>> {
    // The declared type with its sizes worked out, its shape (`None`: an
    // array's open length), and whether it holds ints.
    type Declared = (String, Vec<Option<usize>>, bool);
    fn declared(shape: &Shape, name: &str, env: &HashMap<String, Num>) -> anyhow::Result<Declared> {
        let n = |e, what: &str| size(e, env, &format!("`{name}`'s {what}"));
        Ok(match shape {
            Shape::Int => ("int".into(), vec![], true),
            Shape::Real => ("real".into(), vec![], false),
            Shape::Vector(e) => {
                let k = n(e, "size")?;
                (format!("vector[{k}]"), vec![Some(k)], false)
            }
            Shape::Matrix(r, c) => {
                let (r, c) = (n(r, "row count")?, n(c, "column count")?);
                (format!("matrix[{r}, {c}]"), vec![Some(r), Some(c)], false)
            }
            Shape::Array(e, len) => {
                let len = len.as_ref().map(|e| n(e, "length")).transpose()?;
                let (text, mut dims, int) = declared(e, name, env)?;
                dims.insert(0, len);
                let len = len.map_or(String::new(), |k| k.to_string());
                (format!("array[{len}] {text}"), dims, int)
            }
        })
    }
    let (text, dims, int) = declared(&d.shape, &d.name, env)?;
    if let Some(problem) = laplace::stan_data::wrong_type(info.kind, &info.descr, int) {
        anyhow::bail!(
            "--data: `{}` is declared `{text}`, and its array {problem}",
            d.name
        );
    }
    let fits = info.shape.len() == dims.len()
        && info
            .shape
            .iter()
            .zip(&dims)
            .all(|(have, want)| want.is_none_or(|w| w == *have));
    anyhow::ensure!(
        fits,
        "--data: `{}` is declared `{text}`, and its array has shape {}",
        d.name,
        python_shape(&info.shape)
    );
    Ok(info.shape.clone())
}

/// What the child needs for the target, and the layout this side
/// constrains with.
pub struct Prepared {
    /// `cfg["lapis_target"]`.
    pub config: Value,
    /// The numbers `config` refers to, sent after it.
    pub data: Vec<u8>,
    pub layout: Layout,
    /// A batched target's batch size and number of observations.
    pub batch: Option<(u64, u64)>,
}

/// Read `data` (a CmdStan JSON file, an `.npz`, or a directory of `.npy`
/// files), check it against `spec`, work out
/// the layout, and compile the functions into the cache.
pub fn prepare(spec: &TargetSpec, data: Option<&Path>) -> anyhow::Result<Prepared> {
    prepare_with(spec, data, None)
}

/// [`prepare`], with the batch size of a batched target (JAX step 9)
/// overridden by `--set batch_size=...`.
pub fn prepare_with(
    spec: &TargetSpec,
    data: Option<&Path>,
    batch_size: Option<u64>,
) -> anyhow::Result<Prepared> {
    if batch_size.is_some() && spec.batch.is_none() {
        anyhow::bail!(
            "--set batch_size: the target has no batched data (`batch(n) {{ }}` in its \
             data {{ }})"
        );
    }
    let arrays = data
        .filter(|p| is_array_data(p))
        .map(Arrays::open)
        .transpose()?;
    let json: Value = match data {
        Some(_) if arrays.is_some() => json!({}),
        Some(p) => {
            let text = std::fs::read_to_string(p)
                .map_err(|e| anyhow::anyhow!("--data {}: {e}", p.display()))?;
            serde_json::from_str(&text)
                .map_err(|e| anyhow::anyhow!("--data {}: not JSON: {e}", p.display()))?
        }
        None => {
            if let Some(d) = spec.data.first() {
                anyhow::bail!(
                    "the target declares data (`{}`, ...): give it with --data (a .json or .npz file, or a directory of .npy files)",
                    d.name
                );
            }
            json!({})
        }
    };
    let obj = json
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("--data must be a JSON object of name: value"))?;
    let mut env: HashMap<String, Num> = HashMap::new();
    let mut values = serde_json::Map::new();
    let mut bytes: Vec<u8> = vec![];
    // Batched data: every variable's first axis, which must agree.
    let mut lengths: Vec<(&str, usize)> = vec![];
    for d in &spec.data {
        let check = DataCheck {
            name: &d.name,
            lower: bound(d.lower.as_ref(), &env, true)?,
            upper: bound(d.upper.as_ref(), &env, false)?,
        };
        let missing = || {
            anyhow::anyhow!(
                "--data has no `{}` (declared in the target's data {{ }})",
                d.name
            )
        };
        let (value, length) = match &arrays {
            Some(a) => {
                let info = a.info(&d.name)?.ok_or_else(missing)?;
                let file = array_shape(d, &info, &env)?;
                if matches!(d.shape, Shape::Int | Shape::Real) {
                    let (_, v) = a.read(&d.name)?.ok_or_else(missing)?;
                    let v = match v {
                        Values::Int(v) => json!(v[0]),
                        Values::Real(v) => real_json(v[0]),
                    };
                    (check.value(&d.shape, &v, &env, "")?, 0)
                } else {
                    // NumPy reads it in the child, and checks its bounds
                    // there: the numbers never pass through here.
                    let entry = json!({
                        "kind": kind(&d.shape),
                        "file": std::path::absolute(a.file_of(&d.name))?,
                        "key": (!a.path().is_dir()).then_some(&d.name),
                        "lower": check.lower,
                        "upper": check.upper,
                    });
                    values.insert(d.name.clone(), entry);
                    (Value::Null, file[0])
                }
            }
            None => {
                let v = obj.get(&d.name).ok_or_else(missing)?;
                let at = bytes.len();
                match check.pack(&d.shape, v, &env, &mut bytes) {
                    Some(shape) if !shape.is_empty() => {
                        values.insert(
                            d.name.clone(),
                            json!({"kind": kind(&d.shape), "at": at, "shape": shape}),
                        );
                        (Value::Null, shape[0])
                    }
                    _ => {
                        bytes.truncate(at);
                        let value = check.value(&d.shape, v, &env, "")?;
                        let n = value.as_array().map_or(0, Vec::len);
                        (value, n)
                    }
                }
            }
        };
        if spec
            .batch
            .as_ref()
            .is_some_and(|b| b.vars.contains(&d.name))
        {
            lengths.push((&d.name, length));
        }
        match &d.shape {
            Shape::Int => {
                env.insert(d.name.clone(), Num::Int(value.as_i64().unwrap()));
            }
            Shape::Real => {
                env.insert(d.name.clone(), Num::Real(real_of(&value).unwrap()));
            }
            _ => {}
        }
        if !value.is_null() {
            values.insert(
                d.name.clone(),
                json!({"kind": kind(&d.shape), "value": value}),
            );
        }
    }
    let mut params: Vec<ParamLayout> = vec![];
    let mut reals = HashMap::new();
    let mut column = 0;
    for p in &spec.parameters {
        let l = param_layout(p, &env, &reals)?;
        if l.shape.is_empty() {
            reals.insert(l.name.clone(), (params.len(), column));
        }
        column += l.size();
        params.push(l);
    }
    for p in &params {
        if let Transform::Bounds {
            lower: Some(a),
            upper: Some(b),
        } = p.transform
        {
            anyhow::ensure!(
                a < b,
                "parameter `{}`: its lower bound {a} is not below its upper bound {b}",
                p.name
            );
        }
    }
    let layout = Layout { params };
    anyhow::ensure!(
        layout.dim() > 0,
        "the target's parameters have no elements (every size is 0)"
    );
    let module = compile(spec)?;
    let arg_refs = |names: &[String]| -> Vec<Value> {
        names
            .iter()
            .map(
                |n| match spec.parameters.iter().position(|p| &p.name == n) {
                    Some(i) => json!({"param": i}),
                    None => json!({"data": n}),
                },
            )
            .collect()
    };
    let args = arg_refs(&spec.args);
    let mut batched = None;
    let batch = match &spec.batch {
        None => Value::Null,
        Some(b) => {
            let (first, n_all) = lengths[0];
            if let Some((other, len)) = lengths.iter().find(|(_, l)| *l != n_all) {
                anyhow::bail!(
                    "--data: the batched data must all have the same length (their \
                     observations): `{first}` has {n_all}, `{other}` has {len}"
                );
            }
            anyhow::ensure!(
                n_all > 0,
                "--data: the batched data (`{first}`, ...) has no observations"
            );
            let size = batch_size.unwrap_or(b.size);
            anyhow::ensure!(size >= 1, "batch_size must be at least 1");
            anyhow::ensure!(
                size as usize <= n_all,
                "the batch size {size} is larger than the data ({n_all} observations). help: \
                 --set batch_size=<at most {n_all}>, or batch({n_all}) for the whole data"
            );
            batched = Some((size, n_all as u64));
            json!({
                "size": size,
                "data_size": n_all,
                "vars": b.vars,
                "likelihood_args": arg_refs(&b.likelihood_args),
            })
        }
    };
    let config = json!({
        "module": module,
        "data": values,
        "parameters": layout.params.iter().map(|p| json!({
            "name": p.name,
            "shape": p.shape,
            "transform": match &p.transform {
                Transform::Bounds { lower, upper } => {
                    json!({"kind": "bounds", "lower": lower, "upper": upper})
                }
                Transform::Affine { offset, multiplier } => json!({
                    "kind": "affine",
                    "offset": offset.as_ref().map(Scalar::json),
                    "multiplier": multiplier.as_ref().map(Scalar::json),
                }),
                Transform::Simplex => json!({"kind": "simplex"}),
                Transform::Ordered => json!({"kind": "ordered"}),
                Transform::PositiveOrdered => json!({"kind": "positive_ordered"}),
                Transform::CholeskyCorr => json!({"kind": "cholesky_factor_corr"}),
            },
        })).collect::<Vec<_>>(),
        "args": args,
        "names": layout.free_names(),
        "batch": batch,
    });
    Ok(Prepared {
        config,
        data: bytes,
        layout,
        batch: batched,
    })
}

fn param_layout(
    p: &TargetVar,
    env: &HashMap<String, Num>,
    reals: &HashMap<String, (usize, usize)>,
) -> anyhow::Result<ParamLayout> {
    let what = |s: &str| format!("parameter `{}`'s {s}", p.name);
    let shape = match &p.shape {
        Shape::Real => vec![],
        Shape::Vector(n) => vec![size(n, env, &what("size"))?],
        Shape::Matrix(r, c) => vec![
            size(r, env, &what("row count"))?,
            size(c, env, &what("column count"))?,
        ],
        _ => unreachable!("checked: reals, vectors, matrices"),
    };
    let transform = match &p.constraint {
        Constraint::None => Transform::Bounds {
            lower: bound(p.lower.as_ref(), env, true)?,
            upper: bound(p.upper.as_ref(), env, false)?,
        },
        Constraint::Affine { offset, multiplier } => {
            let scalar = |e: &Option<Expr>, which: &str, positive: bool| {
                let Some(e) = e else { return Ok(None) };
                let s = Scalar::new(e, env, reals)
                    .map_err(|e| anyhow::anyhow!("{}: {e}", what(which)))?;
                // One that reads a parameter is checked where it is used:
                // there the log density is -inf.
                if let Scalar::Const(x) = s {
                    anyhow::ensure!(
                        x.is_finite() && (!positive || x > 0.0),
                        "{} is {x}; it must be {}",
                        what(which),
                        if positive {
                            "positive and finite"
                        } else {
                            "finite"
                        }
                    );
                }
                Ok(Some(s))
            };
            Transform::Affine {
                offset: scalar(offset, "offset", false)?,
                multiplier: scalar(multiplier, "multiplier", true)?,
            }
        }
        Constraint::Simplex => Transform::Simplex,
        Constraint::Ordered => Transform::Ordered,
        Constraint::PositiveOrdered => Transform::PositiveOrdered,
        Constraint::CholeskyFactorCorr => Transform::CholeskyCorr,
    };
    if matches!(transform, Transform::Simplex | Transform::CholeskyCorr) {
        anyhow::ensure!(
            shape[0] > 0,
            "{} is 0; a {} needs at least 1",
            what("size"),
            if transform == Transform::Simplex {
                "simplex"
            } else {
                "cholesky_factor_corr"
            }
        );
    }
    Ok(ParamLayout {
        name: p.name.clone(),
        shape,
        transform,
    })
}

/// Emit the target's functions into `<cache>/targets/<hash>/target.py`.
pub fn compile(spec: &TargetSpec) -> anyhow::Result<PathBuf> {
    match &spec.batch {
        None => compile_function(&spec.checked, &spec.label, &spec.entry),
        Some(b) => compile_entries(
            &spec.checked,
            &spec.label,
            &[("PRIOR", &spec.entry), ("LIKELIHOOD", &b.likelihood)],
        ),
    }
}

/// Emit `entry` and the functions it reaches (checked by
/// `check::check_target`) into `<cache>/targets/<hash>/target.py`, with
/// `TARGET` its Python name. `label` names where they came from.
pub fn compile_function(
    checked: &laplace_sampler_syntax::lapis::check::Checked,
    label: &str,
    entry: &str,
) -> anyhow::Result<PathBuf> {
    compile_entries(checked, label, &[("TARGET", entry)])
}

/// [`compile_function`] with several entry points, each bound to a module
/// constant (`jax_emit::emit_target_entries`).
pub fn compile_entries(
    checked: &laplace_sampler_syntax::lapis::check::Checked,
    label: &str,
    entries: &[(&str, &str)],
) -> anyhow::Result<PathBuf> {
    let module = jax_emit::emit_target_entries(checked, &Registry::standard(), label, entries)
        .map_err(|es| {
            anyhow::anyhow!(
                "{}",
                es.iter()
                    .map(|e| e.to_string())
                    .collect::<Vec<_>>()
                    .join("\n")
            )
        })?;
    let key = &crate::sha256_hex(module.as_bytes())[..16];
    let path = crate::jax::cache_root()?
        .join("targets")
        .join(key)
        .join("target.py");
    if std::fs::read_to_string(&path).ok().as_deref() != Some(module.as_str()) {
        std::fs::create_dir_all(path.parent().unwrap())?;
        std::fs::write(&path, &module)?;
    }
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transforms_are_stans() {
        assert_eq!(constrain(0.3, None, None), 0.3);
        assert!((constrain(0.0, Some(2.0), None) - 3.0).abs() < 1e-15);
        assert!((constrain(0.0, None, Some(2.0)) - 1.0).abs() < 1e-15);
        assert!((constrain(0.0, Some(-1.0), Some(3.0)) - 1.0).abs() < 1e-15);
        // Far out, the logistic stays inside its interval.
        assert_eq!(constrain(800.0, Some(0.0), Some(1.0)), 1.0);
        assert_eq!(constrain(-800.0, Some(0.0), Some(1.0)), 0.0);
    }

    #[test]
    fn columns_are_stans() {
        let l = Layout {
            params: vec![
                ParamLayout {
                    name: "a".into(),
                    shape: vec![],
                    transform: Transform::Bounds {
                        lower: None,
                        upper: None,
                    },
                },
                ParamLayout {
                    name: "v".into(),
                    shape: vec![2],
                    transform: Transform::Bounds {
                        lower: None,
                        upper: None,
                    },
                },
                ParamLayout {
                    name: "m".into(),
                    shape: vec![2, 3],
                    transform: Transform::Bounds {
                        lower: None,
                        upper: None,
                    },
                },
            ],
        };
        assert_eq!(
            l.columns(),
            ["a", "v.1", "v.2", "m.1.1", "m.2.1", "m.1.2", "m.2.2", "m.1.3", "m.2.3"]
        );
        assert_eq!(l.dim(), 9);
    }

    /// JAX step 9: what `prepare_with` checks on a batched target's data,
    /// and the batch it records.
    #[test]
    fn batched_data_is_checked() {
        let d = std::env::temp_dir().join(format!("laplace_prepare_batch_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(
            d.join("m.lapis"),
            "functions {\n  real prior(real mu) { return normal_lpdf(mu | 0, 1); }\n  \
             real lik(vector y, vector w, real mu) { return normal_lpdf(y | mu, 1) + sum(w); }\n}\n",
        )
        .unwrap();
        let src = "sampler s {\n  target {\n    data { int N; int M; batch(2) { vector[N] y; vector[M] w; } }\n    \
                   parameters { real mu; }\n    log_prior = ./m.lapis::prior(mu);\n    \
                   log_likelihood = ./m.lapis::lik(y, w, mu);\n  }\n  kernel { rest : sgld(); }\n}\n";
        let f = laplace_sampler_syntax::lapsampler::SamplerFile::from_source(
            "s.lapsampler",
            src.into(),
            &d,
        )
        .unwrap_or_else(|e| panic!("{e:?}"));
        let spec = f.target.as_ref().unwrap();
        let with = |data: Value, size: Option<u64>| {
            let p = d.join("data.json");
            std::fs::write(&p, data.to_string()).unwrap();
            prepare_with(spec, Some(&p), size)
        };
        let ok = with(
            json!({"N": 3, "M": 3, "y": [1, 2, 3], "w": [0, 0, 0]}),
            None,
        )
        .unwrap();
        assert_eq!(ok.config["batch"]["size"], 2);
        assert_eq!(ok.config["batch"]["data_size"], 3);
        assert_eq!(ok.config["batch"]["vars"], json!(["y", "w"]));
        assert_eq!(
            ok.config["batch"]["likelihood_args"],
            json!([{"data": "y"}, {"data": "w"}, {"param": 0}])
        );
        let all = with(
            json!({"N": 3, "M": 3, "y": [1, 2, 3], "w": [0, 0, 0]}),
            Some(3),
        )
        .unwrap();
        assert_eq!(all.config["batch"]["size"], 3);
        for (data, size, want) in [
            (
                json!({"N": 3, "M": 2, "y": [1, 2, 3], "w": [0, 0]}),
                None,
                "the same length",
            ),
            (
                json!({"N": 0, "M": 0, "y": [], "w": []}),
                None,
                "has no observations",
            ),
            (
                json!({"N": 3, "M": 3, "y": [1, 2, 3], "w": [0, 0, 0]}),
                Some(4),
                "larger than the data (3",
            ),
            (
                json!({"N": 3, "M": 3, "y": [1, 2, 3], "w": [0, 0, 0]}),
                Some(0),
                "at least 1",
            ),
        ] {
            let e = with(data, size).err().expect(want).to_string();
            assert!(e.contains(want), "{want}: {e}");
        }
    }

    /// S12: data as arrays. Scalars are read here, the rest stays in its
    /// file, its type and shape checked against the declaration.
    /// Numbers go as bytes; what is not as declared goes the slow way, which
    /// says what is wrong with it.
    #[test]
    fn numbers_are_packed() {
        let env = HashMap::new();
        let check = DataCheck {
            name: "x",
            lower: Some(0.0),
            upper: None,
        };
        let pack = |shape: &Shape, v: Value| {
            let mut out = vec![];
            let shape = check.pack(shape, &v, &env, &mut out)?;
            Some((shape, out))
        };
        let reals = |xs: &[f64]| xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let array = |e: Shape| Shape::Array(Box::new(e), None);
        assert_eq!(
            pack(&array(Shape::Real), json!([1, 2.5, "inf"])),
            Some((vec![3], reals(&[1.0, 2.5, f64::INFINITY])))
        );
        assert_eq!(
            pack(&array(Shape::Int), json!([7, 0])),
            Some((vec![2], [7i64.to_le_bytes(), 0i64.to_le_bytes()].concat()))
        );
        for (shape, v) in [
            (array(Shape::Real), json!([1, -1])),
            (array(Shape::Int), json!([1.5])),
            (array(Shape::Int), json!([])),
            (array(array(Shape::Int)), json!([[1], [2]])),
            (array(Shape::Real), json!(3)),
        ] {
            assert_eq!(pack(&shape, v.clone()), None, "{v}");
        }
    }

    #[test]
    fn array_data_is_checked_and_left_in_its_file() {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path();
        std::fs::write(
            d.join("m.lapis"),
            "functions {\n  real f(matrix X, array[] int k, real mu) { return mu; }\n}\n",
        )
        .unwrap();
        let src = "sampler s {\n  target {\n    data { int N; matrix[N, 2] X; \
                   array[] int<lower=0> k; }\n    parameters { real mu; }\n    \
                   log_density = ./m.lapis::f(X, k, mu);\n  }\n  kernel { rest : mala(); }\n}\n";
        let f = laplace_sampler_syntax::lapsampler::SamplerFile::from_source(
            "s.lapsampler",
            src.into(),
            d,
        )
        .unwrap_or_else(|e| panic!("{e:?}"));
        let spec = f.target.as_ref().unwrap();
        let data = d.join("data");
        std::fs::create_dir(&data).unwrap();
        let npy = |name: &str, descr: &str, shape: &str, bytes: Vec<u8>| {
            let dict =
                format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}\n");
            let mut out = b"\x93NUMPY\x01\x00".to_vec();
            out.extend((dict.len() as u16).to_le_bytes());
            out.extend(dict.as_bytes());
            out.extend(bytes);
            std::fs::write(data.join(format!("{name}.npy")), out).unwrap();
        };
        npy("N", "<i8", "()", 3i64.to_le_bytes().to_vec());
        npy("X", "<f4", "(3, 2)", vec![0; 24]);
        npy("k", "<i2", "(4,)", vec![0; 8]);
        let ok = prepare(spec, Some(&data)).unwrap().config;
        assert_eq!(ok["data"]["N"], json!({"kind": "int", "value": 3}));
        assert_eq!(
            ok["data"]["k"],
            json!({
                "kind": ["array", "int"], "file": data.join("k.npy"), "key": null,
                "lower": 0.0, "upper": null
            })
        );
        let error = || prepare(spec, Some(&data)).err().unwrap().to_string();
        npy("X", "<f4", "(2, 3)", vec![0; 24]);
        assert_eq!(
            error(),
            "--data: `X` is declared `matrix[3, 2]`, and its array has shape (2, 3)"
        );
        npy("X", "<f4", "(3, 2)", vec![0; 24]);
        npy("k", "<f8", "(1,)", vec![0; 8]);
        assert!(
            error()
                .starts_with("--data: `k` is declared `array[] int`, and its array holds floats"),
            "{}",
            error()
        );
        std::fs::remove_file(data.join("k.npy")).unwrap();
        assert!(error().contains("--data has no `k`"), "{}", error());
    }

    /// S13: values only known with the data are checked with it.
    #[test]
    fn constrained_parameters_are_laid_out_and_checked() {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path();
        std::fs::write(
            d.join("m.lapis"),
            "functions {\n  real f(real mu, vector th, vector s, matrix L) { return mu; }\n}\n",
        )
        .unwrap();
        let src = "sampler s {\n  target {\n    data { int K; real a; }\n    parameters { real mu; \
                   vector<offset=mu * a, multiplier=a>[2] th; simplex[K] s; \
                   cholesky_factor_corr[K] L; }\n    log_density = ./m.lapis::f(mu, th, s, L);\n  }\n  \
                   kernel { rest : mala(); }\n}\n";
        let f = laplace_sampler_syntax::lapsampler::SamplerFile::from_source(
            "s.lapsampler",
            src.into(),
            d,
        )
        .unwrap_or_else(|e| panic!("{e:?}"));
        let spec = f.target.as_ref().unwrap();
        let with = |k: i64, a: f64| {
            let p = d.join("d.json");
            std::fs::write(&p, json!({"K": k, "a": a}).to_string()).unwrap();
            prepare(spec, Some(&p))
        };
        let ok = with(3, 2.0).unwrap();
        assert_eq!(ok.layout.dim(), 1 + 2 + 2 + 3);
        assert_eq!(
            ok.config["names"],
            json!(["mu", "th.1", "th.2", "s.1", "s.2", "L.1", "L.2", "L.3"])
        );
        assert_eq!(
            ok.config["parameters"][1]["transform"],
            json!({"kind": "affine", "offset": ["*", {"param": 0}, 2.0], "multiplier": 2.0})
        );
        let mut out = vec![];
        ok.layout
            .constrain(&[1.5, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], &mut out);
        let third = 1.0 / 3.0;
        assert_eq!(out[..6], [1.5, 3.0, 5.0, third, third, third]);
        assert_eq!(out[6..], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        // Far out, still a simplex and a Cholesky factor.
        ok.layout
            .constrain(&[0.0, 0.0, 0.0, 900.0, -900.0, 50.0, -50.0, 50.0], &mut out);
        assert!(out.iter().all(|x| x.is_finite()), "{out:?}");
        assert!((out[3..6].iter().sum::<f64>() - 1.0).abs() < 1e-12);

        let error = |k, a| with(k, a).err().unwrap().to_string();
        assert_eq!(
            error(3, -1.0),
            "parameter `th`'s multiplier is -1; it must be positive and finite"
        );
        assert_eq!(
            error(0, 1.0),
            "parameter `s`'s size is 0; a simplex needs at least 1"
        );
    }
}
