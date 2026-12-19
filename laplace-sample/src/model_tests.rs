//! JAX step 7: a model package's tests (`laplace test` in a package with
//! `kind = "models"`, through `laplace sampler test-models`).
//!
//! A test is a value: a function of the package, the arguments to call it
//! with, and the value it must return, computed by something independent
//! (Stan, SciPy, a hand derivation). Cases live in `tests/*.test.toml`:
//!
//! ```toml
//! [[case]]
//! name = "standard normal at 0.5"
//! function = "normal_model"
//! expected = -1.0439385332046727
//! args = { y = [0.5], mu = 0.0, sigma = 1.0 }
//! ```
//!
//! - `args` names every parameter of the function. Values: an `int` an
//!   integer, a `real` a number (`inf`, `-inf` and `nan` are TOML
//!   numbers), a `vector` an array of numbers, a `matrix` an array of rows,
//!   an `array[] T` an array of T.
//! - `expected` is the exact value; `-inf` also accepts NaN, which a
//!   target counts as `-inf` (the JAX built-ins' value for invalid
//!   parameters). `tolerance` (default 1e-8) is relative to
//!   `max(1, |expected|)`.
//! - `gradient` (default true): where the value is finite, JAX's gradient
//!   with respect to every `real`, `vector` and `matrix` argument must be
//!   finite and agree with central finite differences along random
//!   directions, to 1e-6 relative (beyond what rounding explains).
//!
//! Every function is checked as a target runs it (`check::check_target`),
//! compiled as for a `target { }`, and run on the JAX backend
//! (`laplace_jax.model_test`, float64). Coverage: a function is covered
//! when a case calls it or a function a case calls reaches it.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use laplace::manifest::{self, PackageKind};
use laplace::package::{self, MODELS_DIR};
use laplace_sampler_syntax::lapis::ast::{FunDef, Span, TypeExpr};
use laplace_sampler_syntax::lapis::builtins::Registry;
use laplace_sampler_syntax::lapis::check::{check_target, Checked};
use laplace_sampler_syntax::lapis::file::{package_functions, with_imports};
use laplace_sampler_syntax::lapis::imports::{ImportScope, Imports};
use laplace_sampler_syntax::lapis::jax::reachable_from;
use laplace_sampler_syntax::lapis::types::{Size, Ty};
use serde::Deserialize;
use serde_json::{json, Value};

/// Where a model package keeps its tests.
pub const TESTS_DIR: &str = "tests";
/// A test file's suffix.
pub const TEST_SUFFIX: &str = ".test.toml";
/// `tolerance` when a case gives none.
pub const DEFAULT_TOLERANCE: f64 = 1e-8;
/// How far JAX's gradient may be from finite differences.
pub const GRADIENT_TOLERANCE: f64 = 1e-6;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TestFile {
    #[serde(default)]
    case: Vec<CaseSpec>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CaseSpec {
    name: String,
    function: String,
    expected: f64,
    #[serde(default)]
    args: toml::Table,
    tolerance: Option<f64>,
    gradient: Option<bool>,
}

/// What `laplace test` was asked for.
#[derive(Clone, Copy, Debug, Default)]
pub struct Options<'a> {
    /// Only the cases whose name contains this.
    pub filter: Option<&'a str>,
    /// Fail when a function is not covered.
    pub require_coverage: bool,
}

/// A run's report (for stdout) and whether it passed.
#[derive(Debug)]
pub struct Outcome {
    pub report: String,
    pub passed: bool,
}

/// A model package, read and parsed.
struct Package {
    name: String,
    version: String,
    functions: Vec<FunDef>,
}

/// One case, ready to run.
struct Case {
    file: String,
    name: String,
    function: String,
    args: Vec<Value>,
    expected: f64,
    tolerance: f64,
    gradient: bool,
}

/// The parameter kinds a case can give, as `laplace_jax.target._value`
/// takes them, and their checker types.
fn kind_of(t: &TypeExpr) -> Option<(Value, Ty)> {
    Some(match t {
        TypeExpr::Int => (json!("int"), Ty::Int),
        TypeExpr::Real => (json!("real"), Ty::Real),
        TypeExpr::Vector(_) => (json!("vector"), Ty::Vector(Size::Unknown)),
        TypeExpr::Matrix(_) => (json!("matrix"), Ty::Matrix(Size::Unknown, Size::Unknown)),
        TypeExpr::Array(e, _) => {
            let (k, t) = kind_of(e)?;
            (json!(["array", k]), Ty::Array(Box::new(t), None))
        }
        TypeExpr::Void | TypeExpr::Tuple(_) => return None,
    })
}

/// A TOML number as JSON: `inf`/`nan` as the strings `_value` reads.
fn number(v: &toml::Value) -> Option<Value> {
    match v {
        toml::Value::Integer(i) => Some(json!(*i)),
        toml::Value::Float(x) if x.is_finite() => Some(json!(*x)),
        toml::Value::Float(x) if x.is_nan() => Some(json!("nan")),
        toml::Value::Float(x) => Some(json!(if *x > 0.0 { "inf" } else { "-inf" })),
        _ => None,
    }
}

/// `v` as a value of `kind`, or what is wrong with it.
fn convert(kind: &Value, v: &toml::Value) -> Result<Value, String> {
    let array = |v: &toml::Value| v.as_array().cloned();
    match kind.as_str() {
        Some("int") => match v {
            toml::Value::Integer(i) => Ok(json!(*i)),
            _ => Err("an int: give an integer".into()),
        },
        Some("real") => number(v).ok_or_else(|| "a real: give a number".into()),
        Some("vector") => array(v)
            .and_then(|xs| xs.iter().map(number).collect::<Option<Vec<_>>>())
            .map(Value::Array)
            .ok_or_else(|| "a vector: give an array of numbers".into()),
        Some("matrix") => {
            let bad = || "a matrix: give an array of rows, each an array of numbers".to_string();
            let rows = array(v).ok_or_else(bad)?;
            let rows: Vec<Vec<Value>> = rows
                .iter()
                .map(|r| array(r).and_then(|xs| xs.iter().map(number).collect()))
                .collect::<Option<_>>()
                .ok_or_else(bad)?;
            if rows.windows(2).any(|w| w[0].len() != w[1].len()) {
                return Err("a matrix, but its rows have different lengths".into());
            }
            Ok(json!(rows))
        }
        _ => {
            let elem = &kind[1];
            let items = array(v).ok_or_else(|| {
                format!(
                    "an array of {}: give an array",
                    elem.as_str().unwrap_or("arrays")
                )
            })?;
            items
                .iter()
                .enumerate()
                .map(|(i, x)| convert(elem, x).map_err(|e| format!("element {}: {e}", i + 1)))
                .collect::<Result<Vec<_>, _>>()
                .map(Value::Array)
        }
    }
}

fn read_package(dir: &Path, errors: &mut Vec<String>) -> anyhow::Result<Package> {
    let m = manifest::read_package_manifest(&dir.join("laplace.toml"))?;
    anyhow::ensure!(
        m.kind == PackageKind::Models,
        "`{}` is not a model package (`kind = \"models\"` in its laplace.toml): {}",
        m.name,
        match m.kind {
            PackageKind::Kernels => "a kernel package's tests are `laplace test` there",
            _ => "a function library's tests are `laplace test`, with CmdStan",
        }
    );
    package::check_model_package(dir, &m)
        .map_err(|problem| anyhow::anyhow!("`{}` ({}) {problem}", m.name, dir.display()))?;
    let models = dir.join(MODELS_DIR);
    let label = |f: &str| format!("{MODELS_DIR}/{f}");
    // Each file parses and holds functions only.
    for stem in package::model_files(dir)? {
        let path = package::lapis_file(&models, &stem);
        let f = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let src = std::fs::read_to_string(&path)?;
        match crate::lapis::parse::parse(&label(&f), &src) {
            Err(e) => errors.push(e.to_string()),
            Ok(k) if k.has_kernel => errors.push(format!(
                "{}: holds a kernel; a model package holds functions only (kernels go in a \
                 kernel package, `kind = \"kernels\"`)",
                label(&f)
            )),
            Ok(_) => {}
        }
    }
    // S2: what the package imports comes from its own laplace.lock (`laplace
    // add` run in the package folder), as for a function library's tests.
    let scope = ImportScope {
        project_dir: dir.to_path_buf(),
        cache_root: laplace::resolve::default_cache_root(),
        owner: None,
    };
    let mut acc = Imports::default();
    let own = package_functions(&models, None, &label, Some(&scope), &mut acc);
    let all = with_imports(vec![], own, acc);
    errors.extend(all.errors.iter().map(|e| e.to_string()));
    let functions = all.functions;
    Ok(Package {
        name: m.name,
        version: m.version,
        functions,
    })
}

/// The 1-based line of the first line of `text` containing `needle`.
fn line_of(text: &str, needle: &str) -> usize {
    text.lines()
        .position(|l| l.contains(needle))
        .map_or(1, |i| i + 1)
}

/// Run the tests of the model package in `dir`.
pub fn run(dir: &Path, options: Options<'_>) -> anyhow::Result<Outcome> {
    let mut errors: Vec<String> = vec![];
    let pkg = read_package(dir, &mut errors)?;
    let mut out = String::new();

    // The cases.
    let tests = dir.join(TESTS_DIR);
    let mut files: Vec<PathBuf> = std::fs::read_dir(&tests)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.file_name()
                            .is_some_and(|n| n.to_string_lossy().ends_with(TEST_SUFFIX))
                })
                .collect()
        })
        .unwrap_or_default();
    files.sort();

    let mut cases: Vec<Case> = vec![];
    // function -> (checked, its file and line for messages)
    let mut checked: BTreeMap<String, Option<Checked>> = BTreeMap::new();
    let mut warnings: Vec<String> = vec![];
    for path in &files {
        let shown = format!(
            "{TESTS_DIR}/{}",
            path.file_name().unwrap().to_string_lossy()
        );
        let text = std::fs::read_to_string(path)?;
        let file: TestFile = match toml::from_str(&text) {
            Ok(f) => f,
            Err(e) => {
                errors.push(format!("{shown}: {e}"));
                continue;
            }
        };
        for c in file.case {
            let at = format!("{shown}:{}", line_of(&text, &format!("\"{}\"", c.name)));
            let Some(f) = pkg.functions.iter().find(|f| f.name == c.function) else {
                let mut names: Vec<&str> = pkg.functions.iter().map(|f| f.name.as_str()).collect();
                names.sort();
                errors.push(format!(
                    "{at}: case `{}`: `{}` has no function `{}`; its functions are: {}",
                    c.name,
                    pkg.name,
                    c.function,
                    names.join(", ")
                ));
                continue;
            };
            // Arguments, by parameter name.
            let mut args = vec![];
            let mut types = vec![];
            let mut bad = false;
            for (t, p) in &f.params {
                let Some((kind, ty)) = kind_of(t) else {
                    errors.push(format!(
                        "{at}: case `{}`: `{}` takes `{p}` as a {t:?}, which a test cannot give",
                        c.name, c.function
                    ));
                    bad = true;
                    continue;
                };
                match c.args.get(p) {
                    None => {
                        errors.push(format!(
                            "{at}: case `{}`: no value for `{p}` (`{}` takes {})",
                            c.name,
                            c.function,
                            f.params
                                .iter()
                                .map(|(_, n)| format!("`{n}`"))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ));
                        bad = true;
                    }
                    Some(v) => match convert(&kind, v) {
                        Ok(value) => {
                            args.push(json!({"kind": kind, "value": value}));
                            types.push((p.clone(), ty));
                        }
                        Err(e) => {
                            errors.push(format!("{at}: case `{}`: `{p}` is {e}", c.name));
                            bad = true;
                        }
                    },
                }
            }
            for k in c.args.keys() {
                if !f.params.iter().any(|(_, n)| n == k) {
                    errors.push(format!(
                        "{at}: case `{}`: `{}` has no parameter `{k}`",
                        c.name, c.function
                    ));
                    bad = true;
                }
            }
            if bad {
                continue;
            }
            if !checked.contains_key(&c.function) {
                let call = (shown.as_str(), Span { line: 1, col: 1 });
                let result = check_target(
                    &pkg.functions,
                    &c.function,
                    &types,
                    call,
                    &Registry::standard(),
                );
                let k = match result {
                    Ok(k) => {
                        warnings.extend(k.warnings.iter().map(|w| w.to_string()));
                        Some(k)
                    }
                    Err(es) => {
                        errors.extend(es.iter().map(|e| e.to_string()));
                        None
                    }
                };
                checked.insert(c.function.clone(), k);
            }
            if options.filter.is_some_and(|f| !c.name.contains(f)) {
                continue;
            }
            cases.push(Case {
                file: shown.clone(),
                name: c.name,
                function: c.function,
                args,
                expected: c.expected,
                tolerance: c.tolerance.unwrap_or(DEFAULT_TOLERANCE),
                gradient: c.gradient.unwrap_or(true),
            });
        }
    }
    warnings.sort();
    warnings.dedup();
    for w in &warnings {
        out.push_str(&format!("warning: {w}\n"));
    }
    if !errors.is_empty() {
        errors.dedup();
        anyhow::bail!("{out}{}", errors.join("\n"));
    }

    // Coverage, over every case whatever the filter.
    let mut covered: BTreeSet<String> = BTreeSet::new();
    for (name, k) in &checked {
        if let Some(k) = k {
            covered.extend(reachable_from(&k.kernel, name));
        }
    }
    // The package's own functions: an imported one (`dep__f`, S2) is its
    // own package's to test.
    let all: BTreeSet<String> = pkg
        .functions
        .iter()
        .filter(|f| !f.name.contains("__"))
        .map(|f| f.name.clone())
        .collect();
    let uncovered: Vec<&String> = all.difference(&covered).collect();

    // Run.
    let mut passed = 0;
    let mut failed = 0;
    if cases.is_empty() {
        out.push_str(&match (files.is_empty(), options.filter) {
            (true, _) => format!(
                "no tests: {} has no *{TEST_SUFFIX} files\n",
                tests.display()
            ),
            (false, Some(f)) => format!("no case of `{}` has a name containing {f:?}\n", pkg.name),
            (false, None) => "no cases\n".to_string(),
        });
    } else {
        let mut modules: BTreeMap<String, PathBuf> = BTreeMap::new();
        for c in &cases {
            if !modules.contains_key(&c.function) {
                let k = checked[&c.function].as_ref().expect("checked");
                let label = format!("package {} {}", pkg.name, pkg.version);
                modules.insert(
                    c.function.clone(),
                    crate::jax_target::compile_function(k, &label, &c.function)?,
                );
            }
        }
        let cfg = json!({
            "cases": cases.iter().enumerate().map(|(i, c)| json!({
                "module": modules[&c.function],
                "args": c.args,
                "gradient": c.gradient,
                "seed": i + 1,
            })).collect::<Vec<_>>(),
        });
        let results = python(&cfg)?;
        let list = results["cases"].as_array().cloned().unwrap_or_default();
        anyhow::ensure!(
            list.len() == cases.len(),
            "laplace_jax.model_test returned {} results for {} cases",
            list.len(),
            cases.len()
        );
        out.push_str(&format!(
            "testing {} {}: {} case{} from {} file{} on the JAX backend (jax {}, {})\n",
            pkg.name,
            pkg.version,
            cases.len(),
            if cases.len() == 1 { "" } else { "s" },
            files.len(),
            if files.len() == 1 { "" } else { "s" },
            results["jax_version"].as_str().unwrap_or("?"),
            results["device"].as_str().unwrap_or("?"),
        ));
        for (c, r) in cases.iter().zip(&list) {
            let verdict = judge(c, r);
            let (tag, text) = match &verdict {
                Ok(note) => {
                    passed += 1;
                    ("ok  ", note.clone())
                }
                Err(why) => {
                    failed += 1;
                    ("FAIL", why.clone())
                }
            };
            out.push_str(&format!("  {tag}  {}: {} -- {text}\n", c.file, c.name));
        }
    }
    let coverage_ok = uncovered.is_empty() || !options.require_coverage;
    if uncovered.is_empty() {
        out.push_str(&format!(
            "coverage: every function of `{}` is reached by a case ({})\n",
            pkg.name,
            all.len()
        ));
    } else {
        out.push_str(&format!(
            "{}: {} of {} function{} of `{}` {} not reached by any case: {}\n",
            if options.require_coverage {
                "error"
            } else {
                "warning"
            },
            uncovered.len(),
            all.len(),
            if all.len() == 1 { "" } else { "s" },
            pkg.name,
            if uncovered.len() == 1 { "is" } else { "are" },
            uncovered
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if passed + failed > 0 {
        out.push_str(&format!("{passed} passed, {failed} failed\n"));
    }
    Ok(Outcome {
        report: out,
        passed: failed == 0 && coverage_ok,
    })
}

fn read_number(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => match s.as_str() {
            "inf" => Some(f64::INFINITY),
            "-inf" => Some(f64::NEG_INFINITY),
            "nan" => Some(f64::NAN),
            _ => None,
        },
        _ => None,
    }
}

/// A case's verdict: `Ok(note)` or `Err(why)`.
fn judge(c: &Case, r: &Value) -> Result<String, String> {
    if let Some(e) = r["error"].as_str() {
        return Err(format!("error: {e}"));
    }
    let got = read_number(&r["value"]).ok_or("no value came back")?;
    let e = c.expected;
    if e.is_nan() {
        return if got.is_nan() {
            Ok("NaN, as expected".into())
        } else {
            Err(format!("{got}, expected NaN"))
        };
    }
    if e.is_infinite() {
        let ok = got == e || (e < 0.0 && got.is_nan());
        return if ok {
            Ok(format!("{e}, as expected"))
        } else {
            Err(format!("{got}, expected {e}"))
        };
    }
    if !got.is_finite() {
        return Err(format!(
            "{got}, expected {e}{}",
            if got.is_nan() {
                " (NaN: an invalid argument to a built-in, or 0 * inf)"
            } else {
                ""
            }
        ));
    }
    let off = (got - e).abs() / e.abs().max(1.0);
    if off > c.tolerance {
        return Err(format!(
            "{got}, expected {e} (off by {off:.1e} relative, tolerance {:.0e})",
            c.tolerance
        ));
    }
    let mut note = format!("value off by {off:.1e}");
    if c.gradient {
        let g = &r["gradient"];
        if g.is_null() {
            return Err("no gradient came back".into());
        }
        if g["finite"] == json!(false) {
            return Err(
                "the gradient is not finite (NaN or inf): a sqrt, log or division at 0, or an \
                 `if` whose other branch is NaN; see the docs' target rules"
                    .into(),
            );
        }
        if g["directions"] == json!(0) {
            note.push_str(", no real arguments to differentiate");
        } else {
            match g["error"].as_f64() {
                None => {
                    return Err(format!(
                        "{}: move the point further inside, or set `gradient = false`",
                        g["note"]
                            .as_str()
                            .unwrap_or("the finite differences failed")
                    ))
                }
                Some(err) if err > GRADIENT_TOLERANCE => {
                    return Err(format!(
                        "the gradient differs from finite differences by {err:.1e} (tolerance \
                         {GRADIENT_TOLERANCE:.0e}): a function JAX cannot differentiate \
                         correctly, e.g. through a rounding step"
                    ))
                }
                Some(0.0) => note.push_str(", gradient agrees with finite differences"),
                Some(err) => note.push_str(&format!(", gradient off by {err:.1e}")),
            }
        }
    }
    Ok(note)
}

/// `python -m laplace_jax.model_test` on `cfg`.
fn python(cfg: &Value) -> anyhow::Result<Value> {
    let py = crate::jax::python();
    let mut child = Command::new(&py)
        .args(["-m", "laplace_jax.model_test"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| {
            anyhow::anyhow!(
                "cannot run `{py}` ({e}). help: {}",
                crate::jax::install_help()
            )
        })?;
    {
        let mut stdin = child.stdin.take().expect("piped");
        writeln!(stdin, "{cfg}")?;
    }
    let output = child.wait_with_output()?;
    anyhow::ensure!(
        output.status.success(),
        "laplace_jax.model_test failed ({}). help: {}",
        output.status,
        crate::jax::install_help()
    );
    serde_json::from_slice(&output.stdout)
        .map_err(|e| anyhow::anyhow!("laplace_jax.model_test said something that is not JSON: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments_convert_by_kind() {
        let v = |s: &str| -> toml::Value {
            toml::from_str::<toml::Table>(&format!("x = {s}")).unwrap()["x"].clone()
        };
        assert_eq!(convert(&json!("int"), &v("3")).unwrap(), json!(3));
        assert!(convert(&json!("int"), &v("3.0")).is_err());
        assert_eq!(convert(&json!("real"), &v("3")).unwrap(), json!(3));
        assert_eq!(convert(&json!("real"), &v("-inf")).unwrap(), json!("-inf"));
        assert_eq!(
            convert(&json!("vector"), &v("[1, 2.5]")).unwrap(),
            json!([1, 2.5])
        );
        assert_eq!(
            convert(&json!("matrix"), &v("[[1, 2], [3, 4]]")).unwrap(),
            json!([[1, 2], [3, 4]])
        );
        let e = convert(&json!("matrix"), &v("[[1, 2], [3]]")).unwrap_err();
        assert!(e.contains("different lengths"), "{e}");
        let e = convert(&json!(["array", "int"]), &v("[1, 2.5]")).unwrap_err();
        assert!(e.contains("element 2: an int"), "{e}");
    }

    #[test]
    fn verdicts() {
        let case = |expected: f64| Case {
            file: "tests/a.test.toml".into(),
            name: "a".into(),
            function: "f".into(),
            args: vec![],
            expected,
            tolerance: 1e-8,
            gradient: true,
        };
        let g = json!({"finite": true, "error": 1e-9, "directions": 3});
        assert!(judge(&case(-1.0), &json!({"value": -1.0, "gradient": g})).is_ok());
        let e = judge(&case(-1.0), &json!({"value": -1.1, "gradient": g})).unwrap_err();
        assert!(e.contains("off by"), "{e}");
        // -inf accepts NaN (a target's -inf), and gradients are not asked.
        assert!(judge(&case(f64::NEG_INFINITY), &json!({"value": "nan"})).is_ok());
        assert!(judge(&case(f64::NEG_INFINITY), &json!({"value": -3.0})).is_err());
        let bad = json!({"finite": false, "error": null, "directions": 0});
        let e = judge(&case(-1.0), &json!({"value": -1.0, "gradient": bad})).unwrap_err();
        assert!(e.contains("not finite"), "{e}");
        let off = json!({"finite": true, "error": 1e-3, "directions": 3});
        let e = judge(&case(-1.0), &json!({"value": -1.0, "gradient": off})).unwrap_err();
        assert!(e.contains("finite differences"), "{e}");
        let e = judge(&case(-1.0), &json!({"error": "TypeError: x"})).unwrap_err();
        assert!(e.contains("TypeError"), "{e}");
    }
}
