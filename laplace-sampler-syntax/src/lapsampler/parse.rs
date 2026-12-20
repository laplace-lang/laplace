//! `.lapsampler` text -> [`SamplerAst`]. Spans are line:column.

use pest::iterators::Pair;
use pest::Parser;
use pest_derive::Parser;

use crate::lapis::ast::{Span, TargetDecl};
use crate::lapis::LapError;

#[derive(Parser)]
#[grammar = "lapsampler/grammar.pest"]
struct SamplerParser;

#[derive(Clone, Debug, PartialEq)]
pub struct SamplerAst {
    pub name: String,
    pub span: Span,
    pub imports: Vec<Import>,
    pub lines: Vec<Line>,
    pub kernel_block: Option<Span>,
    pub warmup: Vec<Setting>,
    pub draws: Vec<Setting>,
    /// `init { }` (E5), the first one if several (a duplicate is reported).
    pub init: Option<InitBlock>,
    /// `hessian = autodiff;` (B1, Q29), the first one if several.
    pub hessian: Option<WordSetting>,
    /// `population { }` (extensions C2), the first one if several.
    pub population: Option<PopulationBlock>,
    /// `target { }` (JAX step 5), the first one if several.
    pub target: Option<TargetBlock>,
    /// Sections in source order (for duplicate errors).
    pub sections: Vec<(&'static str, Span)>,
}

/// `target { data { } parameters { } log_density = f(...); }` (JAX step 5):
/// the model, as Lapis functions.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetBlock {
    pub span: Span,
    /// `data { }`'s declarations (Lapis syntax).
    pub data: Vec<TargetDecl>,
    /// `parameters { }`'s declarations.
    pub parameters: Vec<TargetDecl>,
    pub density: Option<Density>,
    /// `log_prior = ...;` and `log_likelihood = ...;` (JAX step 9).
    pub prior: Option<Density>,
    pub likelihood: Option<Density>,
    /// `batch(n) { }` in `data { }` (JAX step 9): its declarations are in
    /// `data`, in order, and named here.
    pub batch: Option<BatchGroup>,
    /// `data`, `parameters`, `log_density`, `log_prior`,
    /// `log_likelihood` and `batch(n)`, in source order (duplicates are
    /// reported by the checker; only the first of each counts).
    pub parts: Vec<(&'static str, Span)>,
}

/// `batch(n) { vector[N] y; matrix[N, D] X; }` in a target's `data { }`.
#[derive(Clone, Debug, PartialEq)]
pub struct BatchGroup {
    /// `n`, as written (0 is the checker's error).
    pub size: u64,
    /// The variables declared in it.
    pub names: Vec<String>,
    pub span: Span,
}

/// `log_density = source::name(a, b, c);`
#[derive(Clone, Debug, PartialEq)]
pub struct Density {
    pub source: DensitySource,
    pub name: String,
    /// Data and parameter names, as passed.
    pub args: Vec<(String, Span)>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum DensitySource {
    /// `f(...)`: no source given (an error with a `help:`).
    None,
    /// `./model.lapis::f(...)`, as written.
    Path(String),
    /// `package::f(...)`.
    Library(String),
}

/// `import langevin`, or `import langevin@0.1.0`: a pin, checked against
/// laplace.lock as in a `.laplace` (the lock still chooses the version).
#[derive(Clone, Debug, PartialEq)]
pub struct Import {
    pub name: String,
    pub version: Option<String>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Setting {
    pub name: String,
    pub value: f64,
    pub span: Span,
}

/// `init { optimize(...); name = word; }` (extensions E5).
#[derive(Clone, Debug, PartialEq)]
pub struct InitBlock {
    pub span: Span,
    /// Every `optimize(...)` (more than one is reported by the checker).
    pub optimize: Vec<Optimize>,
    pub settings: Vec<WordSetting>,
}

/// `optimize(method = lbfgs, starts = 4, iterations = 2000)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Optimize {
    pub span: Span,
    pub args: Vec<WordArg>,
}

/// An argument whose value is a number or a word (`lbfgs`, `restart`).
#[derive(Clone, Debug, PartialEq)]
pub struct WordArg {
    pub name: String,
    pub value: WordValue,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum WordValue {
    Number(f64),
    Word(String),
}

impl std::fmt::Display for WordValue {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            WordValue::Number(v) => write!(f, "{v}"),
            WordValue::Word(w) => f.write_str(w),
        }
    }
}

/// `population { size = 32; adapt = shared; shared_archive { ... } }`
/// (extensions C2, E9).
#[derive(Clone, Debug, PartialEq)]
pub struct PopulationBlock {
    pub span: Span,
    /// `name = number | word;`, in order.
    pub settings: Vec<WordArg>,
    /// Every `shared_archive { }` (more than one is reported).
    pub archives: Vec<ArchiveBlock>,
}

/// `shared_archive { initial = 330; thin = 10; max = 4000; }`.
#[derive(Clone, Debug, PartialEq)]
pub struct ArchiveBlock {
    pub span: Span,
    pub settings: Vec<Setting>,
}

/// `metric = hessian;`: a setting whose value is a word.
#[derive(Clone, Debug, PartialEq)]
pub struct WordSetting {
    pub name: String,
    pub value: String,
    pub span: Span,
    /// The value's position.
    pub value_span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum LineTarget {
    Block {
        params: Vec<String>,
        label: Option<String>,
    },
    Rest,
}

impl LineTarget {
    /// The line's label: its `as` name, else its parameters joined with
    /// `_`, else `rest`. Names its CSV columns, its `laplace_kernel_<label>`
    /// line and its `--set <label>.<name>`.
    pub fn label(&self) -> String {
        match self {
            LineTarget::Rest => "rest".to_string(),
            LineTarget::Block { params, label } => {
                label.clone().unwrap_or_else(|| params.join("_"))
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub target: LineTarget,
    pub kernel: KExpr,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ArgValue {
    Number(f64),
    Bool(bool),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Arg {
    pub name: String,
    pub value: ArgValue,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum KExpr {
    /// A built-in kernel: `mala(step_size = 0.1)`.
    BuiltIn {
        name: String,
        args: Vec<Arg>,
        span: Span,
    },
    /// A local `.lapis`: `./kernels/mala.lapis(eps = 0.05)`.
    Path {
        path: String,
        args: Vec<Arg>,
        span: Span,
    },
    /// A library kernel: `langevin::mala(eps = 0.05)` (Phase 4).
    Library {
        package: String,
        name: String,
        args: Vec<Arg>,
        span: Span,
    },
    Seq(Vec<KExpr>, Span),
    Mix(Vec<(f64, KExpr)>, Span),
    Repeat(f64, Box<KExpr>, Span),
    Adapt(Box<KExpr>, Vec<Arg>, Span),
    On(Vec<String>, Box<KExpr>, Span),
}

impl KExpr {
    pub fn span(&self) -> Span {
        match self {
            KExpr::BuiltIn { span, .. }
            | KExpr::Path { span, .. }
            | KExpr::Library { span, .. } => *span,
            KExpr::Seq(_, s)
            | KExpr::Mix(_, s)
            | KExpr::Repeat(_, _, s)
            | KExpr::Adapt(_, _, s)
            | KExpr::On(_, _, s) => *s,
        }
    }
}

fn span(p: &Pair<Rule>) -> Span {
    let (line, col) = p.as_span().start_pos().line_col();
    Span { line, col }
}

fn rule_name(r: &Rule) -> String {
    match r {
        Rule::EOI => "end of file".into(),
        Rule::kw_sampler => "`sampler`".into(),
        Rule::ident => "a name".into(),
        Rule::kernel_line => "a kernel line (`block(...) : kernel` or `rest : kernel`)".into(),
        Rule::line_target => "`block(...)` or `rest`".into(),
        Rule::kexpr => "a kernel".into(),
        Rule::setting => "`name = value;`".into(),
        Rule::number => "a number".into(),
        Rule::args | Rule::arg => "`name = value`".into(),
        Rule::kw_as => "`as`".into(),
        Rule::library_block => "`library {`".into(),
        Rule::kernel_block => "`kernel {`".into(),
        Rule::warmup_block => "`warmup {`".into(),
        Rule::draws_block => "`draws {`".into(),
        Rule::import => "`import <package>`".into(),
        Rule::init_block => "`init {`".into(),
        Rule::hessian_setting => "`hessian = ...;`".into(),
        Rule::hessian_mode => "finite-diff or autodiff".into(),
        Rule::optimize_stmt => "`optimize(...)`".into(),
        Rule::init_setting => "`name = value;`".into(),
        Rule::word_arg => "`name = value`".into(),
        Rule::population_block => "`population {`".into(),
        Rule::pop_setting => "`name = value;`".into(),
        Rule::shared_archive => "`shared_archive {`".into(),
        Rule::target_block => "`target {`".into(),
        Rule::target_data => "`data {`".into(),
        Rule::target_params => "`parameters {`".into(),
        Rule::target_density => "`log_density = ...;`".into(),
        Rule::batch_group => "`batch(n) {`".into(),
        Rule::density_fn => "a function (`package::name` or `./file.lapis::name`)".into(),
        // Rough edge 51: no internal rule names in messages.
        other => {
            let name = format!("{other:?}");
            match name.strip_prefix("kw_") {
                Some(word) => format!("`{word}`"),
                None => name,
            }
        }
    }
}

/// Rough edge 51: a plain-words message for the mistakes the grammar
/// can only describe as "expected X". `rest` is the source from the
/// error position on.
fn explain(rest: &str, msg: &str) -> Option<String> {
    let word: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    let after = rest[word.len()..].trim_start();
    // An unknown section: `frob { ... }` where a section belongs.
    if msg.contains("`kernel`") && msg.contains("`warmup`") && !word.is_empty() {
        return Some(format!(
            "unknown section `{word}`; the sections are library, kernel, warmup, draws, \
             hessian, init, population and target"
        ));
    }
    // `rest as others : ...`
    if word == "rest" && after.starts_with("as") {
        return Some(
            "`rest` cannot be renamed with `as`: it is always called `rest`; only a \
             `block(...)` line takes a label"
                .to_string(),
        );
    }
    // `block(a[1]) : ...`
    if word == "block" && after.starts_with('(') {
        let inside = &after[1..after.find(')').unwrap_or(after.len())];
        if inside.contains('[') {
            let names: Vec<&str> = inside
                .split(',')
                .map(|n| n.split('[').next().unwrap_or(n).trim())
                .collect();
            return Some(format!(
                "a block takes whole parameters, not elements: write `block({})`",
                names.join(", ")
            ));
        }
    }
    // `rest : nuts;` -- a kernel without its brackets.
    if msg == "expected a kernel"
        && !word.is_empty()
        && !after.starts_with('(')
        && !after.starts_with("::")
    {
        return Some(format!(
            "a kernel is called with brackets: write `{word}()`"
        ));
    }
    None
}

fn dedupe(msg: &str) -> String {
    let Some(rest) = msg.strip_prefix("expected ") else {
        return msg.to_string();
    };
    let mut items: Vec<&str> = vec![];
    for part in rest.split(", ") {
        let part = part.strip_prefix("or ").unwrap_or(part);
        for item in part.split(" or ") {
            if !items.contains(&item) {
                items.push(item);
            }
        }
    }
    match items.len() {
        0 => msg.to_string(),
        1 => format!("expected {}", items[0]),
        n => format!("expected {} or {}", items[..n - 1].join(", "), items[n - 1]),
    }
}

/// `target { }`: the declarations' text goes through the `.lapis`
/// grammar, with spans in this file.
fn build_target(file: &str, src: &str, p: Pair<Rule>) -> Result<TargetBlock, LapError> {
    let mut t = TargetBlock {
        span: span(&p),
        data: vec![],
        parameters: vec![],
        density: None,
        prior: None,
        likelihood: None,
        batch: None,
        parts: vec![],
    };
    for part in p.into_inner() {
        let psp = span(&part);
        match part.as_rule() {
            Rule::target_data => {
                t.parts.push(("data", psp));
                let first = !t.parts[..t.parts.len() - 1]
                    .iter()
                    .any(|(p, _)| *p == "data");
                let mut decls = vec![];
                for x in part.into_inner() {
                    match x.as_rule() {
                        Rule::data_text => {
                            let (a, b) = (x.as_span().start(), x.as_span().end());
                            decls.extend(crate::lapis::parse::parse_decls(file, src, a, b, true)?);
                        }
                        Rule::batch_group => {
                            let bsp = span(&x);
                            t.parts.push(("batch(n)", bsp));
                            let mut it = x.into_inner().filter(|y| y.as_rule() != Rule::kw_batch);
                            let n = it.next().unwrap();
                            let size = n.as_str().parse().unwrap_or(u64::MAX);
                            let text = it.next().unwrap();
                            let (a, b) = (text.as_span().start(), text.as_span().end());
                            let group = crate::lapis::parse::parse_decls(file, src, a, b, true)?;
                            if first && t.batch.is_none() {
                                t.batch = Some(BatchGroup {
                                    size,
                                    names: group.iter().map(|d| d.decl.name.clone()).collect(),
                                    span: bsp,
                                });
                            }
                            decls.extend(group);
                        }
                        _ => {}
                    }
                }
                if first {
                    t.data = decls;
                }
            }
            Rule::target_params => {
                t.parts.push(("parameters", psp));
                let text = part
                    .into_inner()
                    .find(|x| x.as_rule() == Rule::decl_text)
                    .unwrap();
                let (a, b) = (text.as_span().start(), text.as_span().end());
                let decls = crate::lapis::parse::parse_decls(file, src, a, b, false)?;
                if t.parameters.is_empty() {
                    t.parameters = decls;
                }
            }
            Rule::target_density => {
                let mut it = part.into_inner();
                let role = it.next().unwrap().into_inner().next().unwrap().as_rule();
                let role = match role {
                    Rule::kw_log_prior => "log_prior",
                    Rule::kw_log_likelihood => "log_likelihood",
                    _ => "log_density",
                };
                t.parts.push((role, psp));
                let f = it.next().unwrap();
                let mut fi = f.into_inner();
                let first = fi.next().unwrap();
                let (source, name) = match fi.next() {
                    None => (DensitySource::None, first.as_str().to_string()),
                    Some(n) => (
                        if first.as_rule() == Rule::fn_path {
                            DensitySource::Path(first.as_str().to_string())
                        } else {
                            DensitySource::Library(first.as_str().to_string())
                        },
                        n.as_str().to_string(),
                    ),
                };
                let args = it.map(|a| (a.as_str().to_string(), span(&a))).collect();
                let slot = match role {
                    "log_prior" => &mut t.prior,
                    "log_likelihood" => &mut t.likelihood,
                    _ => &mut t.density,
                };
                if slot.is_none() {
                    *slot = Some(Density {
                        source,
                        name,
                        args,
                        span: psp,
                    });
                }
            }
            _ => {}
        }
    }
    Ok(t)
}

pub fn parse(file: &str, src: &str) -> Result<SamplerAst, LapError> {
    let mut pairs = SamplerParser::parse(Rule::file, src).map_err(|e| {
        let (line, col) = match e.line_col {
            pest::error::LineColLocation::Pos(p) => p,
            pest::error::LineColLocation::Span(p, _) => p,
        };
        let e = e.renamed_rules(rule_name);
        let msg = match &e.variant {
            pest::error::ErrorVariant::ParsingError { .. } => dedupe(&e.variant.message()),
            pest::error::ErrorVariant::CustomError { message } => dedupe(message),
        };
        let at = match e.location {
            pest::error::InputLocation::Pos(p) => p,
            pest::error::InputLocation::Span((p, _)) => p,
        };
        if let Some(plain) = explain(&src[at.min(src.len())..], &msg) {
            return LapError::new(file, Span { line, col }, plain);
        }
        LapError::new(file, Span { line, col }, format!("syntax error: {msg}"))
    })?;
    let sampler = pairs.next().unwrap().into_inner().next().unwrap();
    let sp = span(&sampler);
    let mut it = sampler.into_inner();
    it.next(); // `sampler`
    let mut ast = SamplerAst {
        name: it.next().unwrap().as_str().to_string(),
        span: sp,
        imports: vec![],
        lines: vec![],
        kernel_block: None,
        warmup: vec![],
        draws: vec![],
        init: None,
        hessian: None,
        population: None,
        target: None,
        sections: vec![],
    };
    for s in it {
        let ssp = span(&s);
        match s.as_rule() {
            Rule::hessian_setting => {
                ast.sections.push(("hessian", ssp));
                let v = s
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::hessian_mode)
                    .unwrap();
                if ast.hessian.is_none() {
                    ast.hessian = Some(WordSetting {
                        name: "hessian".into(),
                        value: v.as_str().to_string(),
                        span: ssp,
                        value_span: span(&v),
                    });
                }
            }
            Rule::target_block => {
                ast.sections.push(("target", ssp));
                let t = build_target(file, src, s)?;
                if ast.target.is_none() {
                    ast.target = Some(t);
                }
            }
            Rule::library_block => {
                ast.sections.push(("library", ssp));
                for imp in s.into_inner().filter(|p| p.as_rule() == Rule::import) {
                    let isp = span(&imp);
                    let mut name = None;
                    let mut version = None;
                    for p in imp.into_inner() {
                        match p.as_rule() {
                            Rule::ident => name = Some(p.as_str().to_string()),
                            Rule::version => version = Some(p.as_str().to_string()),
                            _ => {}
                        }
                    }
                    ast.imports.push(Import {
                        name: name.unwrap(),
                        version,
                        span: isp,
                    });
                }
            }
            Rule::kernel_block => {
                ast.sections.push(("kernel", ssp));
                // A duplicate block is reported by the checker; only the
                // first one's lines count.
                if ast.kernel_block.is_none() {
                    ast.kernel_block = Some(ssp);
                    ast.lines.extend(
                        s.into_inner()
                            .filter(|p| p.as_rule() == Rule::kernel_line)
                            .map(build_line),
                    );
                }
            }
            Rule::warmup_block | Rule::draws_block => {
                let which = if s.as_rule() == Rule::warmup_block {
                    "warmup"
                } else {
                    "draws"
                };
                ast.sections.push((which, ssp));
                let settings: Vec<Setting> = s
                    .into_inner()
                    .filter(|p| p.as_rule() == Rule::setting)
                    .map(|p| {
                        let ssp = span(&p);
                        let mut i = p.into_inner();
                        Setting {
                            name: i.next().unwrap().as_str().to_string(),
                            value: i.next().unwrap().as_str().parse().unwrap_or(f64::NAN),
                            span: ssp,
                        }
                    })
                    .collect();
                if which == "warmup" {
                    ast.warmup.extend(settings)
                } else {
                    ast.draws.extend(settings)
                }
            }
            Rule::init_block => {
                ast.sections.push(("init", ssp));
                let mut block = InitBlock {
                    span: ssp,
                    optimize: vec![],
                    settings: vec![],
                };
                for p in s.into_inner() {
                    let psp = span(&p);
                    match p.as_rule() {
                        Rule::optimize_stmt => block.optimize.push(Optimize {
                            span: psp,
                            args: p
                                .into_inner()
                                .filter(|a| a.as_rule() == Rule::word_arg)
                                .map(|a| {
                                    let asp = span(&a);
                                    let mut i = a.into_inner();
                                    let name = i.next().unwrap().as_str().to_string();
                                    let v = i.next().unwrap();
                                    let value = match v.as_rule() {
                                        Rule::number => WordValue::Number(
                                            v.as_str().parse().unwrap_or(f64::NAN),
                                        ),
                                        _ => WordValue::Word(v.as_str().to_string()),
                                    };
                                    WordArg {
                                        name,
                                        value,
                                        span: asp,
                                    }
                                })
                                .collect(),
                        }),
                        Rule::init_setting => {
                            let mut i = p.into_inner();
                            let name = i.next().unwrap().as_str().to_string();
                            let v = i.next().unwrap();
                            block.settings.push(WordSetting {
                                name,
                                value: v.as_str().to_string(),
                                span: psp,
                                value_span: span(&v),
                            });
                        }
                        _ => {}
                    }
                }
                if ast.init.is_none() {
                    ast.init = Some(block);
                }
            }
            Rule::population_block => {
                ast.sections.push(("population", ssp));
                let mut block = PopulationBlock {
                    span: ssp,
                    settings: vec![],
                    archives: vec![],
                };
                for p in s.into_inner() {
                    let psp = span(&p);
                    match p.as_rule() {
                        Rule::pop_setting => {
                            let mut i = p.into_inner();
                            let name = i.next().unwrap().as_str().to_string();
                            let v = i.next().unwrap();
                            let value = match v.as_rule() {
                                Rule::number => {
                                    WordValue::Number(v.as_str().parse().unwrap_or(f64::NAN))
                                }
                                _ => WordValue::Word(v.as_str().to_string()),
                            };
                            block.settings.push(WordArg {
                                name,
                                value,
                                span: psp,
                            });
                        }
                        Rule::shared_archive => block.archives.push(ArchiveBlock {
                            span: psp,
                            settings: p
                                .into_inner()
                                .filter(|q| q.as_rule() == Rule::setting)
                                .map(|q| {
                                    let qsp = span(&q);
                                    let mut i = q.into_inner();
                                    Setting {
                                        name: i.next().unwrap().as_str().to_string(),
                                        value: i
                                            .next()
                                            .unwrap()
                                            .as_str()
                                            .parse()
                                            .unwrap_or(f64::NAN),
                                        span: qsp,
                                    }
                                })
                                .collect(),
                        }),
                        _ => {}
                    }
                }
                if ast.population.is_none() {
                    ast.population = Some(block);
                }
            }
            r => unreachable!("section {r:?}"),
        }
    }
    Ok(ast)
}

fn block_names(p: Pair<Rule>) -> Vec<String> {
    p.into_inner()
        .filter(|c| c.as_rule() == Rule::ident)
        .map(|c| c.as_str().to_string())
        .collect()
}

fn build_line(p: Pair<Rule>) -> Line {
    let sp = span(&p);
    let mut it = p.into_inner();
    let target_pair = it.next().unwrap();
    let mut t = target_pair.into_inner();
    let first = t.next().unwrap();
    let target = if first.as_rule() == Rule::kw_rest {
        LineTarget::Rest
    } else {
        let params = block_names(first);
        let label = t
            .find(|c| c.as_rule() == Rule::ident)
            .map(|c| c.as_str().to_string());
        LineTarget::Block { params, label }
    };
    Line {
        target,
        kernel: build_kexpr(it.next().unwrap()),
        span: sp,
    }
}

fn build_args(p: Option<Pair<Rule>>) -> Vec<Arg> {
    let Some(p) = p else { return vec![] };
    p.into_inner()
        .map(|a| {
            let asp = span(&a);
            let mut i = a.into_inner();
            let name = i.next().unwrap().as_str().to_string();
            let v = i.next().unwrap().into_inner().next().unwrap();
            let value = match v.as_rule() {
                Rule::boolean => ArgValue::Bool(v.as_str() == "true"),
                _ => ArgValue::Number(v.as_str().parse().unwrap_or(f64::NAN)),
            };
            Arg {
                name,
                value,
                span: asp,
            }
        })
        .collect()
}

fn build_kexpr(p: Pair<Rule>) -> KExpr {
    let inner = p.into_inner().next().unwrap();
    let sp = span(&inner);
    match inner.as_rule() {
        Rule::seq_call => KExpr::Seq(
            inner
                .into_inner()
                .filter(|c| c.as_rule() == Rule::kexpr)
                .map(build_kexpr)
                .collect(),
            sp,
        ),
        Rule::mix_call => KExpr::Mix(
            inner
                .into_inner()
                .filter(|c| c.as_rule() == Rule::mix_item)
                .map(|m| {
                    let mut i = m.into_inner();
                    let w = i.next().unwrap().as_str().parse().unwrap_or(f64::NAN);
                    (w, build_kexpr(i.next().unwrap()))
                })
                .collect(),
            sp,
        ),
        Rule::repeat_call => {
            let mut i = inner.into_inner().skip(1);
            let n = i.next().unwrap().as_str().parse().unwrap_or(f64::NAN);
            KExpr::Repeat(n, Box::new(build_kexpr(i.next().unwrap())), sp)
        }
        Rule::adapt_call => {
            let mut k = None;
            let mut args = vec![];
            for c in inner.into_inner() {
                match c.as_rule() {
                    Rule::kexpr => k = Some(build_kexpr(c)),
                    Rule::arg => {
                        args.extend(build_args_one(c));
                    }
                    _ => {}
                }
            }
            KExpr::Adapt(Box::new(k.unwrap()), args, sp)
        }
        Rule::on_call => {
            let mut i = inner.into_inner().skip(1);
            let names = block_names(i.next().unwrap());
            KExpr::On(names, Box::new(build_kexpr(i.next().unwrap())), sp)
        }
        Rule::namespaced => {
            let mut i = inner.into_inner();
            KExpr::Library {
                package: i.next().unwrap().as_str().to_string(),
                name: i.next().unwrap().as_str().to_string(),
                args: build_args(i.next()),
                span: sp,
            }
        }
        Rule::path_ref => {
            let mut i = inner.into_inner();
            let path = i.next().unwrap().as_str().to_string();
            KExpr::Path {
                path,
                args: build_args(i.next()),
                span: sp,
            }
        }
        Rule::named_call => {
            let mut i = inner.into_inner();
            let name = i.next().unwrap().as_str().to_string();
            KExpr::BuiltIn {
                name,
                args: build_args(i.next()),
                span: sp,
            }
        }
        r => unreachable!("kexpr {r:?}"),
    }
}

fn build_args_one(a: Pair<Rule>) -> Vec<Arg> {
    let asp = span(&a);
    let mut i = a.into_inner();
    let name = i.next().unwrap().as_str().to_string();
    let v = i.next().unwrap().into_inner().next().unwrap();
    let value = match v.as_rule() {
        Rule::boolean => ArgValue::Bool(v.as_str() == "true"),
        _ => ArgValue::Number(v.as_str().parse().unwrap_or(f64::NAN)),
    };
    vec![Arg {
        name,
        value,
        span: asp,
    }]
}
