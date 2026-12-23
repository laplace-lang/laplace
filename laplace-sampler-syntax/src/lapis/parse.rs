//! Source text -> [`KernelFile`]. Parse errors carry the line and column
//! pest reports; everything later (2.2 checks, runtime) uses node spans.

use pest::iterators::Pair;
use pest::pratt_parser::{Assoc, Op, PrattParser};
use pest::Parser;
use pest_derive::Parser;

use super::ast::*;
use super::LapError;

#[derive(Parser)]
#[grammar = "lapis/grammar.pest"]
struct KernelParser;

fn span(p: &Pair<Rule>) -> Span {
    let (line, col) = p.as_span().start_pos().line_col();
    Span { line, col }
}

/// Human names for the rules pest lists in "expected ..." messages.
fn rule_name(r: &Rule) -> String {
    match r {
        Rule::EOI => "end of file".into(),
        Rule::kw_kernel | Rule::kernel => "`kernel`".into(),
        Rule::kw_pub => "`pub`".into(),
        Rule::kw_functions => "`functions {`".into(),
        Rule::ident | Rule::callee => "a name".into(),
        Rule::library_block => "`library {`".into(),
        Rule::import_stmt => "`import`".into(),
        Rule::expr | Rule::operand | Rule::arith_expr => "an expression".into(),
        Rule::stmt => "a statement".into(),
        Rule::decl => "a declaration".into(),
        Rule::sized_type | Rule::constrained_type | Rule::affine_type => "a type".into(),
        Rule::constrained_decl | Rule::affine_decl => "a declaration".into(),
        Rule::affine => "`<offset=..., multiplier=...>`".into(),
        Rule::fundef => "a function definition".into(),
        Rule::tuning_block => "`tuning {`".into(),
        Rule::state_block => "`state {`".into(),
        Rule::init_block => "`init {`".into(),
        Rule::functions_block | Rule::shared_functions => "`functions {`".into(),
        Rule::step_block => "`step {`".into(),
        Rule::block => "`{`".into(),
        Rule::adapt_tag => "`@adapt(...)`".into(),
        Rule::assign_op => "`=`".into(),
        Rule::index => "`[`".into(),
        Rule::range_idx | Rule::range_lo | Rule::range_hi => "an index".into(),
        Rule::transpose => "`'`".into(),
        Rule::fixed_size | Rule::capacity => "an array size".into(),
        Rule::tuple_idx => "`.N`".into(),
        Rule::args => "arguments".into(),
        Rule::cond_bar => "`|`".into(),
        Rule::bounds => "`<lower=..., upper=...>`".into(),
        Rule::or
        | Rule::and
        | Rule::eq
        | Rule::ne
        | Rule::le
        | Rule::ge
        | Rule::lt
        | Rule::gt
        | Rule::add
        | Rule::sub
        | Rule::elmul
        | Rule::eldiv
        | Rule::mul
        | Rule::div
        | Rule::modulo
        | Rule::pow
        | Rule::intdiv
        | Rule::elpow
        | Rule::ldiv
        | Rule::cond_op => "an operator".into(),
        other => format!("{other:?}"),
    }
}

/// pest lists every alternative rule; several map to the same human name
/// ("an operator"), so collapse repeats: "expected A, A, or B" -> "expected
/// A or B".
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
    // At the top of a file (A5: shared functions, a kernel, or nothing
    // more), "end of file" is never what was meant.
    if items.contains(&"`kernel`") {
        items.retain(|i| *i != "end of file");
    }
    match items.len() {
        0 => msg.to_string(),
        1 => format!("expected {}", items[0]),
        n => format!("expected {} or {}", items[..n - 1].join(", "), items[n - 1]),
    }
}

/// Rough edge 56: a forgotten `;` makes pest fail at the first token of
/// the *next* line, with a list of what could have continued the
/// statement. When the failure is at the start of a line and the code line
/// before it ends in something a statement cannot end without (`;`, `{`,
/// `}`), point at the end of that line instead. Returns its line and the
/// column just past its last character.
fn missing_semicolon(src: &str, line: usize, col: usize) -> Option<(usize, usize)> {
    let lines: Vec<&str> = src.lines().collect();
    let here = lines.get(line.checked_sub(1)?)?;
    if !here
        .chars()
        .take(col.saturating_sub(1))
        .all(char::is_whitespace)
    {
        return None;
    }
    let (prev_line, prev) = lines[..line - 1]
        .iter()
        .enumerate()
        .rev()
        .map(|(i, l)| {
            let code = l.split("//").next().unwrap_or("").trim_end();
            (i + 1, code)
        })
        .find(|(_, code)| !code.trim().is_empty())?;
    let last = prev.chars().last()?;
    // A line that ends an expression: a name, a number or a closing bracket.
    let ends_an_expression = last.is_ascii_alphanumeric() || matches!(last, '_' | ')' | ']');
    let starts_a_statement = here
        .trim_start()
        .starts_with(|c: char| c.is_ascii_alphabetic() || c == '}');
    (ends_an_expression && starts_a_statement).then(|| (prev_line, prev.chars().count() + 1))
}

/// S1: a Lapis name starts with a letter and has no `__` (reserved for the
/// names laplace generates, as in `.laplace`: `pkg::f` becomes `pkg__f`).
/// Every identifier is checked, so declarations of every kind are covered
/// without listing them; the first appearance of a name is reported, which
/// is its declaration unless it is used before it is declared.
fn check_names(file: &str, root: &Pair<Rule>) -> Result<(), LapError> {
    for p in root.clone().into_inner().flatten() {
        if p.as_rule() != Rule::ident {
            continue;
        }
        if let Some(message) = name_problem(p.as_str()) {
            return Err(LapError::new(file, span(&p), message));
        }
    }
    Ok(())
}

/// What is wrong with `name` as a hand-written Lapis name, if anything.
pub fn name_problem(name: &str) -> Option<String> {
    if name.contains("__") {
        let fixed = name
            .split('_')
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("_");
        return Some(format!(
            "`{name}`: `__` is reserved for names laplace generates. help: rename it, e.g. \
             `{fixed}`"
        ));
    }
    if name.starts_with('_') {
        return Some(format!(
            "`{name}`: a name starts with a letter. help: rename it, e.g. `{}`",
            name.trim_start_matches('_')
        ));
    }
    None
}

/// Parse a whole file. `file` is only used in messages.
pub fn parse(file: &str, src: &str) -> Result<KernelFile, LapError> {
    let mut pairs = KernelParser::parse(Rule::file, src).map_err(|e| {
        let (line, col) = match e.line_col {
            pest::error::LineColLocation::Pos(p) => p,
            pest::error::LineColLocation::Span(p, _) => p,
        };
        let e = e.renamed_rules(rule_name);
        let msg = match &e.variant {
            pest::error::ErrorVariant::ParsingError { .. } => dedupe(&e.variant.message()),
            pest::error::ErrorVariant::CustomError { message } => dedupe(message),
        };
        if let Some((line, col)) = missing_semicolon(src, line, col) {
            return LapError::new(
                file,
                Span { line, col },
                "syntax error: missing `;` at the end of this line".to_string(),
            );
        }
        LapError::new(file, Span { line, col }, format!("syntax error: {msg}"))
    })?;
    let file_pair = pairs.next().expect("file rule");
    check_names(file, &file_pair)?;
    let mut kernel = None;
    let mut shared = vec![];
    let mut imports: Option<(Span, Vec<Import>)> = None;
    for p in file_pair.into_inner() {
        match p.as_rule() {
            Rule::library_block => {
                let at = span(&p);
                if let Some((first, _)) = &imports {
                    return Err(LapError::new(
                        file,
                        at,
                        format!(
                            "a second `library {{ }}`: a file has one (the first is at line {}). \
                             help: move these imports into it",
                            first.line
                        ),
                    ));
                }
                let mut list: Vec<Import> = vec![];
                for stmt in p.into_inner().filter(|c| c.as_rule() == Rule::import_stmt) {
                    let sp = span(&stmt);
                    let mut it = stmt.into_inner().skip(1);
                    let name = it.next().expect("name").as_str().to_string();
                    let version = it.next().map(|v| v.as_str()[1..].to_string());
                    if list.iter().any(|i| i.name == name) {
                        return Err(LapError::new(
                            file,
                            sp,
                            format!("`{name}` is imported twice. help: delete one `import {name}`"),
                        ));
                    }
                    list.push(Import {
                        name,
                        version,
                        span: sp,
                    });
                }
                imports = Some((at, list));
            }
            Rule::kernel => {
                if let Some(kw) = p.clone().into_inner().find(|c| c.as_rule() == Rule::kw_pub) {
                    return Err(LapError::new(
                        file,
                        span(&kw),
                        "`pub kernel`: a kernel is always public (a package exports every \
                         kernel in kernels/). help: delete `pub`",
                    ));
                }
                let k = build_kernel(p);
                if let Some(f) = k.functions.iter().find(|f| f.public) {
                    return Err(LapError::new(
                        file,
                        f.span,
                        format!(
                            "`pub {}`: a kernel's own functions are private to it. help: to \
                             share `{}`, move it to a `functions {{ }}` block outside the kernel",
                            f.name, f.name
                        ),
                    ));
                }
                kernel = Some(k);
            }
            Rule::shared_functions => shared.extend(p.into_inner().skip(1).map(|f| FunDef {
                origin: Some(file.to_string()),
                ..build_fundef(f)
            })),
            _ => {}
        }
    }
    let mut k = kernel.unwrap_or_else(|| KernelFile {
        docs: Docs::default(),
        name: String::new(),
        span: Span { line: 1, col: 1 },
        tuning: vec![],
        state: vec![],
        init: None,
        functions: vec![],
        step: None,
        sections: vec![],
        has_kernel: false,
        shared: vec![],
        uses_population: false,
        uses_batches: false,
        backend: None,
        backend_option: None,
        imports: vec![],
    });
    k.shared = shared;
    k.imports = imports.map(|(_, l)| l).unwrap_or_default();
    k.docs = doc_comments(src);
    Ok(k)
}

/// Stan's types that a target does not have.
const STAN_ONLY_TYPES: &[&str] = &[
    "unit_vector",
    "sum_to_zero_vector",
    "cholesky_factor_cov",
    "corr_matrix",
    "cov_matrix",
    "row_vector",
];

/// S13: those it does have, as `name[K]` in `parameters { }`.
const CONSTRAINED_TYPES: &[&str] = &[
    "simplex",
    "ordered",
    "positive_ordered",
    "cholesky_factor_corr",
];

/// JAX step 5: the declarations in `src[start..end]` (a `.lapsampler`'s
/// `target { data { ... } }`), with spans in `src`'s own lines and columns:
/// everything outside the range is blanked before parsing.
///
/// `data`: the text is a target's `data { }` (else its `parameters { }`),
/// which only changes the wording of errors.
pub fn parse_decls(
    file: &str,
    src: &str,
    start: usize,
    end: usize,
    data: bool,
) -> Result<Vec<TargetDecl>, LapError> {
    let blanked: String = src
        .char_indices()
        .map(|(i, c)| {
            if (start..end).contains(&i) || c == '\n' {
                c
            } else {
                ' '
            }
        })
        .collect();
    let mut pairs = KernelParser::parse(Rule::decls, &blanked).map_err(|e| {
        let (line, col) = match e.line_col {
            pest::error::LineColLocation::Pos(p) => p,
            pest::error::LineColLocation::Span(p, _) => p,
        };
        let at = match e.location {
            pest::error::InputLocation::Pos(p) => p,
            pest::error::InputLocation::Span((p, _)) => p,
        };
        // Rough edge 61: `array[N] int y` said only "expected capacity".
        // S16: name the user's own declaration, and the block it is in.
        let before = blanked[..at.min(blanked.len())].trim_end();
        if before.ends_with("array[") {
            let open = before.len() - 1;
            let decl_start = before[..open].rfind("array").unwrap_or(open);
            let rest = &blanked[open + 1..];
            let close = rest.find(']').map(|i| open + 1 + i);
            let decl_end = blanked[decl_start..]
                .find(';')
                .map(|i| decl_start + i)
                .unwrap_or(blanked.len());
            let written = blanked[decl_start..decl_end]
                .split_whitespace()
                .collect::<Vec<_>>();
            let written = written.join(" ");
            // S8: `array[N]` parses now, so what is left is a size that is
            // not an int expression.
            let message = match close.filter(|c| *c < decl_end) {
                Some(close) if data => {
                    let fixed = format!("array[]{}", &blanked[close + 1..decl_end]);
                    let fixed = fixed.split_whitespace().collect::<Vec<_>>().join(" ");
                    format!(
                        "`{written}`: an array's length is an int, `array[N] ...`. help: or \
                         write `{fixed}` to take the length from the data"
                    )
                }
                _ if data => format!(
                    "`{written}`: an array's length is an int, `array[N] ...`. help: or write \
                     `array[] ...` to take the length from the data"
                ),
                _ => format!(
                    "`{written}`: a target's parameters cannot be arrays in this release. help: \
                     declare a vector (`vector[N] name`) or a matrix"
                ),
            };
            return LapError::new(file, Span { line, col }, message);
        }
        // Stan's constrained types are not target types (yet): name the
        // type instead of "expected a type".
        let word: String = blanked[at.min(blanked.len())..]
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        // `simplex[K] x` parses, so this one is inside something else.
        if CONSTRAINED_TYPES.contains(&word.as_str()) && before.ends_with(']') {
            return LapError::new(
                file,
                Span { line, col },
                if data {
                    format!(
                        "`{word}` is for a target's parameters. help: in `data {{ }}` declare \
                         the plain type, `array[] vector[K]` or `array[] matrix[K, K]`"
                    )
                } else {
                    format!(
                        "an array of `{word}`: a target's parameters cannot be arrays in this \
                         release. help: declare each one, `{word}[K] a;` and `{word}[K] b;`"
                    )
                },
            );
        }
        if STAN_ONLY_TYPES.contains(&word.as_str()) {
            return LapError::new(
                file,
                Span { line, col },
                format!(
                    "`{word}` is a Stan type that a target does not have in this release: a \
                     target's types are int, real, vector, matrix and array[] of those, and for \
                     parameters simplex, ordered, positive_ordered and \
                     cholesky_factor_corr. help: declare the unconstrained values and \
                     transform them in the function (with the log Jacobian), or keep this \
                     model in Stan"
                ),
            );
        }
        let e = e.renamed_rules(rule_name);
        let msg = match &e.variant {
            pest::error::ErrorVariant::ParsingError { .. } => dedupe(&e.variant.message()),
            pest::error::ErrorVariant::CustomError { message } => dedupe(message),
        };
        LapError::new(file, Span { line, col }, format!("syntax error: {msg}"))
    })?;
    let decls = pairs.next().expect("decls rule");
    check_names(file, &decls)?;
    Ok(decls
        .into_inner()
        .filter(|p| p.as_rule() != Rule::EOI)
        .map(build_target_decl)
        .collect())
}

/// S13: a target's declaration, with the plain type its value has.
fn build_target_decl(p: Pair<Rule>) -> TargetDecl {
    let sp = span(&p);
    let plain = |ty, name: Pair<Rule>| Decl {
        ty,
        bounds: Bounds::default(),
        name: name.as_str().to_string(),
        init: None,
        adapt: None,
        warmup: None,
        span: sp,
    };
    match p.as_rule() {
        Rule::constrained_decl => {
            let mut it = p.into_inner();
            let word = it.next().expect("type");
            let size = Box::new(build_expr(it.next().expect("size")));
            let name = it.next().expect("name");
            let (ty, constraint) = match word.as_str() {
                "simplex" => (TypeExpr::Vector(Some(size)), Constraint::Simplex),
                "ordered" => (TypeExpr::Vector(Some(size)), Constraint::Ordered),
                "positive_ordered" => (TypeExpr::Vector(Some(size)), Constraint::PositiveOrdered),
                _ => (
                    TypeExpr::Matrix(Some((size.clone(), size))),
                    Constraint::CholeskyFactorCorr,
                ),
            };
            TargetDecl {
                decl: plain(ty, name),
                constraint,
            }
        }
        Rule::affine_decl => {
            let mut it = p.into_inner();
            let ty = it.next().expect("type").into_inner().next().expect("type");
            let name = it.next().expect("name");
            let rule = ty.as_rule();
            let (mut offset, mut multiplier, mut sizes) = (None, None, vec![]);
            for c in ty.into_inner() {
                match c.as_rule() {
                    Rule::affine => {
                        for a in c.into_inner() {
                            let mut it = a.into_inner();
                            let word = it.next().expect("word").as_rule();
                            let e = build_expr(it.next().expect("value"));
                            match word {
                                Rule::kw_offset => offset = Some(e),
                                _ => multiplier = Some(e),
                            }
                        }
                    }
                    Rule::expr => sizes.push(Box::new(build_expr(c))),
                    _ => {}
                }
            }
            let mut sizes = sizes.into_iter();
            let mut size = || sizes.next().expect("size");
            let ty = match rule {
                Rule::affine_real => TypeExpr::Real,
                Rule::affine_vector => TypeExpr::Vector(Some(size())),
                _ => TypeExpr::Matrix(Some((size(), size()))),
            };
            TargetDecl {
                decl: plain(ty, name),
                constraint: Constraint::Affine { offset, multiplier },
            }
        }
        _ => TargetDecl {
            decl: build_decl(p),
            constraint: Constraint::None,
        },
    }
}

/// A kernel's documentation: `// @laplace`, then `// @brief text` and
/// `// @param name text` (one space after `//` or none), or the same in a
/// `/** */` block, before the `kernel` keyword.
pub fn doc_comments(src: &str) -> Docs {
    // The header: comment lines before the `kernel` keyword.
    // A `/** */` block reads as the same lines written with `//`.
    let lines: Vec<&str> = src.lines().collect();
    let lines = laplace::parser::signatures::as_line_comments(&lines);
    let header: Vec<&str> = lines
        .iter()
        .map(|l| l.trim())
        .take_while(|t| !t.starts_with("kernel"))
        .collect();
    // Comments above a `library { }` or a shared function are not the
    // kernel's: only what follows the last line of code counts.
    let code = |t: &&str| !t.is_empty() && !t.starts_with("//");
    let header = match header.iter().rposition(code) {
        Some(last) => &header[last + 1..],
        None => &header[..],
    };
    let is_marker = |t: &str| t.strip_prefix("//").map(str::trim) == Some("@laplace");
    // S4: the doc block is the run of comment lines from `@laplace` to the
    // first bare `//` (prose about the method follows it in every shipped
    // kernel) or the first line that is not a comment, read by the same
    // tag reader as `.laplacelib` docs. Without a marker, only tag lines
    // count, as before 0.7.
    let lines: Vec<String> = match header.iter().position(|t| is_marker(t)) {
        Some(at) => header[at + 1..]
            .iter()
            .take_while(|t| t.starts_with("//") && !t.trim_start_matches('/').trim().is_empty())
            .map(|t| t.to_string())
            .collect(),
        None => header
            .iter()
            .filter(|t| {
                t.strip_prefix("//")
                    .is_some_and(|r| r.trim_start().starts_with('@'))
            })
            .map(|t| t.to_string())
            .collect(),
    };
    let doc = laplace::parser::signatures::doc_from_lines(&lines);
    Docs {
        laplace: header.iter().any(|t| is_marker(t)),
        brief: doc.brief,
        params: doc.params,
    }
}

fn build_kernel(p: Pair<Rule>) -> KernelFile {
    let sp = span(&p);
    let mut it = p.into_inner();
    it.next(); // `kernel` (a `pub` before it is refused in `parse`)
    let name = it.next().expect("name").as_str().to_string();
    let mut k = KernelFile {
        docs: Docs::default(),
        name,
        span: sp,
        tuning: vec![],
        state: vec![],
        init: None,
        functions: vec![],
        step: None,
        sections: vec![],
        has_kernel: true,
        shared: vec![],
        uses_population: false,
        uses_batches: false,
        backend: None,
        backend_option: None,
        imports: vec![],
    };
    for s in it {
        let sec_span = span(&s);
        match s.as_rule() {
            Rule::tuning_block => {
                k.sections.push((Section::Tuning, sec_span));
                k.tuning.extend(s.into_inner().skip(1).map(build_decl));
            }
            Rule::state_block => {
                k.sections.push((Section::State, sec_span));
                k.state.extend(s.into_inner().skip(1).map(build_decl));
            }
            Rule::init_block => {
                k.sections.push((Section::Init, sec_span));
                k.init = Some(build_block(s.into_inner().nth(1).expect("block")));
            }
            Rule::functions_block => {
                k.sections.push((Section::Functions, sec_span));
                k.functions.extend(s.into_inner().skip(1).map(build_fundef));
            }
            Rule::uses_population => k.uses_population = true,
            Rule::uses_batches => k.uses_batches = true,
            Rule::backend_marker => {
                let mut words = s.into_inner();
                let word = words.next().expect("backend word");
                k.backend = Some((word.as_str().to_string(), span(&word)));
                k.backend_option = words.next().map(|w| (w.as_str().to_string(), span(&w)));
            }
            Rule::step_block => {
                k.sections.push((Section::Step, sec_span));
                k.step = Some(build_block(s.into_inner().nth(1).expect("block")));
            }
            r => unreachable!("section {r:?}"),
        }
    }
    k
}

fn build_bounds(p: Pair<Rule>) -> Bounds {
    let mut b = Bounds::default();
    for bound in p.into_inner() {
        let mut it = bound.into_inner();
        let kw = it.next().expect("kw");
        let e = build_expr(it.next().expect("expr"));
        match kw.as_rule() {
            Rule::kw_lower => b.lower = Some(e),
            _ => b.upper = Some(e),
        }
    }
    b
}

/// A sized type plus its bounds.
fn build_sized_type(p: Pair<Rule>) -> (TypeExpr, Bounds) {
    let inner = p.into_inner().next().expect("type");
    let rule = inner.as_rule();
    if rule == Rule::array_type {
        let mut capacity = None;
        let mut elem = None;
        for c in inner.into_inner() {
            match c.as_rule() {
                Rule::capacity | Rule::fixed_size => {
                    let fixed = c.as_rule() == Rule::fixed_size;
                    let e = c.into_inner().next().expect("size expression");
                    capacity = Some(ArraySize {
                        expr: Box::new(build_expr(e)),
                        fixed,
                    });
                }
                Rule::sized_type => elem = Some(c),
                _ => {}
            }
        }
        let (t, b) = build_sized_type(elem.expect("element type"));
        return (TypeExpr::Array(Box::new(t), capacity), b);
    }
    let mut bounds = Bounds::default();
    let mut exprs = vec![];
    let mut tuple = vec![];
    for c in inner.into_inner() {
        match c.as_rule() {
            Rule::bounds => bounds = build_bounds(c),
            Rule::expr => exprs.push(build_expr(c)),
            Rule::sized_type => tuple.push(build_sized_type(c).0),
            _ => {}
        }
    }
    let ty = match rule {
        Rule::int_type => TypeExpr::Int,
        Rule::real_type => TypeExpr::Real,
        Rule::vector_type => TypeExpr::Vector(Some(Box::new(exprs.remove(0)))),
        Rule::matrix_type => {
            let c = exprs.pop().expect("cols");
            let r = exprs.pop().expect("rows");
            TypeExpr::Matrix(Some((Box::new(r), Box::new(c))))
        }
        Rule::tuple_type => TypeExpr::Tuple(tuple),
        r => unreachable!("type {r:?}"),
    };
    (ty, bounds)
}

fn build_fun_type(p: Pair<Rule>) -> TypeExpr {
    let inner = p.into_inner().next().expect("fun type");
    match inner.as_rule() {
        Rule::kw_void => TypeExpr::Void,
        Rule::kw_int => TypeExpr::Int,
        Rule::kw_real => TypeExpr::Real,
        Rule::kw_vector => TypeExpr::Vector(None),
        Rule::kw_matrix => TypeExpr::Matrix(None),
        Rule::fun_array_type => TypeExpr::Array(
            Box::new(build_fun_type(
                inner
                    .into_inner()
                    .find(|c| c.as_rule() == Rule::fun_type)
                    .expect("element type"),
            )),
            None,
        ),
        Rule::fun_tuple_type => TypeExpr::Tuple(
            inner
                .into_inner()
                .filter(|c| c.as_rule() == Rule::fun_type)
                .map(build_fun_type)
                .collect(),
        ),
        r => unreachable!("fun type {r:?}"),
    }
}

fn build_decl(p: Pair<Rule>) -> Decl {
    let sp = span(&p);
    let mut it = p.into_inner();
    let (ty, bounds) = build_sized_type(it.next().expect("type"));
    let name = it.next().expect("name").as_str().to_string();
    let mut init = None;
    let mut adapt = None;
    let mut warmup = None;
    for c in it {
        match c.as_rule() {
            Rule::warmup_tag => warmup = Some(span(&c)),
            Rule::expr => init = Some(build_expr(c)),
            Rule::adapt_tag => {
                let tsp = span(&c);
                let mut t = c.into_inner();
                let name = t.next().expect("tag").as_str().to_string();
                let args = t
                    .map(|a| {
                        let mut ai = a.into_inner();
                        let n = ai.next().expect("arg name").as_str().to_string();
                        (n, build_expr(ai.next().expect("arg value")))
                    })
                    .collect();
                adapt = Some(AdaptTag {
                    name,
                    args,
                    span: tsp,
                });
            }
            _ => {}
        }
    }
    Decl {
        ty,
        bounds,
        name,
        init,
        adapt,
        warmup,
        span: sp,
    }
}

fn build_fundef(p: Pair<Rule>) -> FunDef {
    let sp = span(&p);
    let mut it = p.into_inner().peekable();
    let public = it.next_if(|c| c.as_rule() == Rule::kw_pub).is_some();
    let ret = build_fun_type(it.next().expect("ret"));
    let name = it.next().expect("name").as_str().to_string();
    let mut params = vec![];
    let mut body = None;
    for c in it {
        match c.as_rule() {
            Rule::param => {
                let mut pi = c.into_inner();
                let t = build_fun_type(pi.next().expect("type"));
                params.push((t, pi.next().expect("name").as_str().to_string()));
            }
            Rule::block => body = Some(build_block(c)),
            _ => {}
        }
    }
    FunDef {
        ret,
        name,
        params,
        body: body.expect("body"),
        span: sp,
        origin: None,
        public,
    }
}

fn build_block(p: Pair<Rule>) -> Block {
    let sp = span(&p);
    Block {
        stmts: p.into_inner().map(build_stmt).collect(),
        span: sp,
    }
}

fn build_stmt(p: Pair<Rule>) -> Stmt {
    let inner = p.into_inner().next().expect("stmt");
    let sp = span(&inner);
    match inner.as_rule() {
        Rule::decl => Stmt::Decl(build_decl(inner)),
        Rule::block => Stmt::Block(build_block(inner)),
        Rule::expr_stmt => Stmt::Expr(build_expr(inner.into_inner().next().expect("expr"))),
        Rule::return_stmt => Stmt::Return(
            inner
                .into_inner()
                .find(|c| c.as_rule() == Rule::expr)
                .map(build_expr),
            sp,
        ),
        Rule::break_stmt => Stmt::Break(sp),
        Rule::continue_stmt => Stmt::Continue(sp),
        Rule::assign => {
            let mut it = inner.into_inner();
            let lv = it.next().expect("lvalue");
            let lsp = span(&lv);
            let mut li = lv.into_inner();
            let name = li.next().expect("name").as_str().to_string();
            let (index, slice) = match li.next() {
                Some(ix) => match build_index(ix) {
                    Ok(index) => (index, None),
                    Err(slice) => (vec![], Some(slice)),
                },
                None => (vec![], None),
            };
            let op = match it.next().expect("op").as_str() {
                "+=" => AssignOp::Add,
                "-=" => AssignOp::Sub,
                "*=" => AssignOp::Mul,
                "/=" => AssignOp::Div,
                _ => AssignOp::Set,
            };
            Stmt::Assign {
                target: LValue {
                    name,
                    index,
                    slice,
                    span: lsp,
                },
                op,
                value: build_expr(it.next().expect("value")),
                span: sp,
            }
        }
        Rule::destructure => {
            let mut targets = vec![];
            let mut value = None;
            for c in inner.into_inner() {
                match c.as_rule() {
                    Rule::dtarget => {
                        let tsp = span(&c);
                        let mut ti = c.into_inner();
                        let first = ti.next().expect("target");
                        if first.as_rule() == Rule::sized_type {
                            let (t, _) = build_sized_type(first);
                            let n = ti.next().expect("name").as_str().to_string();
                            targets.push(DestructTarget::Declare(t, n, tsp));
                        } else {
                            targets.push(DestructTarget::Existing(first.as_str().to_string(), tsp));
                        }
                    }
                    Rule::expr => value = Some(build_expr(c)),
                    _ => {}
                }
            }
            Stmt::Destructure {
                targets,
                value: value.expect("value"),
                span: sp,
            }
        }
        Rule::if_stmt => {
            let mut cond = None;
            let mut branches = vec![];
            for c in inner.into_inner() {
                match c.as_rule() {
                    Rule::expr => cond = Some(build_expr(c)),
                    Rule::stmt => branches.push(Box::new(build_stmt(c))),
                    _ => {}
                }
            }
            let mut b = branches.into_iter();
            Stmt::If {
                cond: cond.expect("cond"),
                then: b.next().expect("then"),
                els: b.next(),
                span: sp,
            }
        }
        Rule::for_stmt => {
            let mut var = String::new();
            let mut ex = vec![];
            let mut body = None;
            for c in inner.into_inner() {
                match c.as_rule() {
                    Rule::ident => var = c.as_str().to_string(),
                    Rule::expr => ex.push(build_expr(c)),
                    Rule::stmt => body = Some(Box::new(build_stmt(c))),
                    _ => {}
                }
            }
            let hi = ex.pop().expect("hi");
            let lo = ex.pop().expect("lo");
            Stmt::For {
                var,
                lo,
                hi,
                body: body.expect("body"),
                span: sp,
            }
        }
        Rule::while_stmt => {
            let mut cond = None;
            let mut body = None;
            for c in inner.into_inner() {
                match c.as_rule() {
                    Rule::expr => cond = Some(build_expr(c)),
                    Rule::stmt => body = Some(Box::new(build_stmt(c))),
                    _ => {}
                }
            }
            Stmt::While {
                cond: cond.expect("cond"),
                body: body.expect("body"),
                span: sp,
            }
        }
        r => unreachable!("stmt {r:?}"),
    }
}

fn pratt() -> PrattParser<Rule> {
    // Lowest to highest, as in Stan. `%/%` and `\` (S6) join `*`; `.*`
    // and `./` stay there too (Stan's manual puts them a level tighter),
    // so that no expression that parsed before 0.7 changes meaning.
    PrattParser::new()
        .op(Op::infix(Rule::cond_op, Assoc::Right))
        .op(Op::infix(Rule::or, Assoc::Left))
        .op(Op::infix(Rule::and, Assoc::Left))
        .op(Op::infix(Rule::eq, Assoc::Left) | Op::infix(Rule::ne, Assoc::Left))
        .op(Op::infix(Rule::lt, Assoc::Left)
            | Op::infix(Rule::le, Assoc::Left)
            | Op::infix(Rule::gt, Assoc::Left)
            | Op::infix(Rule::ge, Assoc::Left))
        .op(Op::infix(Rule::add, Assoc::Left) | Op::infix(Rule::sub, Assoc::Left))
        .op(Op::infix(Rule::mul, Assoc::Left)
            | Op::infix(Rule::div, Assoc::Left)
            | Op::infix(Rule::modulo, Assoc::Left)
            | Op::infix(Rule::intdiv, Assoc::Left)
            | Op::infix(Rule::ldiv, Assoc::Left)
            | Op::infix(Rule::elmul, Assoc::Left)
            | Op::infix(Rule::eldiv, Assoc::Left))
        .op(Op::prefix(Rule::neg) | Op::prefix(Rule::not))
        .op(Op::infix(Rule::pow, Assoc::Right) | Op::infix(Rule::elpow, Assoc::Right))
        .op(Op::postfix(Rule::index) | Op::postfix(Rule::tuple_idx) | Op::postfix(Rule::transpose))
}

fn binop(r: Rule) -> BinOp {
    match r {
        Rule::or => BinOp::Or,
        Rule::and => BinOp::And,
        Rule::eq => BinOp::Eq,
        Rule::ne => BinOp::Ne,
        Rule::lt => BinOp::Lt,
        Rule::le => BinOp::Le,
        Rule::gt => BinOp::Gt,
        Rule::ge => BinOp::Ge,
        Rule::add => BinOp::Add,
        Rule::sub => BinOp::Sub,
        Rule::mul => BinOp::Mul,
        Rule::div => BinOp::Div,
        Rule::modulo => BinOp::Mod,
        Rule::elmul => BinOp::ElMul,
        Rule::eldiv => BinOp::ElDiv,
        Rule::pow => BinOp::Pow,
        Rule::intdiv => BinOp::IntDiv,
        Rule::elpow => BinOp::ElPow,
        Rule::ldiv => BinOp::LDiv,
        r => unreachable!("op {r:?}"),
    }
}

/// `expr` / `arith_expr`: a flat `operand (op operand)*` list. Each operand
/// is flattened to `prefix* primary postfix*` so the Pratt parser sees
/// prefix operators and binds `^` tighter than unary minus (`-x^2` is
/// `-(x^2)`, as in Stan).
fn build_expr(p: Pair<Rule>) -> Expr {
    let mut flat: Vec<Pair<Rule>> = vec![];
    for c in p.into_inner() {
        if c.as_rule() == Rule::operand {
            flat.extend(c.into_inner());
        } else {
            flat.push(c);
        }
    }
    pratt()
        .map_primary(build_primary)
        .map_prefix(|op, rhs| {
            let sp = span(&op);
            let o = if op.as_rule() == Rule::neg {
                UnOp::Neg
            } else {
                UnOp::Not
            };
            Expr {
                kind: ExprKind::Unary(o, Box::new(rhs)),
                span: sp,
            }
        })
        .map_postfix(|lhs, op| {
            let sp = lhs.span;
            match op.as_rule() {
                Rule::index => Expr {
                    kind: match build_index(op) {
                        Ok(idx) => ExprKind::Index(Box::new(lhs), idx),
                        Err(slice) => ExprKind::Slice(Box::new(lhs), slice),
                    },
                    span: sp,
                },
                Rule::transpose => Expr {
                    kind: ExprKind::Unary(UnOp::Transpose, Box::new(lhs)),
                    span: span(&op),
                },
                _ => Expr {
                    kind: ExprKind::TupleIndex(
                        Box::new(lhs),
                        op.as_str()[1..].parse().expect("digits"),
                    ),
                    span: sp,
                },
            }
        })
        .map_infix(|lhs, op, rhs| {
            let sp = lhs.span;
            if op.as_rule() == Rule::cond_op {
                // At the `?`, so that each conditional has its own span
                // (`Checked::real_conds`).
                let qsp = span(&op);
                let then = build_expr(op.into_inner().next().expect("middle"));
                return Expr {
                    kind: ExprKind::Cond(Box::new(lhs), Box::new(then), Box::new(rhs)),
                    span: qsp,
                };
            }
            Expr {
                kind: ExprKind::Binary(binop(op.as_rule()), Box::new(lhs), Box::new(rhs)),
                span: sp,
            }
        })
        .parse(flat.into_iter())
}

/// The positions in `[ ... ]`: `Ok` when every one is a plain index,
/// `Err` (S7) when one is a range.
fn build_index(p: Pair<Rule>) -> Result<Vec<Expr>, Vec<Idx>> {
    let mut idx = vec![];
    let mut ranged = false;
    for c in p.into_inner() {
        if c.as_rule() == Rule::range_idx {
            ranged = true;
            let (mut lo, mut hi) = (None, None);
            for b in c.into_inner() {
                let rule = b.as_rule();
                let e = build_expr(b.into_inner().next().expect("bound"));
                match rule {
                    Rule::range_lo => lo = Some(e),
                    _ => hi = Some(e),
                }
            }
            idx.push(Idx::Range(lo, hi));
        } else {
            idx.push(Idx::At(build_expr(c)));
        }
    }
    if ranged {
        return Err(idx);
    }
    Ok(idx
        .into_iter()
        .map(|i| match i {
            Idx::At(e) => e,
            Idx::Range(..) => unreachable!(),
        })
        .collect())
}

fn build_primary(p: Pair<Rule>) -> Expr {
    let sp = span(&p);
    match p.as_rule() {
        Rule::int_lit => Expr {
            kind: ExprKind::Int(p.as_str().parse().expect("int")),
            span: sp,
        },
        Rule::string_lit => Expr {
            kind: ExprKind::Str(
                p.into_inner()
                    .next()
                    .map_or(String::new(), |b| b.as_str().to_string()),
            ),
            span: sp,
        },
        Rule::real_lit => Expr {
            kind: ExprKind::Real(p.as_str().parse().expect("real")),
            span: sp,
        },
        Rule::ident => Expr {
            kind: ExprKind::Var(p.as_str().to_string()),
            span: sp,
        },
        Rule::call => {
            let mut it = p.into_inner();
            let name = it.next().expect("name").as_str().to_string();
            let mut args = vec![];
            let mut conditional = false;
            if let Some(a) = it.next() {
                for c in a.into_inner() {
                    match c.as_rule() {
                        Rule::cond_bar => conditional = true,
                        _ => args.push(build_expr(c)),
                    }
                }
            }
            Expr {
                kind: ExprKind::Call {
                    name,
                    args,
                    conditional,
                },
                span: sp,
            }
        }
        Rule::tuple_lit => Expr {
            kind: ExprKind::Tuple(p.into_inner().map(build_expr).collect()),
            span: sp,
        },
        Rule::expr => build_expr(p),
        r => unreachable!("primary {r:?}"),
    }
}
