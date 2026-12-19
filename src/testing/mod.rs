//! `laplace test`: run a library's `tests/*.laplacetest` files.
//!
//! All of a package's tests compile into **one** ordinary laplace program
//! that imports the package, so the normal compiler does everything it does
//! for a model: imports, privacy, mangling, provenance. Each test becomes a
//! `{ ... }` scope in `transformed data`, between `LAPLACE_TEST BEGIN <id>`
//! and `LAPLACE_TEST END <id>` lines; each assertion call gets its call-site
//! id appended. The backend (only CmdStan today, behind [`TestBackend`])
//! runs the program once, and [`report::interpret`] turns its output back
//! into per-test results. The line protocol and the assertion semantics
//! (see [`assertions`]) are backend-neutral.
//!
//! The program is written to `build/tests/<pkg>.stan` in the package, where
//! it can be opened when a test fails. What CmdStan builds from it goes to
//! a cache outside the package (`~/.laplace/cache/tests/`), because a
//! package's checksum covers every file in its directory.

pub mod assertions;
pub mod cmdstan;
pub mod report;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use thiserror::Error;

use crate::codegen::rename::find_qualified_calls;
use crate::codegen::{CodegenOptions, GeneratedStan, InstalledPackage};
use crate::parser::brace_match::{is_ident_char, CodeMask};
use crate::parser::laplacetest::{self, TestFile, LAPLACETEST_EXTENSION};
use crate::parser::origin::line_col;
use assertions::AssertionKind;

/// The directory, inside a package, that holds its test files.
pub const TESTS_DIR: &str = "tests";

#[derive(Debug, Error)]
pub enum TestError {
    /// A problem in a test file, with its location.
    #[error("{message}\n  --> {file}:{line}:{column}{}", help.as_ref().map(|h| format!("\n  help: {h}")).unwrap_or_default())]
    At {
        file: String,
        line: usize,
        column: usize,
        message: String,
        help: Option<String>,
    },

    #[error("{0}")]
    Message(String),

    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[error(transparent)]
    Manifest(#[from] crate::manifest::ManifestError),

    #[error(transparent)]
    Package(#[from] Box<crate::package::PackageError>),

    #[error(transparent)]
    Lockfile(#[from] crate::resolve::lockfile::LockfileError),

    #[error(transparent)]
    Resolve(#[from] Box<crate::resolve::ResolveError>),

    #[error("the test program does not compile:\n{0}")]
    Compile(#[from] Box<crate::pipeline::PipelineError>),
}

/// One test file, read and parsed.
#[derive(Debug, Clone)]
pub struct TestSource {
    /// Relative to the package, with `/` separators: `tests/basic.laplacetest`.
    pub file: String,
    pub text: String,
    pub parsed: TestFile,
}

/// One test, as the report names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestInfo {
    pub id: usize,
    pub name: String,
    pub file: String,
    /// Line of the `test` keyword.
    pub line: usize,
}

/// One assertion call site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssertionSite {
    pub id: usize,
    /// The [`TestInfo::id`] it belongs to.
    pub test: usize,
    pub kind: AssertionKind,
    pub file: String,
    pub line: usize,
    pub column: usize,
}

/// Where a test body sits in the program, to map a program line (from a
/// Stan exception) back to the test file.
#[derive(Debug, Clone, PartialEq, Eq)]
struct BodyLines {
    test: usize,
    /// 1-based program line of the body's opening `{`.
    program_line: usize,
    /// 1-based line of the same `{` in the test file.
    source_line: usize,
    /// Number of lines the body spans after the `{` line.
    extra_lines: usize,
    file: String,
}

/// The compiled test program and everything needed to read its output.
#[derive(Debug, Clone)]
pub struct TestProgram {
    pub package: String,
    pub version: String,
    /// The program as written to `build/tests/<pkg>.stan`.
    pub generated: GeneratedStan,
    /// The tests in the program (after `--filter`), in run order.
    pub tests: Vec<TestInfo>,
    pub assertions: Vec<AssertionSite>,
    /// How many tests the package has in all, before `--filter`.
    pub total_tests: usize,
    bodies: Vec<BodyLines>,
}

impl TestProgram {
    /// The test file and line a 1-based program line came from, if it lies
    /// inside a test body.
    pub fn locate(&self, program_line: usize) -> Option<(usize, String, usize)> {
        self.bodies.iter().find_map(|b| {
            (program_line >= b.program_line && program_line <= b.program_line + b.extra_lines).then(
                || {
                    (
                        b.test,
                        b.file.clone(),
                        b.source_line + (program_line - b.program_line),
                    )
                },
            )
        })
    }

    /// For a compiler error that names a program line inside a test body:
    /// `tests/x.laplacetest:2 (in test "name")`.
    pub fn locate_error(&self, compiler_output: &str) -> Option<String> {
        let at = compiler_output.find("', line ")? + "', line ".len();
        let line: usize = compiler_output[at..]
            .split(|c: char| !c.is_ascii_digit())
            .next()?
            .parse()
            .ok()?;
        let (test, file, source_line) = self.locate(line)?;
        let name = &self.test(test)?.name;
        Some(format!("{file}:{source_line} (in test \"{name}\")"))
    }

    pub fn assertion(&self, id: usize) -> Option<&AssertionSite> {
        self.assertions.iter().find(|a| a.id == id)
    }

    pub fn test(&self, id: usize) -> Option<&TestInfo> {
        self.tests.iter().find(|t| t.id == id)
    }
}

/// Which public functions no test calls. Lexical: a function counts as
/// covered when `<pkg>::<name>(` appears in any test body; it says nothing
/// about how well it is tested.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Coverage {
    /// Every public function, sorted.
    pub public: Vec<String>,
    /// Those no test calls, sorted.
    pub uncovered: Vec<String>,
    /// Public `_lp` functions, sorted: Stan allows them only in `model`
    /// and `transformed parameters`, and a test runs in `transformed
    /// data`, so no test can call one. They are left out of `public` and
    /// `uncovered` rather than making `--require-coverage` (and so the
    /// registry) impossible to satisfy (rough edge 40).
    pub untestable: Vec<String>,
}

/// Whether Stan allows calling `name` only where `target` is in scope.
pub fn is_lp_function(name: &str) -> bool {
    name.ends_with("_lp")
}

/// Read every `tests/*.laplacetest` file of the package in `package_dir`,
/// sorted by file name.
pub fn discover(package_dir: &Path) -> Result<Vec<TestSource>, TestError> {
    let dir = package_dir.join(TESTS_DIR);
    let mut paths: Vec<PathBuf> = match fs::read_dir(&dir) {
        Ok(entries) => entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file() && p.extension().and_then(|e| e.to_str()) == Some(LAPLACETEST_EXTENSION)
            })
            .collect(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => return Err(e.into()),
    };
    paths.sort();

    let mut sources = Vec::with_capacity(paths.len());
    for path in paths {
        let text = fs::read_to_string(&path)?;
        let file = format!(
            "{TESTS_DIR}/{}",
            path.file_name().unwrap().to_string_lossy()
        );
        let parsed =
            laplacetest::parse(&text).map_err(|e| at(&file, &text, e.offset, e.message, e.help))?;
        sources.push(TestSource { file, text, parsed });
    }
    Ok(sources)
}

fn at(
    file: &str,
    text: &str,
    offset: usize,
    message: impl Into<String>,
    help: Option<String>,
) -> TestError {
    let (line, column) = line_col(text, offset);
    TestError::At {
        file: file.to_string(),
        line,
        column,
        message: message.into(),
        help,
    }
}

/// What [`build_program`] needs to know about the package and the world.
pub struct ProgramInputs<'a> {
    /// The package under test, loaded from its own directory.
    pub package: &'a InstalledPackage,
    /// Its `[dependencies]` names, from its manifest: what a test file may
    /// import.
    pub declared_dependencies: &'a [String],
    /// Every other package the program needs (the package's dependencies
    /// and the tests' imports, transitively), already loaded.
    pub dependencies: &'a [InstalledPackage],
    pub sources: &'a [TestSource],
    /// Only tests whose name contains this.
    pub filter: Option<&'a str>,
}

/// The packages a test program needs besides the package under test: the
/// package's own imports and every test file's imports.
pub fn needed_dependencies(package: &InstalledPackage, sources: &[TestSource]) -> Vec<String> {
    let mut names: BTreeSet<String> = package.dependencies.iter().cloned().collect();
    for source in sources {
        for import in &source.parsed.imports {
            if import.name != package.name {
                names.insert(import.name.clone());
            }
        }
    }
    names.into_iter().collect()
}

/// A test file may import only the package's own dependencies (and the
/// package itself, which is always in scope).
fn check_imports(
    package: &str,
    declared_dependencies: &[String],
    sources: &[TestSource],
) -> Result<(), TestError> {
    for source in sources {
        for import in &source.parsed.imports {
            if import.name != package && !declared_dependencies.contains(&import.name) {
                let offset = source
                    .text
                    .find(&format!("import {}", import.name))
                    .unwrap_or(0);
                return Err(at(
                    &source.file,
                    &source.text,
                    offset,
                    format!(
                        "a test may import only `{package}`'s own dependencies, and `{}` is not \
                         one",
                        import.name
                    ),
                    Some(format!(
                        "add `{}` to [dependencies] in `{package}`'s laplace.toml",
                        import.name
                    )),
                ));
            }
        }
    }
    Ok(())
}

/// Check the test files and build the one program that runs them all.
pub fn build_program(inputs: ProgramInputs<'_>) -> Result<(TestProgram, Coverage), TestError> {
    let package = inputs.package;
    let by_name: BTreeMap<&str, &InstalledPackage> = std::iter::once(package)
        .chain(inputs.dependencies)
        .map(|p| (p.name.as_str(), p))
        .collect();

    // -- check every file, whatever the filter ---------------------------
    check_imports(&package.name, inputs.declared_dependencies, inputs.sources)?;
    let mut seen_names: BTreeMap<&str, (&str, usize)> = BTreeMap::new();
    let mut called: BTreeSet<String> = BTreeSet::new();
    for source in inputs.sources {
        let (file, text) = (&source.file, &source.text);
        if let Err(e) = crate::parser::identifiers::check_identifiers(text) {
            return Err(at(file, text, e.offset, e.to_string(), Some(e.help())));
        }
        if let Err(e) = crate::parser::directives::check_directives(text) {
            return Err(at(file, text, e.offset, e.to_string(), Some(e.help())));
        }
        // Rough edge 39: `@expand odd::set(x);` in a test body used to be
        // read as a call to a function `set`.
        let mask = crate::parser::brace_match::CodeMask::new(text);
        let in_block_comment = |at: usize| {
            text[..at]
                .rfind("/*")
                .is_some_and(|open| !text[open..at].contains("*/"))
        };
        for word in ["@expand", "@use"] {
            let found = text
                .match_indices(word)
                .map(|(at, _)| at)
                .find(|&at| mask.is_real(at) && !in_block_comment(at));
            if let Some(offset) = found {
                return Err(at(
                    file,
                    text,
                    offset,
                    crate::parser::laplacetest::NO_TEMPLATES_YET.to_string(),
                    Some(crate::parser::laplacetest::NO_TEMPLATES_HELP.to_string()),
                ));
            }
        }
        for test in &source.parsed.tests {
            let (line, _) = line_col(text, test.offset);
            if let Some((other_file, other_line)) = seen_names.insert(&test.name, (file, line)) {
                return Err(at(
                    file,
                    text,
                    test.offset,
                    format!("a second test named \"{}\"", test.name),
                    Some(format!(
                        "test names are unique within a package; the first is at \
                         {other_file}:{other_line}"
                    )),
                ));
            }
        }
        let imported: Vec<&str> = source
            .parsed
            .imports
            .iter()
            .map(|i| i.name.as_str())
            .collect();
        for call in find_qualified_calls(text) {
            let target =
                if call.package == package.name || imported.contains(&call.package.as_str()) {
                    by_name.get(call.package.as_str())
                } else {
                    None
                };
            let Some(target) = target else {
                return Err(at(
                    file,
                    text,
                    call.range.start,
                    format!(
                        "`{}::{}`: `{}` is not imported by this test file",
                        call.package, call.func, call.package
                    ),
                    Some(format!(
                        "a test calls `{}` itself, and packages its own `library {{ }} block` \
                         imports",
                        package.name
                    )),
                ));
            };
            if !target.exported.contains(&call.func) {
                let defined = target.signatures.iter().any(|s| s.name == call.func);
                return Err(at(
                    file,
                    text,
                    call.range.start,
                    if defined {
                        format!(
                            "`{}::{}` is private to `{}`",
                            call.package, call.func, call.package
                        )
                    } else {
                        format!("`{}` has no function `{}`", call.package, call.func)
                    },
                    defined.then(|| {
                        "tests call a package through its public API, as a consumer would; \
                         test a private function through the public ones that use it"
                            .to_string()
                    }),
                ));
            }
            if is_lp_function(&call.func) {
                return Err(at(
                    file,
                    text,
                    call.range.start,
                    format!(
                        "`{}::{}` cannot be called from a test",
                        call.package, call.func
                    ),
                    Some(
                        "a test runs in `transformed data`, and Stan allows `_lp` functions \
                         only in `model` and `transformed parameters`; test the functions it \
                         calls instead -- `_lp` functions are not counted for coverage"
                            .to_string(),
                    ),
                ));
            }
            if call.package == package.name {
                called.insert(call.func.clone());
            }
        }
    }

    // -- coverage ---------------------------------------------------------
    let (untestable, public): (BTreeSet<String>, BTreeSet<String>) = package
        .signatures
        .iter()
        .map(|s| s.name.clone())
        .filter(|name| package.exported.contains(name))
        .partition(|name| is_lp_function(name));
    let coverage = Coverage {
        uncovered: public
            .iter()
            .filter(|n| !called.contains(*n))
            .cloned()
            .collect(),
        public: public.into_iter().collect(),
        untestable: untestable.into_iter().collect(),
    };

    // -- the program ------------------------------------------------------
    let total_tests = inputs.sources.iter().map(|s| s.parsed.tests.len()).sum();
    let mut imports: BTreeSet<&str> = BTreeSet::new();
    for source in inputs.sources {
        imports.extend(source.parsed.imports.iter().map(|i| i.name.as_str()));
    }
    imports.remove(package.name.as_str());

    let mut program = format!(
        "// The tests of `{}` {}, generated by `laplace test` from tests/*.laplacetest.\n\
         // Edit the test files, not this one. Each test is one `{{ }}` scope below,\n\
         // between its `LAPLACE_TEST BEGIN` and `END` lines.\n\
         library {{\n  import {}\n",
        package.name, package.version, package.name
    );
    for name in &imports {
        program.push_str(&format!("  import {name}\n"));
    }
    program.push_str("}\n\nfunctions {\n");
    program.push_str(&assertions::stan_definitions());
    program.push_str("}\n\ntransformed data {\n");

    let mut tests = Vec::new();
    let mut sites = Vec::new();
    let mut markers = Vec::new();
    for source in inputs.sources {
        for case in &source.parsed.tests {
            if inputs.filter.is_some_and(|f| !case.name.contains(f)) {
                continue;
            }
            let id = tests.len() + 1;
            let (line, _) = line_col(&source.text, case.offset);
            let (brace_line, _) = line_col(&source.text, case.body.start - 1);
            let body = rewrite_body(source, case.body.clone(), id, &mut sites);
            let marker = format!(
                "  // test {id}: \"{}\" -- {}:{line}\n",
                case.name, source.file
            );
            program.push_str(&marker);
            program.push_str(&format!("  print(\"LAPLACE_TEST BEGIN {id}\");\n"));
            program.push_str(&format!("  {{{body}}}\n"));
            program.push_str(&format!("  print(\"LAPLACE_TEST END {id}\");\n"));
            markers.push((
                id,
                marker,
                brace_line,
                body.matches('\n').count(),
                source.file.clone(),
            ));
            tests.push(TestInfo {
                id,
                name: case.name.clone(),
                file: source.file.clone(),
                line,
            });
        }
    }
    program.push_str("}\n");

    let mut installed = vec![package.clone()];
    installed.extend(inputs.dependencies.iter().cloned());
    let generated = crate::pipeline::compile(crate::pipeline::CompileRequest {
        source: &program,
        source_name: format!("{} test program", package.name),
        installed: &installed,
        options: CodegenOptions::inline(),
    })
    .map_err(Box::new)?;

    // Where each body landed: the line after its marker's BEGIN print.
    let lines: Vec<&str> = generated.source.lines().collect();
    let mut bodies = Vec::new();
    for (id, marker, brace_line, extra_lines, file) in markers {
        let marker_line = lines
            .iter()
            .position(|l| *l == marker.trim_end_matches('\n'))
            .expect("the compiler keeps comments in transformed data");
        bodies.push(BodyLines {
            test: id,
            program_line: marker_line + 3,
            source_line: brace_line,
            extra_lines,
            file,
        });
    }

    Ok((
        TestProgram {
            package: package.name.clone(),
            version: package.version.clone(),
            generated,
            tests,
            assertions: sites,
            total_tests,
            bodies,
        },
        coverage,
    ))
}

/// A test body ready for the program: every assertion call gets its id
/// appended as a last argument (recorded in `sites`), lines are indented two
/// more spaces, and trailing indentation before the closing brace is
/// dropped. Line breaks are kept exactly, so program lines map back to the
/// test file.
fn rewrite_body(
    source: &TestSource,
    body: std::ops::Range<usize>,
    test: usize,
    sites: &mut Vec<AssertionSite>,
) -> String {
    let text = &source.text;
    let mask = CodeMask::new(text);
    let bytes = text.as_bytes();
    // (offset of the closing paren, id) for every assertion call.
    let mut insertions: Vec<(usize, usize)> = Vec::new();
    let mut i = body.start;
    while i < body.end {
        if !mask.is_real(i) || !is_ident_char(bytes[i]) || (i > 0 && is_ident_char(bytes[i - 1])) {
            i += 1;
            continue;
        }
        let mut end = i;
        while end < body.end && is_ident_char(bytes[end]) {
            end += 1;
        }
        let preceded_by_scope = i >= 2 && &text[i - 2..i] == "::";
        let after = text[end..body.end].trim_start();
        let kind = AssertionKind::from_name(&text[i..end]);
        if let (Some(kind), false, true) = (kind, preceded_by_scope, after.starts_with('(')) {
            let open = end + (text[end..].len() - text[end..].trim_start().len());
            if let Some(close) = matching_paren(text, &mask, open, body.end) {
                let id = sites.len() + 1;
                let (line, column) = line_col(text, i);
                sites.push(AssertionSite {
                    id,
                    test,
                    kind,
                    file: source.file.clone(),
                    line,
                    column,
                });
                insertions.push((close, id));
            }
        }
        i = end;
    }

    let mut out = String::new();
    let mut cursor = body.start;
    for (close, id) in insertions {
        out.push_str(&text[cursor..close]);
        out.push_str(&format!(", {id}"));
        cursor = close;
    }
    out.push_str(&text[cursor..body.end]);

    // A body whose closing brace sits on its own line: that line's
    // indentation is replaced by the program's own, so the `}` lines up.
    let closes_on_own_line = out
        .rfind('\n')
        .is_some_and(|n| out[n + 1..].trim().is_empty());
    if closes_on_own_line {
        let n = out.rfind('\n').unwrap();
        out.truncate(n);
    }
    let mut indented = String::with_capacity(out.len() + 64);
    for (n, line) in out.split('\n').enumerate() {
        if n > 0 {
            indented.push('\n');
            if !line.trim().is_empty() {
                indented.push_str("  ");
            }
        }
        indented.push_str(line);
    }
    if closes_on_own_line {
        indented.push_str("\n  ");
    }
    indented
}

/// The `)` matching the `(` at `open`, before `limit`.
fn matching_paren(text: &str, mask: &CodeMask, open: usize, limit: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut depth = 0i32;
    for (i, &b) in bytes.iter().enumerate().take(limit).skip(open) {
        if !mask.is_real(i) {
            continue;
        }
        match b {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// A package's tests, compiled and ready to hand to a backend.
#[derive(Debug, Clone)]
pub struct Prepared {
    pub program: TestProgram,
    pub coverage: Coverage,
    /// How many `.laplacetest` files there are.
    pub files: usize,
    /// Notes from re-syncing path dependencies.
    pub notes: Vec<crate::resolve::Note>,
}

/// Read, check and compile the tests of the package in `package_dir`.
/// Dependencies come from the package's own `laplace.lock` (written by
/// `laplace add <dep>` run in the package directory), loaded from
/// `cache_root` exactly as `laplace build` loads them.
pub fn prepare(
    package_dir: &Path,
    filter: Option<&str>,
    cache_root: &Path,
) -> Result<Prepared, TestError> {
    let manifest_path = package_dir.join("laplace.toml");
    let manifest = crate::manifest::read_package_manifest(&manifest_path)?;
    if manifest.kind.is_kernels() {
        return Err(TestError::Message(format!(
            "`{}` is a kernel package: its kernels are tested with `laplace sampler test`, not \
             `laplace test`",
            manifest.name
        )));
    }
    let package = crate::package::load_with_manifest(package_dir, &manifest.name, &manifest)
        .map_err(Box::new)?;
    let sources = discover(package_dir)?;
    let declared: Vec<String> = manifest.dependencies.keys().cloned().collect();
    check_imports(&manifest.name, &declared, &sources)?;

    let needed = needed_dependencies(&package, &sources);
    let mut dependencies = Vec::new();
    let mut notes = Vec::new();
    if !needed.is_empty() {
        let lock_path = package_dir.join("laplace.lock");
        let lock = crate::resolve::lockfile::read_lockfile(&lock_path)?;
        for name in &needed {
            if lock.get(name).is_none() {
                return Err(TestError::Message(format!(
                    "testing `{}` needs `{name}`, which is not pinned in {}\n  help: run `laplace \
                     add {name}` (or `laplace install`) in the package directory first",
                    manifest.name,
                    lock_path.display()
                )));
            }
        }
        for locked in lock.closure(&needed) {
            let (dir, note) = crate::resolve::installed_package_dir(&lock_path, cache_root, locked)
                .map_err(Box::new)?;
            notes.extend(note);
            if !dir.is_dir() {
                return Err(TestError::Message(format!(
                    "`{}@{}` is in {} but not installed -- run `laplace install` in the package \
                     directory first",
                    locked.name,
                    locked.version,
                    lock_path.display()
                )));
            }
            dependencies.push(crate::package::load(&dir, &locked.name).map_err(Box::new)?);
        }
    }

    let (program, coverage) = build_program(ProgramInputs {
        package: &package,
        declared_dependencies: &declared,
        dependencies: &dependencies,
        sources: &sources,
        filter,
    })?;
    Ok(Prepared {
        program,
        coverage,
        files: sources.len(),
        notes,
    })
}

/// Where the test program of `package` is written inside its directory.
pub fn program_path(package_dir: &Path, package: &str) -> PathBuf {
    package_dir
        .join("build")
        .join(TESTS_DIR)
        .join(format!("{package}.stan"))
}

/// Write the program to [`program_path`], returning that path.
pub fn write_program(package_dir: &Path, program: &TestProgram) -> Result<PathBuf, TestError> {
    let path = program_path(package_dir, &program.package);
    fs::create_dir_all(path.parent().unwrap())?;
    cmdstan::write_if_changed(&path, &program.generated.source)?;
    Ok(path)
}

/// Run a prepared program on `backend` and read its output.
pub fn run(
    backend: &dyn cmdstan::TestBackend,
    program_file: &Path,
    program: &TestProgram,
) -> Result<report::Report, cmdstan::BackendError> {
    let output = backend.run(program_file)?;
    Ok(report::interpret(program, &output.stdout, &output.stderr))
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) const MANIFEST: &str = "name = \"stats\"\nversion = \"1.0.0\"\n";
    pub(crate) const LIB: &str = "\
/// Twice x.
pub real twice(real x) {
  return 2 * helper(x);
}

real helper(real x) {
  return x;
}

pub vector scale(vector v, real k) {
  return k * v;
}
";
    pub(crate) const TESTS: &str = r#"// Tests for stats.
test "twice doubles" {
  real x = stats::twice(1.5);
  expect_near(x, 3, 1e-12);
  expect_rel_near(stats::twice(1e10), 2e10, 1e-12);
}

test "a one-liner" { expect_true(stats::twice(0) == 0); }
"#;

    pub(crate) fn package(tests: &[(&str, &str)]) -> tempfile::TempDir {
        let tmp = tempfile::tempdir().unwrap();
        fs::write(tmp.path().join("laplace.toml"), MANIFEST).unwrap();
        fs::write(tmp.path().join("stats.laplacelib"), LIB).unwrap();
        fs::create_dir_all(tmp.path().join(TESTS_DIR)).unwrap();
        for (name, text) in tests {
            fs::write(tmp.path().join(TESTS_DIR).join(name), text).unwrap();
        }
        tmp
    }

    fn prepare_err(tests: &[(&str, &str)]) -> String {
        let tmp = package(tests);
        prepare(tmp.path(), None, &tmp.path().join("cache"))
            .unwrap_err()
            .to_string()
    }

    fn prepare_ok(tests: &[(&str, &str)], filter: Option<&str>) -> Prepared {
        let tmp = package(tests);
        prepare(tmp.path(), filter, &tmp.path().join("cache")).unwrap()
    }

    /// The whole program, byte for byte. To update after an intended
    /// change: `LAPLACE_BLESS=1 cargo test --lib testing`, then read the
    /// diff before committing it.
    #[test]
    fn the_program_matches_its_snapshot_and_is_deterministic() {
        let snapshot =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/laplace_test/stats.stan");
        let first = prepare_ok(&[("basic.laplacetest", TESTS)], None);
        let second = prepare_ok(&[("basic.laplacetest", TESTS)], None);
        assert_eq!(
            first.program.generated.source,
            second.program.generated.source
        );
        if std::env::var_os("LAPLACE_BLESS").is_some() {
            fs::create_dir_all(snapshot.parent().unwrap()).unwrap();
            fs::write(&snapshot, &first.program.generated.source).unwrap();
        }
        assert_eq!(
            first.program.generated.source,
            fs::read_to_string(&snapshot).unwrap()
        );
    }

    #[test]
    fn each_assertion_gets_its_site_id_and_a_location() {
        let p = prepare_ok(&[("basic.laplacetest", TESTS)], None).program;
        let source = &p.generated.source;
        assert!(
            source.contains("    expect_near(x, 3, 1e-12, 1);\n"),
            "{source}"
        );
        assert!(source.contains("expect_rel_near(stats__twice(1e10), 2e10, 1e-12, 2);"));
        assert!(source.contains("  { expect_true(stats__twice(0) == 0, 3); }\n"));
        let site = |id| p.assertion(id).unwrap();
        assert_eq!((site(1).line, site(1).column, site(1).test), (4, 3, 1));
        assert_eq!(site(2).kind, AssertionKind::RelNear);
        assert_eq!((site(3).line, site(3).column, site(3).test), (8, 22, 2));
        assert_eq!(
            p.tests,
            vec![
                TestInfo {
                    id: 1,
                    name: "twice doubles".into(),
                    file: "tests/basic.laplacetest".into(),
                    line: 2
                },
                TestInfo {
                    id: 2,
                    name: "a one-liner".into(),
                    file: "tests/basic.laplacetest".into(),
                    line: 8
                },
            ]
        );
    }

    #[test]
    fn program_lines_map_back_to_the_test_file() {
        let p = prepare_ok(&[("basic.laplacetest", TESTS)], None).program;
        let lines: Vec<&str> = p.generated.source.lines().collect();
        let at = |needle: &str| lines.iter().position(|l| l.contains(needle)).unwrap() + 1;
        let x = at("real x = stats__twice(1.5);");
        assert_eq!(p.locate(x), Some((1, "tests/basic.laplacetest".into(), 3)));
        assert_eq!(
            p.locate(at("expect_true(stats")),
            Some((2, "tests/basic.laplacetest".into(), 8))
        );
        assert_eq!(p.locate(at("real stats__helper")), None);
        let stanc = format!("Semantic error in '/x/stats.stan', line {x}, column 2");
        assert_eq!(
            p.locate_error(&stanc).as_deref(),
            Some("tests/basic.laplacetest:3 (in test \"twice doubles\")")
        );
    }

    #[test]
    fn a_filter_keeps_matching_tests_and_counts_the_rest() {
        let p = prepare_ok(&[("basic.laplacetest", TESTS)], Some("one-liner")).program;
        assert_eq!(p.tests.len(), 1);
        assert_eq!(p.tests[0].name, "a one-liner");
        assert_eq!(p.tests[0].id, 1);
        assert_eq!(p.total_tests, 2);
        assert!(!p.generated.source.contains("twice(1.5)"));
    }

    #[test]
    fn coverage_counts_only_real_calls_to_public_functions() {
        let tests = "test \"t\" {\n  // stats::scale(v, 2) is in a comment\n  \
                     expect_near(stats::twice(1), 2, 0);\n}\n";
        let prepared = prepare_ok(&[("a.laplacetest", tests)], None);
        assert_eq!(prepared.coverage.public, vec!["scale", "twice"]);
        assert_eq!(prepared.coverage.uncovered, vec!["scale"]);
        // Coverage looks at every test, whatever the filter.
        let filtered = prepare_ok(&[("a.laplacetest", tests)], Some("nothing"));
        assert_eq!(filtered.coverage.uncovered, vec!["scale"]);
    }

    #[test]
    fn public_lp_functions_are_not_counted_and_cannot_be_called() {
        // Rough edge 40: tests run in `transformed data`, where Stan
        // refuses `_lp` functions, so one blocked `--require-coverage`.
        let tmp = package(&[(
            "a.laplacetest",
            "test \"t\" {\n  expect_near(stats::twice(1), 2, 0);\n  \
             expect_true(size(stats::scale([1]', 2)) == 1);\n}\n",
        )]);
        fs::write(
            tmp.path().join("lp.laplacelib"),
            "pub real shrink_lp(real x) {\n  target += -x;\n  return x;\n}\n",
        )
        .unwrap();
        let prepared = prepare(tmp.path(), None, &tmp.path().join("cache")).unwrap();
        assert_eq!(prepared.coverage.untestable, vec!["shrink_lp"]);
        assert_eq!(prepared.coverage.public, vec!["scale", "twice"]);
        assert!(prepared.coverage.uncovered.is_empty());

        fs::write(
            tmp.path().join(TESTS_DIR).join("b.laplacetest"),
            "test \"u\" {\n  real y = stats::shrink_lp(1);\n}\n",
        )
        .unwrap();
        let err = prepare(tmp.path(), None, &tmp.path().join("cache"))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("`stats::shrink_lp` cannot be called from a test"),
            "{err}"
        );
    }

    #[test]
    fn a_template_or_macro_in_a_test_says_it_is_not_supported_yet() {
        for tests in [
            "test \"t\" {\n  real x = 1;\n  @expand stats::set(x);\n}\n",
            "@use stats::v(a);\ntest \"t\" { }\n",
            "/* @use in a comment is fine */ test \"t\" {\n  // so is @expand\n  @expand stats::set(x);\n}\n",
        ] {
            let err = prepare_err(&[("a.laplacetest", tests)]);
            assert!(
                err.contains("templates and macros cannot be used in a test yet"),
                "{err}"
            );
        }
        let err = prepare_err(&[(
            "a.laplacetest",
            "/* @use */ test \"t\" {\n  // @expand\n  @expand stats::set(x);\n}\n",
        )]);
        assert!(err.contains("tests/a.laplacetest:3:3"), "{err}");
    }

    #[test]
    fn a_package_without_tests_still_prepares() {
        let prepared = prepare_ok(&[], None);
        assert_eq!(prepared.files, 0);
        assert!(prepared.program.tests.is_empty());
        assert_eq!(prepared.coverage.uncovered, vec!["scale", "twice"]);
    }

    #[test]
    fn test_files_are_checked_with_locations() {
        for (tests, expected) in [
            (
                "test \"a\" { }\ntest \"a\" { }\n",
                "a second test named \"a\"\n  --> tests/a.laplacetest:2:1\n  help: test names are \
                 unique within a package; the first is at tests/a.laplacetest:1",
            ),
            (
                "test \"a\" {\n  real x = stats::helper(1);\n}\n",
                "`stats::helper` is private to `stats`\n  --> tests/a.laplacetest:2:12",
            ),
            (
                "test \"a\" {\n  real x = stats::nope(1);\n}\n",
                "`stats` has no function `nope`\n  --> tests/a.laplacetest:2:12",
            ),
            (
                "test \"a\" {\n  real x = dist::f(1);\n}\n",
                "`dist::f`: `dist` is not imported by this test file\n  --> tests/a.laplacetest:2:12",
            ),
            (
                "library {\n  import dist\n}\n",
                "a test may import only `stats`'s own dependencies, and `dist` is not one\n  --> \
                 tests/a.laplacetest:2:3",
            ),
            (
                "test \"a\" {\n  real my__x = 1;\n}\n",
                "--> tests/a.laplacetest:2:8",
            ),
            (
                "test \"a\" {\n  @frobnicate\n}\n",
                "`@frobnicate` is not a laplace construct\n  --> tests/a.laplacetest:2:3",
            ),
            (
                "\n@portable test \"a\" { }\n",
                "unknown test attribute `@portable`\n  --> tests/a.laplacetest:2:1",
            ),
        ] {
            let err = prepare_err(&[("a.laplacetest", tests)]);
            assert!(err.contains(expected), "{tests:?}:\n{err}");
        }
    }

    #[test]
    fn test_names_are_unique_across_files() {
        let err = prepare_err(&[
            ("a.laplacetest", "test \"same\" { }\n"),
            ("b.laplacetest", "\ntest \"same\" { }\n"),
        ]);
        assert!(err.contains("--> tests/b.laplacetest:2:1"), "{err}");
        assert!(
            err.contains("the first is at tests/a.laplacetest:1"),
            "{err}"
        );
    }

    #[test]
    fn a_kernel_package_is_pointed_at_the_sampler_tests() {
        let tmp = tempfile::tempdir().unwrap();
        fs::write(
            tmp.path().join("laplace.toml"),
            "name = \"k\"\nversion = \"1.0.0\"\nkind = \"kernels\"\nlaplace = \">=0.3\"\n",
        )
        .unwrap();
        fs::create_dir_all(tmp.path().join("kernels")).unwrap();
        fs::write(tmp.path().join("kernels/rw.lapkernel"), "kernel rw { }\n").unwrap();
        let err = prepare(tmp.path(), None, tmp.path())
            .unwrap_err()
            .to_string();
        assert!(err.contains("laplace sampler test"), "{err}");
    }

    #[test]
    fn the_report_reads_passes_failures_exceptions_and_skips() {
        let tests = "test \"one\" {\n  expect_near(stats::twice(1), 2, 0);\n}\n\
                     test \"two\" {\n  expect_eq(1, 2);\n  expect_near(stats::scale([1]', 1), \
                     [1]', 0);\n}\n\
                     test \"three\" {\n  real x = stats::twice(1);\n}\n\
                     test \"four\" { expect_true(1); }\n";
        let p = prepare_ok(&[("a.laplacetest", tests)], None).program;
        let lines: Vec<&str> = p.generated.source.lines().collect();
        let x_line = lines.iter().position(|l| l.contains("real x =")).unwrap() + 1;
        let lib_line = lines.iter().position(|l| l.contains("return x;")).unwrap() + 1;
        let stdout = "Chain 1 started\nLAPLACE_TEST BEGIN 1\nLAPLACE_TEST END 1\n\
                      LAPLACE_TEST BEGIN 2\nLAPLACE_TEST FAIL 2 unequal 1 2\n\
                      LAPLACE_TEST FAIL 3 size 1 2\nLAPLACE_TEST END 2\nLAPLACE_TEST BEGIN 3\n";
        let stderr = format!(
            "Exception: Exception: bad (in '/c/stats.stan', line {lib_line}, column 1) (in \
             '/c/stats.stan', line {x_line}, column 2)\n"
        );
        let r = report::interpret(&p, stdout, &stderr);
        use report::Outcome;
        assert_eq!(r.results[0].outcome, Outcome::Passed);
        let Outcome::Failed(failures) = &r.results[1].outcome else {
            panic!("{:?}", r.results[1].outcome)
        };
        assert_eq!(failures.len(), 2);
        assert_eq!(failures[0].location, "tests/a.laplacetest:5:3");
        assert_eq!(failures[0].message, "got 1, expected 2");
        assert_eq!(failures[1].assertion, "expect_near");
        let Outcome::Errored { message, location } = &r.results[2].outcome else {
            panic!("{:?}", r.results[2].outcome)
        };
        assert_eq!(location.as_deref(), Some("tests/a.laplacetest:9"));
        assert_eq!(
            message,
            &format!("bad (raised inside `stats`, build/tests/stats.stan:{lib_line})")
        );
        assert_eq!(r.results[3].outcome, Outcome::NotRun);
        assert!(!r.ok());
        let text = r.render();
        assert!(text.contains("test \"two\" ... FAILED\n"), "{text}");
        assert!(text.contains("  tests/a.laplacetest:5:3: expect_eq: got 1, expected 2\n"));
        assert!(text.contains("test result: FAILED. 1 passed; 1 failed; 1 errored; 1 not run\n"));
    }

    #[test]
    fn a_run_where_no_test_began_says_what_it_printed() {
        let p = prepare_ok(&[("basic.laplacetest", TESTS)], None).program;
        let r = report::interpret(&p, "", "Segmentation fault\n");
        assert!(!r.ok());
        assert_eq!(r.unexplained.as_deref(), Some("Segmentation fault"));
        let all =
            "LAPLACE_TEST BEGIN 1\nLAPLACE_TEST END 1\nLAPLACE_TEST BEGIN 2\nLAPLACE_TEST END 2\n";
        let r = report::interpret(&p, all, "");
        assert!(r.ok());
        assert!(r
            .render()
            .ends_with("test result: ok. 2 passed; 0 failed\n"));
    }
}
