//! Turning a test run's output back into per-test results.
//!
//! The program prints `LAPLACE_TEST BEGIN <id>` before a test,
//! `LAPLACE_TEST FAIL <site> ...` for each failing assertion and
//! `LAPLACE_TEST END <id>` after it. A Stan exception (a `reject`, an
//! out-of-range index, a failed argument check) stops the whole program, so
//! the test it happened in began but never ended, and every later test never
//! began. The exception's message names a program line, which
//! [`super::TestProgram::locate`] maps back to the test file.

use super::assertions::describe_failure;
use super::{TestInfo, TestProgram};

/// One failed assertion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Failure {
    /// `file:line:column` of the assertion call.
    pub location: String,
    pub assertion: &'static str,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    Passed,
    Failed(Vec<Failure>),
    /// The test began but never ended: an exception stopped the program.
    Errored {
        message: String,
        /// `file:line` it happened at, when that is inside a test body.
        location: Option<String>,
    },
    /// An earlier test stopped the program before this one began.
    NotRun,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestResult {
    pub test: TestInfo,
    pub outcome: Outcome,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    pub package: String,
    pub version: String,
    pub results: Vec<TestResult>,
    pub filtered_out: usize,
    /// Output that explains a run that went wrong outside any test (the
    /// program printed nothing at all, say): the last lines of stderr.
    pub unexplained: Option<String>,
}

impl Report {
    fn count(&self, f: impl Fn(&Outcome) -> bool) -> usize {
        self.results.iter().filter(|r| f(&r.outcome)).count()
    }

    pub fn passed(&self) -> usize {
        self.count(|o| matches!(o, Outcome::Passed))
    }

    pub fn ok(&self) -> bool {
        self.unexplained.is_none() && self.passed() == self.results.len()
    }

    /// The cargo-test-style report.
    pub fn render(&self) -> String {
        let n = self.results.len();
        let mut out = format!(
            "\nrunning {n} test{} of {} {}\n",
            if n == 1 { "" } else { "s" },
            self.package,
            self.version
        );
        for r in &self.results {
            let verdict = match r.outcome {
                Outcome::Passed => "ok",
                Outcome::Failed(_) => "FAILED",
                Outcome::Errored { .. } => "ERROR",
                Outcome::NotRun => "not run",
            };
            out.push_str(&format!("test \"{}\" ... {verdict}\n", r.test.name));
        }

        let problems: Vec<&TestResult> = self
            .results
            .iter()
            .filter(|r| matches!(r.outcome, Outcome::Failed(_) | Outcome::Errored { .. }))
            .collect();
        if !problems.is_empty() {
            out.push_str("\nfailures:\n");
            for r in &problems {
                out.push_str(&format!(
                    "\n---- \"{}\" ({}:{}) ----\n",
                    r.test.name, r.test.file, r.test.line
                ));
                match &r.outcome {
                    Outcome::Failed(failures) => {
                        for f in failures {
                            out.push_str(&format!(
                                "  {}: {}: {}\n",
                                f.location, f.assertion, f.message
                            ));
                        }
                    }
                    Outcome::Errored { message, location } => {
                        let at = location
                            .as_deref()
                            .map(|l| format!("{l}: "))
                            .unwrap_or_default();
                        out.push_str(&format!(
                            "  {at}the test stopped with an exception: {message}\n"
                        ));
                    }
                    _ => {}
                }
            }
        }
        let not_run = self.count(|o| matches!(o, Outcome::NotRun));
        if not_run > 0 {
            out.push_str(&format!(
                "\nnote: an exception stops the whole test program, so {not_run} later test{} did \
                 not run -- fix the error, or run the rest with --filter\n",
                if not_run == 1 { "" } else { "s" }
            ));
        }
        if let Some(text) = &self.unexplained {
            out.push_str(&format!(
                "\nthe test program failed outside any test:\n{}\n",
                text.trim_end()
            ));
        }

        let failed = self.count(|o| matches!(o, Outcome::Failed(_)));
        let errored = self.count(|o| matches!(o, Outcome::Errored { .. }));
        let mut tally = format!("{} passed; {failed} failed", self.passed());
        if errored > 0 {
            tally.push_str(&format!("; {errored} errored"));
        }
        if not_run > 0 {
            tally.push_str(&format!("; {not_run} not run"));
        }
        if self.filtered_out > 0 {
            tally.push_str(&format!("; {} filtered out", self.filtered_out));
        }
        out.push_str(&format!(
            "\ntest result: {}. {tally}\n",
            if self.ok() { "ok" } else { "FAILED" }
        ));
        out
    }
}

/// Read a run's output. `stdout` carries the protocol lines; `stderr`
/// carries Stan's exception message, if there was one.
pub fn interpret(program: &TestProgram, stdout: &str, stderr: &str) -> Report {
    let mut began = vec![false; program.tests.len() + 1];
    let mut ended = vec![false; program.tests.len() + 1];
    let mut failures: Vec<Vec<Failure>> = vec![Vec::new(); program.tests.len() + 1];

    for line in stdout.lines().chain(stderr.lines()) {
        let Some(rest) = line.trim().strip_prefix("LAPLACE_TEST ") else {
            continue;
        };
        let words: Vec<&str> = rest.split_whitespace().collect();
        let id = |w: Option<&&str>| w.and_then(|w| w.parse::<usize>().ok());
        match words.first().copied() {
            Some("BEGIN") => {
                if let Some(t) = id(words.get(1)).filter(|&t| t < began.len()) {
                    began[t] = true;
                }
            }
            Some("END") => {
                if let Some(t) = id(words.get(1)).filter(|&t| t < ended.len()) {
                    ended[t] = true;
                }
            }
            Some("FAIL") => {
                let Some(site) = id(words.get(1)).and_then(|s| program.assertion(s)) else {
                    continue;
                };
                let message = describe_failure(site.kind, &words[2..])
                    .unwrap_or_else(|| words[2..].join(" "));
                failures[site.test].push(Failure {
                    location: format!("{}:{}:{}", site.file, site.line, site.column),
                    assertion: site.kind.name(),
                    message,
                });
            }
            _ => {}
        }
    }

    let exception = find_exception(stderr).or_else(|| find_exception(stdout));
    let results = program
        .tests
        .iter()
        .map(|test| {
            let outcome = if !began[test.id] {
                Outcome::NotRun
            } else if !ended[test.id] {
                let (mut message, frames) = exception
                    .clone()
                    .unwrap_or_else(|| ("the program stopped without saying why".into(), vec![]));
                let program_file = format!("build/tests/{}.stan", program.package);
                // The innermost frame, when a library raised it.
                if frames.len() > 1 {
                    let inner = frames[0];
                    if let Some(range) = program
                        .generated
                        .package_line_ranges
                        .iter()
                        .find(|r| r.lines.contains(&inner))
                    {
                        message.push_str(&format!(
                            " (raised inside `{}`, {program_file}:{inner})",
                            range.package
                        ));
                    }
                }
                let location = frames.last().map(|&l| match program.locate(l) {
                    Some((_, file, source_line)) => format!("{file}:{source_line}"),
                    None => format!("{program_file}:{l}"),
                });
                Outcome::Errored { message, location }
            } else if failures[test.id].is_empty() {
                Outcome::Passed
            } else {
                Outcome::Failed(std::mem::take(&mut failures[test.id]))
            };
            TestResult {
                test: test.clone(),
                outcome,
            }
        })
        .collect::<Vec<_>>();

    // No test began at all: the program failed before transformed data
    // (or something other than a test program ran). Say what it printed.
    let unexplained = (!results.is_empty() && !began.iter().any(|&b| b)).then(|| {
        let text = if stderr.trim().is_empty() {
            stdout
        } else {
            stderr
        };
        let lines: Vec<&str> = text.lines().collect();
        lines[lines.len().saturating_sub(15)..].join("\n")
    });

    Report {
        package: program.package.clone(),
        version: program.version.clone(),
        results,
        filtered_out: program.total_tests - program.tests.len(),
        unexplained,
    }
}

/// Stan's `Exception: <message> (in '<file>', line <n>, column ...)`. An
/// exception raised inside a function is reported with one `(in ...)` per
/// frame, innermost first, and an `Exception: ` per frame too. Returns the
/// bare message and every frame's program line, innermost first.
fn find_exception(text: &str) -> Option<(String, Vec<usize>)> {
    let line = text.lines().find(|l| l.contains("Exception: "))?;
    let mut message = &line[line.find("Exception: ")?..];
    while let Some(rest) = message.strip_prefix("Exception: ") {
        message = rest;
    }
    let mut frames = Vec::new();
    let mut bare = String::new();
    let mut rest = message;
    while let Some(i) = rest.find(" (in '") {
        bare.push_str(&rest[..i]);
        let frame = &rest[i..];
        let end = frame.find(')').map_or(frame.len(), |e| e + 1);
        if let Some(n) = frame
            .find("', line ")
            .and_then(|p| {
                frame[p + "', line ".len()..]
                    .split(|c: char| !c.is_ascii_digit())
                    .next()
            })
            .and_then(|n| n.parse().ok())
        {
            frames.push(n);
        }
        rest = &frame[end..];
    }
    bare.push_str(rest);
    Some((bare.trim().to_string(), frames))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_exception_line_gives_its_message_and_program_line() {
        let err = "Exception: boom (in '/tmp/x/stats.stan', line 35, column 4 to column 19)\n";
        assert_eq!(find_exception(err), Some(("boom".into(), vec![35])));
        assert_eq!(
            find_exception("Exception: no place given\n"),
            Some(("no place given".into(), vec![]))
        );
        let nested = "Exception: Exception: x must be positive, got -1 (in '/c/stats.stan', line \
                      24, column 14 to column 62) (in '/c/stats.stan', line 177, column 4 to \
                      column 35)";
        assert_eq!(
            find_exception(nested),
            Some(("x must be positive, got -1".into(), vec![24, 177]))
        );
        assert_eq!(find_exception("all fine\n"), None);
    }
}
