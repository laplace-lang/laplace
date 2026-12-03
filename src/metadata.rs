//! Package metadata: license, authors, description, repository, credits.
//!
//! These keys are optional in a package's `laplace.toml` and never affect a
//! build: the lock, the cache and the compiled `.stan` output are the same
//! with or without them. They exist so every library carries its license
//! and credits, and so the laplace-lang registry can require them
//! (`claude-instructions/laplace-registry-spec.md`, Phase 1).
//!
//! This module holds what more than one command needs:
//! - [`validate_license`]: the *shape* of an SPDX license expression. The
//!   SPDX identifier list is deliberately not shipped in the binary; the
//!   registry's CI checks identifiers against it.
//! - [`detect`]: what `laplace init` and `laplace new kernel` can fill in
//!   on their own, from git and from a `LICENSE` file.

use std::path::Path;
use std::process::Command;

/// What [`detect`] found for a new or updated manifest.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Detected {
    /// `git config user.name`, as the one author, if set.
    pub authors: Vec<String>,
    /// The `origin` remote as a public `https://` URL, without credentials.
    /// `None` when there is no remote or it is not a network URL.
    pub repository: Option<String>,
    /// What the license file says, if anything.
    pub license: LicenseGuess,
}

/// What a `LICENSE` file says about the package's license.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum LicenseGuess {
    /// No license file, or a text laplace does not recognise.
    #[default]
    Unknown,
    /// One SPDX identifier, recognised without doubt.
    Exact(&'static str),
    /// A license family whose SPDX identifier depends on something the text
    /// does not say (GPL "only" vs "or later"): the author must choose.
    Choose(&'static [&'static str]),
}

impl LicenseGuess {
    pub fn exact(&self) -> Option<&'static str> {
        match self {
            LicenseGuess::Exact(id) => Some(id),
            _ => None,
        }
    }
}

/// Runs `git <args>` in a directory and returns trimmed stdout, or `None`
/// if git is missing, fails, or prints nothing. Injected so tests never read
/// the developer's real git identity.
pub type GitRunner<'a> = &'a dyn Fn(&Path, &[&str]) -> Option<String>;

/// The real [`GitRunner`].
pub fn run_git(dir: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!text.is_empty()).then_some(text)
}

/// Detect what can be filled in for the package in `dir`.
pub fn detect(dir: &Path) -> Detected {
    detect_with(dir, &run_git)
}

/// [`detect`] with an injected git runner.
pub fn detect_with(dir: &Path, git: GitRunner<'_>) -> Detected {
    let authors = git(dir, &["config", "user.name"]).into_iter().collect();
    let repository = git(dir, &["remote", "get-url", "origin"])
        .as_deref()
        .and_then(public_repository_url);
    Detected {
        authors,
        repository,
        license: license_from_dir(dir),
    }
}

/// A git remote URL as a public web URL: `git@host:owner/repo.git` and
/// `ssh://git@host/owner/repo.git` become `https://host/owner/repo`, any
/// `user:token@` is dropped (a token must never be copied into a manifest),
/// and a trailing `.git` or `/` is removed. A local path or `file://` URL
/// is not a public repository and gives `None`.
pub fn public_repository_url(remote: &str) -> Option<String> {
    let remote = remote.trim();
    let (host, path) = if let Some(rest) = remote
        .strip_prefix("https://")
        .or_else(|| remote.strip_prefix("http://"))
        .or_else(|| remote.strip_prefix("ssh://"))
        .or_else(|| remote.strip_prefix("git://"))
    {
        let (authority, path) = rest.split_once('/')?;
        let host = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
        // `ssh://git@host:22/...`: a port belongs to the transport, not the
        // web address.
        let host = host.split_once(':').map_or(host, |(h, _)| h);
        (host, path)
    } else if let Some((authority, path)) = remote.split_once(':') {
        // scp-like `git@host:owner/repo`. A Windows drive (`C:\...`) or a
        // bare path is not one.
        if authority.contains('/') || authority.len() <= 1 || path.starts_with('\\') {
            return None;
        }
        let host = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
        (host, path)
    } else {
        return None;
    };
    if host.is_empty() || !host.contains('.') {
        return None;
    }
    let path = path.trim_end_matches('/');
    let path = path
        .strip_suffix(".git")
        .unwrap_or(path)
        .trim_end_matches('/');
    if path.is_empty() {
        return None;
    }
    Some(format!("https://{host}/{path}"))
}

/// The license-text files [`license_from_dir`] looks at, in order.
const LICENSE_FILES: &[&str] = &[
    "LICENSE",
    "LICENSE.md",
    "LICENSE.txt",
    "LICENCE",
    "LICENCE.md",
    "LICENCE.txt",
    "COPYING",
    "COPYING.md",
    "COPYING.txt",
];

/// Recognise the license of the package in `dir` from the first license
/// file found there.
pub fn license_from_dir(dir: &Path) -> LicenseGuess {
    LICENSE_FILES
        .iter()
        .find_map(|name| std::fs::read_to_string(dir.join(name)).ok())
        .map_or(LicenseGuess::Unknown, |text| license_from_text(&text))
}

/// Recognise a license text. Deliberately conservative: only texts whose
/// SPDX identifier is unambiguous are [`LicenseGuess::Exact`]; the GPL
/// family is [`LicenseGuess::Choose`], because its text does not say
/// "only" or "or later".
pub fn license_from_text(text: &str) -> LicenseGuess {
    let t: String = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    let has = |s: &str| t.contains(s);

    if has("gnu affero general public license") {
        return LicenseGuess::Choose(&["AGPL-3.0-only", "AGPL-3.0-or-later"]);
    }
    if has("gnu lesser general public license") {
        return if has("version 2.1") {
            LicenseGuess::Choose(&["LGPL-2.1-only", "LGPL-2.1-or-later"])
        } else {
            LicenseGuess::Choose(&["LGPL-3.0-only", "LGPL-3.0-or-later"])
        };
    }
    if has("gnu general public license") {
        return if has("version 3") {
            LicenseGuess::Choose(&["GPL-3.0-only", "GPL-3.0-or-later"])
        } else {
            LicenseGuess::Choose(&["GPL-2.0-only", "GPL-2.0-or-later"])
        };
    }
    if has("apache license") && has("version 2.0") {
        return LicenseGuess::Exact("Apache-2.0");
    }
    if has("mozilla public license version 2.0") {
        return LicenseGuess::Exact("MPL-2.0");
    }
    if has("permission is hereby granted, free of charge") {
        return LicenseGuess::Exact("MIT");
    }
    if has("permission to use, copy, modify, and/or distribute this software for any purpose") {
        return LicenseGuess::Exact("ISC");
    }
    if has("redistribution and use in source and binary forms") {
        return if has("neither the name") || has("may be used to endorse or promote") {
            LicenseGuess::Exact("BSD-3-Clause")
        } else {
            LicenseGuess::Exact("BSD-2-Clause")
        };
    }
    LicenseGuess::Unknown
}

/// Check that `expr` has the shape of an SPDX license expression:
/// identifiers joined by `AND` / `OR`, an optional `WITH <exception>`, and
/// parentheses. Identifiers are not checked against the SPDX list.
///
/// ```text
/// expression := and ("OR" and)*
/// and        := term ("AND" term)*
/// term       := "(" expression ")" | id ("WITH" id)?
/// id         := [A-Za-z0-9.-]+ "+"?      (LicenseRef-..., DocumentRef-... included)
/// ```
pub fn validate_license(expr: &str) -> Result<(), String> {
    if expr.trim().is_empty() {
        return Err("it is empty".to_string());
    }
    if expr.contains('/') {
        return Err(
            "`/` is not an SPDX operator -- write `MIT OR Apache-2.0` for a choice of licenses"
                .to_string(),
        );
    }
    let tokens = tokenize(expr)?;
    let mut parser = LicenseParser { tokens, pos: 0 };
    parser.expression()?;
    match parser.tokens.get(parser.pos) {
        None => Ok(()),
        Some(tok) => Err(format!("unexpected `{}`", tok.text())),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
    Open,
    Close,
    And,
    Or,
    With,
    Id(String),
}

impl Tok {
    fn text(&self) -> &str {
        match self {
            Tok::Open => "(",
            Tok::Close => ")",
            Tok::And => "AND",
            Tok::Or => "OR",
            Tok::With => "WITH",
            Tok::Id(id) => id,
        }
    }
}

fn tokenize(expr: &str) -> Result<Vec<Tok>, String> {
    let mut tokens = Vec::new();
    let mut chars = expr.char_indices().peekable();
    while let Some(&(start, c)) = chars.peek() {
        match c {
            c if c.is_whitespace() => {
                chars.next();
            }
            '(' => {
                tokens.push(Tok::Open);
                chars.next();
            }
            ')' => {
                tokens.push(Tok::Close);
                chars.next();
            }
            c if c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '+' || c == ':' => {
                let mut end = start;
                while let Some(&(i, c)) = chars.peek() {
                    if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '+' | ':') {
                        end = i + c.len_utf8();
                        chars.next();
                    } else {
                        break;
                    }
                }
                let word = &expr[start..end];
                tokens.push(match word {
                    "AND" => Tok::And,
                    "OR" => Tok::Or,
                    "WITH" => Tok::With,
                    "and" | "or" | "with" => {
                        return Err(format!(
                            "SPDX operators are upper case -- write `{}`",
                            word.to_uppercase()
                        ))
                    }
                    _ => {
                        check_identifier(word)?;
                        Tok::Id(word.to_string())
                    }
                });
            }
            other => return Err(format!("`{other}` cannot appear in a license expression")),
        }
    }
    Ok(tokens)
}

fn check_identifier(word: &str) -> Result<(), String> {
    // `+` only as the "or later" suffix; `:` only in DocumentRef-x:LicenseRef-y.
    let core = word.strip_suffix('+').unwrap_or(word);
    let valid_core = !core.is_empty()
        && core.starts_with(|c: char| c.is_ascii_alphanumeric())
        && !core.contains('+')
        && (!core.contains(':') || core.starts_with("DocumentRef-"));
    if valid_core {
        Ok(())
    } else {
        Err(format!("`{word}` is not a license identifier"))
    }
}

struct LicenseParser {
    tokens: Vec<Tok>,
    pos: usize,
}

impl LicenseParser {
    fn peek(&self) -> Option<&Tok> {
        self.tokens.get(self.pos)
    }

    fn expression(&mut self) -> Result<(), String> {
        self.and()?;
        while self.peek() == Some(&Tok::Or) {
            self.pos += 1;
            self.and()?;
        }
        Ok(())
    }

    fn and(&mut self) -> Result<(), String> {
        self.term()?;
        while self.peek() == Some(&Tok::And) {
            self.pos += 1;
            self.term()?;
        }
        Ok(())
    }

    fn term(&mut self) -> Result<(), String> {
        match self.peek().cloned() {
            Some(Tok::Open) => {
                self.pos += 1;
                self.expression()?;
                if self.peek() != Some(&Tok::Close) {
                    return Err("a `(` is never closed".to_string());
                }
                self.pos += 1;
                Ok(())
            }
            Some(Tok::Id(_)) => {
                self.pos += 1;
                if self.peek() == Some(&Tok::With) {
                    self.pos += 1;
                    match self.peek() {
                        Some(Tok::Id(_)) => self.pos += 1,
                        _ => return Err("`WITH` must be followed by an exception id".to_string()),
                    }
                }
                Ok(())
            }
            Some(tok) => Err(format!(
                "expected a license identifier, found `{}`",
                tok.text()
            )),
            None => Err("it ends where a license identifier was expected".to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn common_license_expressions_are_valid() {
        for expr in [
            "MIT",
            "BSD-3-Clause",
            "Apache-2.0",
            "MIT OR Apache-2.0",
            "GPL-3.0-or-later",
            "GPL-2.0+",
            "Apache-2.0 WITH LLVM-exception",
            "(MIT OR Apache-2.0) AND BSD-3-Clause",
            "LicenseRef-my-license",
            "DocumentRef-spdx-tool-1.2:LicenseRef-MIT-Style-2",
            "  MIT  ",
        ] {
            assert_eq!(validate_license(expr), Ok(()), "{expr}");
        }
    }

    #[test]
    fn malformed_license_expressions_are_rejected_with_a_reason() {
        let cases = [
            ("", "empty"),
            ("MIT/Apache-2.0", "MIT OR Apache-2.0"),
            ("MIT or Apache-2.0", "upper case"),
            ("MIT OR", "ends where"),
            ("AND MIT", "found `AND`"),
            ("(MIT OR Apache-2.0", "never closed"),
            ("MIT)", "unexpected `)`"),
            ("MIT Apache-2.0", "unexpected `Apache-2.0`"),
            ("MIT WITH", "exception id"),
            ("MIT, Apache-2.0", "`,`"),
            ("GPL+3", "not a license identifier"),
        ];
        for (expr, expected) in cases {
            let err = validate_license(expr).unwrap_err();
            assert!(err.contains(expected), "{expr}: {err}");
        }
    }

    #[test]
    fn remote_urls_become_public_https_urls() {
        let cases = [
            (
                "https://github.com/laplace-lang/laplace",
                "https://github.com/laplace-lang/laplace",
            ),
            (
                "https://github.com/laplace-lang/laplace.git",
                "https://github.com/laplace-lang/laplace",
            ),
            (
                "https://github.com/laplace-lang/laplace/",
                "https://github.com/laplace-lang/laplace",
            ),
            (
                "git@github.com:someone/stats.git",
                "https://github.com/someone/stats",
            ),
            (
                "ssh://git@gitlab.com:22/group/sub/stats.git",
                "https://gitlab.com/group/sub/stats",
            ),
            ("http://example.org/stats", "https://example.org/stats"),
        ];
        for (remote, expected) in cases {
            assert_eq!(
                public_repository_url(remote).as_deref(),
                Some(expected),
                "{remote}"
            );
        }
    }

    #[test]
    fn credentials_in_a_remote_url_are_never_copied() {
        let url = public_repository_url("https://someone:ghp_secret@github.com/someone/stats.git")
            .unwrap();
        assert_eq!(url, "https://github.com/someone/stats");
        assert!(!url.contains("secret"));
    }

    #[test]
    fn local_remotes_are_not_repository_urls() {
        for remote in [
            "/home/someone/repos/stats",
            "../stats",
            "file:///home/someone/stats",
            "C:\\repos\\stats",
            "localhost:stats",
        ] {
            assert_eq!(public_repository_url(remote), None, "{remote}");
        }
    }

    const MIT: &str = "MIT License\n\nCopyright (c) 2026 A. Person\n\nPermission is hereby granted, free of charge, to any person obtaining a copy\nof this software ...";
    const BSD3: &str = "Redistribution and use in source and binary forms, with or without\nmodification, are permitted ... 3. Neither the name of the copyright holder nor ...";
    const BSD2: &str = "Redistribution and use in source and binary forms, with or without\nmodification, are permitted provided that the following conditions are met: ...";

    #[test]
    fn unambiguous_license_texts_are_recognised() {
        assert_eq!(license_from_text(MIT), LicenseGuess::Exact("MIT"));
        assert_eq!(license_from_text(BSD3), LicenseGuess::Exact("BSD-3-Clause"));
        assert_eq!(license_from_text(BSD2), LicenseGuess::Exact("BSD-2-Clause"));
        assert_eq!(
            license_from_text("Apache License\n  Version 2.0, January 2004"),
            LicenseGuess::Exact("Apache-2.0")
        );
        assert_eq!(
            license_from_text("Mozilla Public License Version 2.0\n=================="),
            LicenseGuess::Exact("MPL-2.0")
        );
        assert_eq!(
            license_from_text("ISC License\n\nPermission to use, copy, modify, and/or distribute this software for any\npurpose with or without fee is hereby granted"),
            LicenseGuess::Exact("ISC")
        );
    }

    #[test]
    fn the_gpl_family_asks_the_author_to_choose() {
        assert_eq!(
            license_from_text("GNU GENERAL PUBLIC LICENSE\n Version 3, 29 June 2007"),
            LicenseGuess::Choose(&["GPL-3.0-only", "GPL-3.0-or-later"])
        );
        assert_eq!(
            license_from_text(
                "GNU LESSER GENERAL PUBLIC LICENSE\n Version 3 ... GNU General Public License"
            ),
            LicenseGuess::Choose(&["LGPL-3.0-only", "LGPL-3.0-or-later"])
        );
        assert_eq!(
            license_from_text("GNU AFFERO GENERAL PUBLIC LICENSE Version 3"),
            LicenseGuess::Choose(&["AGPL-3.0-only", "AGPL-3.0-or-later"])
        );
    }

    #[test]
    fn an_unknown_text_or_no_file_is_unknown() {
        assert_eq!(
            license_from_text("All rights reserved."),
            LicenseGuess::Unknown
        );
        let tmp = tempfile::tempdir().unwrap();
        assert_eq!(license_from_dir(tmp.path()), LicenseGuess::Unknown);
    }

    #[test]
    fn detection_reads_the_license_file_and_git() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("LICENSE"), MIT).unwrap();
        let git = |_: &Path, args: &[&str]| match args {
            ["config", "user.name"] => Some("A. Person".to_string()),
            ["remote", "get-url", "origin"] => Some("git@github.com:someone/stats.git".to_string()),
            _ => None,
        };
        let detected = detect_with(tmp.path(), &git);
        assert_eq!(detected.authors, vec!["A. Person".to_string()]);
        assert_eq!(
            detected.repository.as_deref(),
            Some("https://github.com/someone/stats")
        );
        assert_eq!(detected.license, LicenseGuess::Exact("MIT"));
    }

    #[test]
    fn detection_without_git_finds_nothing_from_git() {
        let tmp = tempfile::tempdir().unwrap();
        let detected = detect_with(tmp.path(), &|_: &Path, _: &[&str]| None);
        assert_eq!(detected, Detected::default());
    }
}
