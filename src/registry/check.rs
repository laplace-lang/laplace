//! `laplace registry check`: what the index's CI runs on every pull request.
//!
//! It compares two revisions of the index, classifies the change as exactly
//! one kind ([`ChangeKind`]), and checks it. The classification and every
//! rule are pure functions over two [`Snapshot`]s; everything that touches
//! the outside world (the package's repository, a checkout, its tests) goes
//! through the [`Verifier`] trait, so the rules are unit-tested against
//! synthetic indexes and fake verifiers.
//!
//! The result is a [`Report`] with one of three verdicts: pass (a version or
//! a yank by an owner may merge automatically), needs a maintainer
//! (registrations, ownership and policy changes: structurally fine, but a
//! human decides), or reject.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use semver::VersionReq;

use super::index::{self, IndexEntry, IndexVersion, PACKAGES_DIR};
use crate::manifest::{self, Dependency, PackageKind};

/// Names nobody may register, one per line (`#` comments).
pub const RESERVED_NAMES_FILE: &str = "reserved-names.txt";
/// Accepted SPDX license identifiers, one per line, maintainer-refreshed.
pub const SPDX_IDS_FILE: &str = "spdx-ids.txt";

/// Files that are the index's own rules and machinery. A change to any of
/// them is a **policy** change.
const POLICY_FILES: &[&str] = &[
    "POLICY.md",
    RESERVED_NAMES_FILE,
    SPDX_IDS_FILE,
    "MAINTAINERS",
    "CODEOWNERS",
    "README.md",
    "LICENSE",
];

/// The shortest name that may be registered.
pub const MIN_NAME_LEN: usize = 3;

/// `laplace registry check`'s exit status when the change is valid but a
/// maintainer must approve it (distinct from 1, a rejection, and 2, clap's
/// usage error), so the workflow can label instead of failing.
pub const EXIT_NEEDS_MAINTAINER: u8 = 3;

/// Every file of one index revision: path (with `/`) to contents.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub files: BTreeMap<String, String>,
}

impl Snapshot {
    pub fn from_files<'a>(files: impl IntoIterator<Item = (&'a str, &'a str)>) -> Self {
        Snapshot {
            files: files
                .into_iter()
                .map(|(p, c)| (p.to_string(), c.to_string()))
                .collect(),
        }
    }

    /// The tree of `rev` in the git repository at `repo`.
    pub fn from_git(repo: &Path, rev: &str) -> Result<Self, String> {
        let names = git(repo, &["ls-tree", "-r", "-z", "--name-only", rev])?;
        let mut files = BTreeMap::new();
        for path in names.split('\0').filter(|p| !p.is_empty()) {
            let contents = git(repo, &["show", &format!("{rev}:{path}")])?;
            files.insert(path.to_string(), contents);
        }
        Ok(Snapshot { files })
    }

    /// Registered names: the stems of `packages/*.toml`.
    pub fn package_names(&self) -> BTreeSet<String> {
        self.files.keys().filter_map(|p| package_name(p)).collect()
    }

    pub fn entry(&self, name: &str) -> Option<Result<IndexEntry, String>> {
        let path = package_path(name);
        self.files
            .get(&path)
            .map(|text| index::parse(Path::new(&path), text).map_err(|e| e.to_string()))
    }

    /// The non-comment, non-empty lines of a list file.
    fn list(&self, file: &str) -> Option<BTreeSet<String>> {
        self.files.get(file).map(|text| {
            text.lines()
                .map(|l| l.split('#').next().unwrap_or("").trim())
                .filter(|l| !l.is_empty())
                .map(str::to_string)
                .collect()
        })
    }
}

fn package_path(name: &str) -> String {
    format!("{PACKAGES_DIR}/{name}.toml")
}

/// `packages/<name>.toml` -> `name`.
fn package_name(path: &str) -> Option<String> {
    let rest = path.strip_prefix(PACKAGES_DIR)?.strip_prefix('/')?;
    let name = rest.strip_suffix(".toml")?;
    (!name.contains('/')).then(|| name.to_string())
}

fn is_policy_file(path: &str) -> bool {
    POLICY_FILES.contains(&path) || path.starts_with(".github/")
}

/// What a pull request does. Exactly one per pull request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChangeKind {
    /// A new `packages/<name>.toml`, with no versions yet.
    Registration,
    /// One new `[[version]]` appended.
    Version,
    /// One version's `yanked` flipped to true.
    Yank,
    /// One version's `yanked` flipped back.
    Unyank,
    /// Top-level descriptive fields of one entry.
    Metadata,
    /// `owners`, `repo` or `subdir` of one entry.
    Ownership,
    /// The index's own rules and machinery.
    Policy,
}

impl ChangeKind {
    fn describe(self) -> &'static str {
        match self {
            ChangeKind::Registration => "registration",
            ChangeKind::Version => "version",
            ChangeKind::Yank => "yank",
            ChangeKind::Unyank => "unyank",
            ChangeKind::Metadata => "metadata",
            ChangeKind::Ownership => "ownership",
            ChangeKind::Policy => "policy",
        }
    }

    /// Whether a passing change of this kind still needs a maintainer.
    fn needs_maintainer(self) -> bool {
        matches!(
            self,
            ChangeKind::Registration | ChangeKind::Ownership | ChangeKind::Policy
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// Valid; may merge without a maintainer.
    Pass,
    /// Valid as far as a machine can tell; a maintainer decides.
    NeedsMaintainer,
    Reject,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Report {
    pub kind: Option<ChangeKind>,
    pub package: Option<String>,
    /// Checks that passed, in the order they ran.
    pub passed: Vec<String>,
    /// Why the change is rejected.
    pub problems: Vec<String>,
    /// For the maintainer's attention; not failures (a possible typo-squat).
    pub flags: Vec<String>,
}

impl Report {
    pub fn verdict(&self) -> Verdict {
        if !self.problems.is_empty() || self.kind.is_none() {
            Verdict::Reject
        } else if self.kind.is_some_and(ChangeKind::needs_maintainer) {
            Verdict::NeedsMaintainer
        } else {
            Verdict::Pass
        }
    }

    pub fn exit_code(&self) -> u8 {
        match self.verdict() {
            Verdict::Pass => 0,
            Verdict::NeedsMaintainer => EXIT_NEEDS_MAINTAINER,
            Verdict::Reject => 1,
        }
    }

    /// A short Markdown report, usable as a pull request comment.
    pub fn render(&self) -> String {
        let what = match (self.kind, &self.package) {
            (Some(kind), Some(pkg)) => format!("{} of `{pkg}`", kind.describe()),
            (Some(kind), None) => kind.describe().to_string(),
            (None, _) => "unclassified change".to_string(),
        };
        let verdict = match self.verdict() {
            Verdict::Pass => "**passed**",
            Verdict::NeedsMaintainer => "**passed; requires maintainer approval**",
            Verdict::Reject => "**rejected**",
        };
        let mut out = format!("### laplace registry check: {what}\n\n{verdict}\n");
        let section = |out: &mut String, title: &str, mark: &str, items: &[String]| {
            if !items.is_empty() {
                out.push_str(&format!("\n{title}\n\n"));
                for item in items {
                    out.push_str(&format!("- {mark} {item}\n"));
                }
            }
        };
        section(&mut out, "Problems:", "✗", &self.problems);
        section(&mut out, "For the maintainer:", "⚑", &self.flags);
        section(&mut out, "Checks:", "✓", &self.passed);
        out
    }
}

/// The outside world, for checking a version or a registration.
pub trait Verifier {
    /// The commit `tag` points at in `repo` (peeled), or `None` when the
    /// tag does not exist there.
    fn tag_commit(&self, repo: &str, tag: &str) -> Result<Option<String>, String>;
    /// The commit at the tip of `repo`'s default branch.
    fn default_branch_commit(&self, repo: &str) -> Result<String, String>;
    /// A fresh checkout of `repo` at `commit`, without `.git`; returns its
    /// root.
    fn checkout(&self, repo: &str, commit: &str) -> Result<PathBuf, String>;
    /// Build and test the package rooted at `package_root`: `laplace test`
    /// with full public-function coverage for a function library, `laplace
    /// sampler test --tier must-pass` for a kernel package. `Ok` carries a
    /// one-line summary.
    fn test(&self, package_root: &Path, kind: PackageKind) -> Result<String, String>;
}

/// Check the change from `base` to `head`, made by GitHub user `actor`.
pub fn check(base: &Snapshot, head: &Snapshot, actor: &str, verifier: &dyn Verifier) -> Report {
    let mut report = Report::default();

    // -- what changed ----------------------------------------------------
    let mut deleted = Vec::new();
    let mut changed = Vec::new();
    for (path, text) in &base.files {
        match head.files.get(path) {
            None => deleted.push(path.clone()),
            Some(new) if new != text => changed.push(path.clone()),
            Some(_) => {}
        }
    }
    let added: Vec<String> = head
        .files
        .keys()
        .filter(|p| !base.files.contains_key(*p))
        .cloned()
        .collect();
    for path in &deleted {
        report.problems.push(format!(
            "deletes `{path}`: nothing is ever deleted from the index (yank a version instead)"
        ));
    }
    if !deleted.is_empty() {
        return report;
    }
    let touched: Vec<&String> = changed.iter().chain(&added).collect();
    if touched.is_empty() {
        report
            .problems
            .push("the pull request changes nothing".into());
        return report;
    }

    let (policy, packages): (Vec<&String>, Vec<&String>) =
        touched.iter().partition(|p| is_policy_file(p));
    let unknown: Vec<&&String> = packages
        .iter()
        .filter(|p| package_name(p).is_none())
        .collect();
    for path in &unknown {
        report.problems.push(format!(
            "touches `{path}`, which is neither a package file (`{PACKAGES_DIR}/<name>.toml`) \
             nor one of the index's policy files"
        ));
    }
    if !unknown.is_empty() {
        return report;
    }
    if !policy.is_empty() && !packages.is_empty() {
        report.problems.push(
            "mixes a policy change with a package change; open them as separate pull requests"
                .into(),
        );
        return report;
    }
    if !policy.is_empty() {
        report.kind = Some(ChangeKind::Policy);
        report.passed.push(format!(
            "policy change: {}",
            policy
                .iter()
                .map(|p| format!("`{p}`"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        return report;
    }
    if packages.len() > 1 {
        report.problems.push(format!(
            "changes {} packages at once ({}); one package per pull request",
            packages.len(),
            packages
                .iter()
                .filter_map(|p| package_name(p))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        return report;
    }

    // -- one package -----------------------------------------------------
    let path = packages[0];
    let name = package_name(path).expect("checked above");
    report.package = Some(name.clone());
    let new = match head.entry(&name).expect("the file is in head") {
        Ok(entry) => entry,
        Err(e) => {
            report
                .problems
                .push(format!("`{path}` does not parse: {e}"));
            return report;
        }
    };
    if head.files[path.as_str()] != new.to_toml() {
        report.problems.push(format!(
            "`{path}` is not in canonical form: write it with `laplace publish`, `laplace yank` \
             or `laplace registry new-entry`, which produce exactly what the index expects"
        ));
    }

    let old = match base.entry(&name) {
        None => {
            report.kind = Some(ChangeKind::Registration);
            check_registration(&new, base, verifier, &mut report);
            return report;
        }
        Some(Ok(old)) => old,
        Some(Err(e)) => {
            report
                .problems
                .push(format!("`{path}` did not parse before this change: {e}"));
            return report;
        }
    };

    let kind = match classify(&old, &new) {
        Ok(kind) => kind,
        Err(problems) => {
            report.problems.extend(problems);
            return report;
        }
    };
    report.kind = Some(kind);

    // -- per kind ----------------------------------------------------------
    if matches!(
        kind,
        ChangeKind::Version | ChangeKind::Yank | ChangeKind::Unyank | ChangeKind::Metadata
    ) {
        if old.owners.iter().any(|o| o.eq_ignore_ascii_case(actor)) {
            report
                .passed
                .push(format!("`{actor}` is an owner of `{name}`"));
        } else {
            report.problems.push(format!(
                "`{actor}` is not an owner of `{name}` (owners: {})",
                old.owners.join(", ")
            ));
        }
    }
    match kind {
        ChangeKind::Version => {
            let added = new
                .versions(true)
                .find(|v| old.get(&v.version).is_none())
                .expect("classified as one new version")
                .clone();
            check_version(&new, &added, head, verifier, &mut report);
        }
        ChangeKind::Metadata => {
            if let Some(license) = &new.license {
                check_license(license, head, &mut report);
            }
        }
        ChangeKind::Ownership => report
            .passed
            .push("ownership change is structurally valid".into()),
        _ => {}
    }
    report
}

/// Exactly one kind of change between two versions of one entry, or every
/// reason it is not.
fn classify(old: &IndexEntry, new: &IndexEntry) -> Result<ChangeKind, Vec<String>> {
    let mut problems = Vec::new();
    let mut kinds = BTreeSet::new();

    if old.registered != new.registered {
        problems.push("changes `registered`, which is fixed at registration".into());
    }
    if old.repo != new.repo || old.subdir != new.subdir || old.owners != new.owners {
        kinds.insert(ChangeKind::Ownership.describe());
    }
    if old.description != new.description
        || old.license != new.license
        || old.authors != new.authors
        || old.credits != new.credits
    {
        kinds.insert(ChangeKind::Metadata.describe());
    }

    let mut flips = Vec::new();
    for o in old.versions(true) {
        let Some(n) = new.get(&o.version) else {
            problems.push(format!(
                "removes version {}: a published version is never removed (yank it instead)",
                o.version
            ));
            continue;
        };
        for (field, before, after) in [
            ("tag", o.tag.clone(), n.tag.clone()),
            ("commit", o.commit.clone(), n.commit.clone()),
            ("checksum", o.checksum.clone(), n.checksum.clone()),
            (
                "laplace",
                format!("{:?}", o.laplace),
                format!("{:?}", n.laplace),
            ),
            ("kind", format!("{:?}", o.kind), format!("{:?}", n.kind)),
            (
                "dependencies",
                format!("{:?}", o.dependencies),
                format!("{:?}", n.dependencies),
            ),
        ] {
            if before != after {
                problems.push(format!(
                    "changes `{field}` of published version {}: a published version never \
                     changes",
                    o.version
                ));
            }
        }
        if o.yanked != n.yanked {
            flips.push((o.version.clone(), n.yanked));
        }
    }
    let new_versions = new
        .versions(true)
        .filter(|v| old.get(&v.version).is_none())
        .count();
    match new_versions {
        0 => {}
        1 => {
            kinds.insert(ChangeKind::Version.describe());
        }
        n => problems.push(format!(
            "adds {n} versions; publish one version per pull request"
        )),
    }
    if new
        .versions(true)
        .any(|v| old.get(&v.version).is_none() && v.yanked)
    {
        problems.push("adds a version that is already yanked".into());
    }
    match flips.as_slice() {
        [] => {}
        [(_, true)] => {
            kinds.insert(ChangeKind::Yank.describe());
        }
        [(_, false)] => {
            kinds.insert(ChangeKind::Unyank.describe());
        }
        _ => problems.push(format!(
            "flips `yanked` on {} versions; one per pull request",
            flips.len()
        )),
    }

    if !problems.is_empty() {
        return Err(problems);
    }
    match kinds.len() {
        0 => Err(vec!["the pull request changes nothing in the entry".into()]),
        1 => Ok(match *kinds.iter().next().unwrap() {
            "ownership" => ChangeKind::Ownership,
            "metadata" => ChangeKind::Metadata,
            "version" => ChangeKind::Version,
            "yank" => ChangeKind::Yank,
            _ => ChangeKind::Unyank,
        }),
        _ => Err(vec![format!(
            "mixes several kinds of change ({}); open one pull request for each",
            kinds.into_iter().collect::<Vec<_>>().join(", ")
        )]),
    }
}

/// Name rules for a registration: problems, and flags for the maintainer.
pub fn name_rules(
    name: &str,
    reserved: &BTreeSet<String>,
    existing: &BTreeSet<String>,
) -> (Vec<String>, Vec<String>) {
    let mut problems = Vec::new();
    let mut flags = Vec::new();
    if !manifest::is_valid_package_name(name) {
        problems.push(format!("`{name}`: {}", manifest::PACKAGE_NAME_RULE));
    }
    if name != name.to_ascii_lowercase() {
        problems.push(format!("`{name}`: registered names are lower case"));
    }
    if name.len() < MIN_NAME_LEN {
        problems.push(format!(
            "`{name}` is shorter than {MIN_NAME_LEN} characters"
        ));
    }
    if reserved.contains(name) {
        problems.push(format!(
            "`{name}` is a reserved name ({RESERVED_NAMES_FILE})"
        ));
    }
    for other in existing {
        if other != name && edit_distance(name, other) <= 1 {
            flags.push(format!(
                "`{name}` is one edit away from the registered `{other}`: check it is not a \
                 typo-squat (a maintainer decides)"
            ));
        }
    }
    (problems, flags)
}

fn check_registration(
    entry: &IndexEntry,
    base: &Snapshot,
    verifier: &dyn Verifier,
    report: &mut Report,
) {
    let reserved = base.list(RESERVED_NAMES_FILE).unwrap_or_default();
    let (problems, flags) = name_rules(&entry.name, &reserved, &base.package_names());
    if problems.is_empty() {
        report
            .passed
            .push(format!("`{}` is a valid, unreserved name", entry.name));
    }
    report.problems.extend(problems);
    report.flags.extend(flags);
    if entry.versions(true).next().is_some() {
        report.problems.push(
            "a registration adds the name only; the first version is published afterwards \
             with `laplace publish`"
                .into(),
        );
    }
    if let Some(license) = &entry.license {
        check_license(license, base, report);
    }

    // The suite must already run, so the maintainer reviews one known to.
    let commit = match verifier.default_branch_commit(&entry.repo) {
        Ok(commit) => commit,
        Err(e) => {
            report
                .problems
                .push(format!("cannot read {}: {e}", entry.repo));
            return;
        }
    };
    let Some(root) = checkout_package(verifier, entry, &commit, report) else {
        return;
    };
    let kind = match manifest::read_package_manifest(&root.join("laplace.toml")) {
        Ok(m) if m.name == entry.name => m.kind,
        Ok(m) => {
            report.problems.push(format!(
                "the repository's laplace.toml names the package `{}`, not `{}`",
                m.name, entry.name
            ));
            return;
        }
        Err(e) => {
            report.problems.push(e.to_string());
            return;
        }
    };
    match verifier.test(&root, kind) {
        Ok(summary) => report.passed.push(format!(
            "default branch at {}: {summary}",
            &commit[..12.min(commit.len())]
        )),
        Err(e) => report.problems.push(format!(
            "the tests at the default branch ({}) do not pass: {e}",
            &commit[..12.min(commit.len())]
        )),
    }
}

fn checkout_package(
    verifier: &dyn Verifier,
    entry: &IndexEntry,
    commit: &str,
    report: &mut Report,
) -> Option<PathBuf> {
    match verifier.checkout(&entry.repo, commit) {
        Ok(root) => Some(match &entry.subdir {
            Some(subdir) => root.join(subdir),
            None => root,
        }),
        Err(e) => {
            report
                .problems
                .push(format!("cannot check out {} at {commit}: {e}", entry.repo));
            None
        }
    }
}

fn check_version(
    entry: &IndexEntry,
    v: &IndexVersion,
    head: &Snapshot,
    verifier: &dyn Verifier,
    report: &mut Report,
) {
    match verifier.tag_commit(&entry.repo, &v.tag) {
        Ok(Some(commit)) if commit == v.commit => report
            .passed
            .push(format!("tag `{}` points at {}", v.tag, v.commit)),
        Ok(Some(commit)) => report.problems.push(format!(
            "tag `{}` points at {commit}, but the index records {}",
            v.tag, v.commit
        )),
        Ok(None) => report
            .problems
            .push(format!("tag `{}` does not exist in {}", v.tag, entry.repo)),
        Err(e) => report
            .problems
            .push(format!("cannot read the tags of {}: {e}", entry.repo)),
    }

    let Some(root) = checkout_package(verifier, entry, &v.commit, report) else {
        return;
    };
    match crate::resolve::checksum_dir(&root) {
        Ok(sum) if sum == v.checksum => report.passed.push("checksum matches".into()),
        Ok(sum) => report.problems.push(format!(
            "a fresh checkout of {} has checksum {sum}, but the index records {}",
            v.commit, v.checksum
        )),
        Err(e) => report
            .problems
            .push(format!("cannot checksum the checkout: {e}")),
    }
    let m = match manifest::read_package_manifest(&root.join("laplace.toml")) {
        Ok(m) => m,
        Err(e) => {
            report.problems.push(e.to_string());
            return;
        }
    };
    let mut manifest_ok = true;
    let mut mismatch = |what: &str, recorded: String, actual: String| {
        if recorded != actual {
            manifest_ok = false;
            report.problems.push(format!(
                "the index records {what} {recorded}, but the package's laplace.toml says {actual}"
            ));
        }
    };
    mismatch("name", entry.name.clone(), m.name.clone());
    mismatch("version", v.version.to_string(), m.version.clone());
    mismatch("kind", format!("{:?}", v.kind), format!("{:?}", m.kind));
    mismatch(
        "laplace requirement",
        format!("{:?}", v.laplace),
        format!("{:?}", m.laplace),
    );
    let ranges: BTreeMap<String, String> = m
        .dependencies
        .iter()
        .filter_map(|(n, d)| d.as_range().map(|r| (n.clone(), r.to_string())))
        .collect();
    mismatch(
        "dependencies",
        format!("{:?}", v.dependencies),
        format!("{ranges:?}"),
    );
    if manifest_ok {
        report
            .passed
            .push("the package's laplace.toml agrees with the index".into());
    }

    let before = report.problems.len();
    for (dep, d) in &m.dependencies {
        let Dependency::Range(range) = d else {
            report.problems.push(format!(
                "dependency `{dep}` is a git or path dependency; a registered package depends \
                 only on registered packages"
            ));
            continue;
        };
        match (head.entry(dep), VersionReq::parse(range)) {
            (_, Err(e)) => report
                .problems
                .push(format!("dependency `{dep} = \"{range}\"`: {e}")),
            (None, _) => report
                .problems
                .push(format!("dependency `{dep}` is not registered")),
            (Some(Err(e)), _) => report.problems.push(format!("dependency `{dep}`: {e}")),
            (Some(Ok(e)), Ok(req)) => {
                if !e.versions(false).any(|v| req.matches(&v.version)) {
                    report.problems.push(format!(
                        "dependency `{dep} = \"{range}\"`: no published version matches"
                    ));
                }
            }
        }
    }
    if report.problems.len() == before {
        report
            .passed
            .push("every dependency is a registered package with a matching version".into());
    }

    match &m.license {
        Some(license) => check_license(license, head, report),
        None => report
            .problems
            .push("the package declares no `license`".into()),
    }
    if m.authors.is_empty() {
        report
            .problems
            .push("the package declares no `authors`".into());
    }

    match verifier.test(&root, m.kind) {
        Ok(summary) => report.passed.push(summary),
        Err(e) => report.problems.push(format!("tests: {e}")),
    }
}

fn check_license(license: &str, snapshot: &Snapshot, report: &mut Report) {
    let Some(ids) = snapshot.list(SPDX_IDS_FILE) else {
        report.problems.push(format!(
            "the index has no {SPDX_IDS_FILE} to check licenses against"
        ));
        return;
    };
    let problems = license_problems(license, &ids);
    if problems.is_empty() {
        report
            .passed
            .push(format!("license `{license}` is accepted"));
    }
    report.problems.extend(problems);
}

/// Every license identifier in an SPDX expression must be on the accepted
/// list. Operators (`AND`, `OR`, `WITH` and its exception) and parentheses
/// are skipped; a trailing `+` ("or later") is ignored.
pub fn license_problems(expr: &str, accepted: &BTreeSet<String>) -> Vec<String> {
    let mut problems = Vec::new();
    if let Err(e) = crate::metadata::validate_license(expr) {
        problems.push(format!("license `{expr}` is not an SPDX expression: {e}"));
        return problems;
    }
    let spaced = expr.replace(['(', ')'], " ");
    let mut tokens = spaced.split_whitespace();
    while let Some(token) = tokens.next() {
        match token {
            "AND" | "OR" => {}
            "WITH" => {
                tokens.next();
            }
            id => {
                let id = id.trim_end_matches('+');
                if !accepted.contains(id) {
                    problems.push(format!(
                        "license `{id}` is not on the index's accepted list ({SPDX_IDS_FILE})"
                    ));
                }
            }
        }
    }
    problems
}

/// Levenshtein distance, for the typo-squatting flag.
pub fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cur = row[j + 1];
            row[j + 1] = (prev + usize::from(ca != *cb)).min(row[j] + 1).min(cur + 1);
            prev = cur;
        }
    }
    row[b.len()]
}

// -- the real world -----------------------------------------------------------

/// The commit `tag` names in `repo`, peeled, via `git ls-remote`.
pub fn ls_remote_tag(repo: &str, tag: &str) -> Result<Option<String>, String> {
    let out = git(
        Path::new("."),
        &[
            "ls-remote",
            "--tags",
            repo,
            &format!("refs/tags/{tag}"),
            &format!("refs/tags/{tag}^{{}}"),
        ],
    )?;
    let mut direct = None;
    for line in out.lines() {
        let Some((sha, name)) = line.split_once('\t') else {
            continue;
        };
        if name.ends_with("^{}") {
            return Ok(Some(sha.to_string()));
        }
        direct = Some(sha.to_string());
    }
    Ok(direct)
}

/// The commit at `repo`'s `HEAD` (its default branch).
pub fn ls_remote_head(repo: &str) -> Result<String, String> {
    let out = git(Path::new("."), &["ls-remote", repo, "HEAD"])?;
    out.split_whitespace()
        .next()
        .map(str::to_string)
        .ok_or_else(|| format!("{repo} has no HEAD"))
}

fn git(cwd: &Path, args: &[&str]) -> Result<String, String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(cwd)
        .env("GIT_TERMINAL_PROMPT", "0")
        .output()
        .map_err(|e| format!("could not run git: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "`git {}` failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Write a new, canonical entry with no versions (`laplace registry
/// new-entry`, run by the index's approve workflow). Refuses a name that
/// breaks a name rule or is already registered.
pub fn new_entry(index_root: &Path, entry: &IndexEntry) -> Result<PathBuf, String> {
    let snapshot_names: BTreeSet<String> = index::list_names(index_root)
        .map_err(|e| e.to_string())?
        .into_iter()
        .collect();
    if snapshot_names.contains(&entry.name) {
        return Err(format!("`{}` is already registered", entry.name));
    }
    let reserved = std::fs::read_to_string(index_root.join(RESERVED_NAMES_FILE))
        .map(|text| {
            Snapshot::from_files([(RESERVED_NAMES_FILE, text.as_str())])
                .list(RESERVED_NAMES_FILE)
                .unwrap_or_default()
        })
        .unwrap_or_default();
    let (problems, _) = name_rules(&entry.name, &reserved, &snapshot_names);
    if !problems.is_empty() {
        return Err(problems.join("\n"));
    }
    let text = entry.to_toml();
    let path = index::entry_path(index_root, &entry.name);
    // Round-trip through the reader, so nothing invalid is ever written.
    index::parse(&path, &text).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(index_root.join(PACKAGES_DIR)).map_err(|e| e.to_string())?;
    std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::index::Registration;
    use std::cell::RefCell;

    const REPO: &str = "https://github.com/someone/stats";
    const SPDX: &str = "# maintainer-refreshed\nMIT\nApache-2.0\nBSD-3-Clause\n";
    const RESERVED: &str = "laplace\nstan\njax\n";

    fn entry(name: &str, versions: &[(&str, bool)]) -> IndexEntry {
        let mut e = IndexEntry::new(
            name,
            REPO,
            vec!["owner".into()],
            Registration {
                issue: 3,
                date: "2027-01-02".into(),
            },
        );
        e.license = Some("MIT".into());
        for (v, yanked) in versions {
            e.add_version(version(v, *yanked)).unwrap();
        }
        e
    }

    fn version(v: &str, yanked: bool) -> IndexVersion {
        IndexVersion {
            version: v.parse().unwrap(),
            tag: format!("v{v}"),
            commit: format!("{:0>40}", v.replace('.', "")),
            checksum: format!("sha256:{}", "a".repeat(64)),
            laplace: None,
            kind: PackageKind::Functions,
            yanked,
            dependencies: BTreeMap::new(),
        }
    }

    fn snapshot(entries: &[&IndexEntry]) -> Snapshot {
        let mut files: BTreeMap<String, String> = entries
            .iter()
            .map(|e| (package_path(&e.name), e.to_toml()))
            .collect();
        files.insert(SPDX_IDS_FILE.into(), SPDX.into());
        files.insert(RESERVED_NAMES_FILE.into(), RESERVED.into());
        Snapshot { files }
    }

    /// A fake world: tags and a checkout directory per commit.
    #[derive(Default)]
    struct Fake {
        tags: BTreeMap<String, String>,
        head: String,
        checkouts: BTreeMap<String, PathBuf>,
        test_result: Option<Result<String, String>>,
        tested: RefCell<Vec<PathBuf>>,
    }

    impl Verifier for Fake {
        fn tag_commit(&self, _repo: &str, tag: &str) -> Result<Option<String>, String> {
            Ok(self.tags.get(tag).cloned())
        }
        fn default_branch_commit(&self, _repo: &str) -> Result<String, String> {
            Ok(self.head.clone())
        }
        fn checkout(&self, _repo: &str, commit: &str) -> Result<PathBuf, String> {
            self.checkouts
                .get(commit)
                .cloned()
                .ok_or_else(|| format!("no commit {commit}"))
        }
        fn test(&self, root: &Path, _kind: PackageKind) -> Result<String, String> {
            self.tested.borrow_mut().push(root.to_path_buf());
            self.test_result
                .clone()
                .unwrap_or_else(|| Ok("tests passed".into()))
        }
    }

    /// A package directory for `stats` `version`, and the fake world in
    /// which its tag points at `commit` and the commit checks out to it.
    fn world(tmp: &Path, manifest_extra: &str, version: &str, commit: &str) -> (Fake, String) {
        let dir = tmp.join(commit);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("laplace.toml"),
            format!(
                "name = \"stats\"\nversion = \"{version}\"\nlicense = \"MIT\"\n\
                 authors = [\"A\"]\n{manifest_extra}"
            ),
        )
        .unwrap();
        std::fs::write(
            dir.join("stats.laplacelib"),
            "pub real f(real x) { return x; }\n",
        )
        .unwrap();
        let checksum = crate::resolve::checksum_dir(&dir).unwrap();
        let mut fake = Fake {
            head: commit.into(),
            ..Fake::default()
        };
        fake.tags.insert(format!("v{version}"), commit.into());
        fake.checkouts.insert(commit.into(), dir);
        (fake, checksum)
    }

    fn published(old: &IndexEntry, version: &str, commit: &str, checksum: &str) -> IndexEntry {
        let mut new = old.clone();
        let mut v = self::version(version, false);
        v.commit = commit.into();
        v.checksum = checksum.into();
        new.add_version(v).unwrap();
        new
    }

    #[test]
    fn a_valid_version_by_an_owner_passes() {
        let tmp = tempfile::tempdir().unwrap();
        let commit = "c".repeat(40);
        let (fake, checksum) = world(tmp.path(), "", "1.1.0", &commit);
        let old = entry("stats", &[("1.0.0", false)]);
        let new = published(&old, "1.1.0", &commit, &checksum);
        let report = check(&snapshot(&[&old]), &snapshot(&[&new]), "Owner", &fake);
        assert_eq!(report.problems, Vec::<String>::new());
        assert_eq!(report.kind, Some(ChangeKind::Version));
        assert_eq!(report.verdict(), Verdict::Pass);
        assert_eq!(report.exit_code(), 0);
        assert_eq!(fake.tested.borrow().len(), 1);
        let text = report.render();
        assert!(
            text.starts_with("### laplace registry check: version of `stats`\n\n**passed**\n"),
            "{text}"
        );
        assert!(text.contains("- ✓ checksum matches\n"), "{text}");
    }

    #[test]
    fn a_version_by_someone_else_with_wrong_facts_is_rejected_with_every_reason() {
        let tmp = tempfile::tempdir().unwrap();
        let commit = "c".repeat(40);
        let (mut fake, _) = world(
            tmp.path(),
            "\n[dependencies]\nnope = \"^1\"\n",
            "1.2.0",
            &commit,
        );
        fake.tags.insert("v1.1.0".into(), "d".repeat(40));
        fake.test_result = Some(Err("1 of 3 tests failed".into()));
        let old = entry("stats", &[("1.0.0", false)]);
        let new = published(
            &old,
            "1.1.0",
            &commit,
            &format!("sha256:{}", "b".repeat(64)),
        );
        let report = check(&snapshot(&[&old]), &snapshot(&[&new]), "mallory", &fake);
        assert_eq!(report.verdict(), Verdict::Reject);
        let all = report.problems.join("\n");
        for expected in [
            "`mallory` is not an owner of `stats`",
            "tag `v1.1.0` points at dddd",
            "has checksum",
            "records version 1.1.0, but the package's laplace.toml says 1.2.0",
            "records dependencies {}",
            "dependency `nope` is not registered",
            "tests: 1 of 3 tests failed",
        ] {
            assert!(all.contains(expected), "missing {expected:?} in\n{all}");
        }
    }

    #[test]
    fn published_versions_are_immutable_and_nothing_is_deleted() {
        let old = entry("stats", &[("1.0.0", false), ("1.1.0", false)]);
        let fake = Fake::default();

        let mut changed = old.clone();
        changed.get_mut(&"1.0.0".parse().unwrap()).unwrap().commit = "e".repeat(40);
        let report = check(&snapshot(&[&old]), &snapshot(&[&changed]), "owner", &fake);
        assert!(
            report.problems[0].contains("changes `commit` of published version 1.0.0"),
            "{:?}",
            report.problems
        );

        let mut removed = entry("stats", &[("1.0.0", false)]);
        removed.description = old.description.clone();
        let report = check(&snapshot(&[&old]), &snapshot(&[&removed]), "owner", &fake);
        assert!(
            report.problems[0].contains("removes version 1.1.0"),
            "{:?}",
            report.problems
        );

        let mut base = snapshot(&[&old]);
        base.files.insert("POLICY.md".into(), "rules".into());
        let mut head = base.clone();
        head.files.remove("POLICY.md");
        let report = check(&base, &head, "owner", &fake);
        assert!(
            report.problems[0].starts_with("deletes `POLICY.md`"),
            "{:?}",
            report.problems
        );
        assert_eq!(report.exit_code(), 1);
    }

    #[test]
    fn a_yank_and_an_unyank_by_an_owner_pass() {
        let old = entry("stats", &[("1.0.0", false), ("1.1.0", false)]);
        let mut yanked = old.clone();
        yanked.get_mut(&"1.0.0".parse().unwrap()).unwrap().yanked = true;
        let fake = Fake::default();
        let report = check(&snapshot(&[&old]), &snapshot(&[&yanked]), "owner", &fake);
        assert_eq!(
            (report.kind, report.verdict()),
            (Some(ChangeKind::Yank), Verdict::Pass)
        );
        let report = check(&snapshot(&[&yanked]), &snapshot(&[&old]), "owner", &fake);
        assert_eq!(
            (report.kind, report.verdict()),
            (Some(ChangeKind::Unyank), Verdict::Pass)
        );
        let report = check(&snapshot(&[&old]), &snapshot(&[&yanked]), "other", &fake);
        assert_eq!(report.verdict(), Verdict::Reject);

        let mut both = yanked.clone();
        both.get_mut(&"1.1.0".parse().unwrap()).unwrap().yanked = true;
        let report = check(&snapshot(&[&old]), &snapshot(&[&both]), "owner", &fake);
        assert!(report.problems[0].contains("flips `yanked` on 2 versions"));
    }

    #[test]
    fn mixed_and_multi_package_changes_are_rejected() {
        let fake = Fake::default();
        let old = entry("stats", &[("1.0.0", false)]);
        let mut mixed = old.clone();
        mixed.description = Some("new".into());
        mixed.get_mut(&"1.0.0".parse().unwrap()).unwrap().yanked = true;
        let report = check(&snapshot(&[&old]), &snapshot(&[&mixed]), "owner", &fake);
        assert!(
            report.problems[0].contains("mixes several kinds of change (metadata, yank)"),
            "{:?}",
            report.problems
        );

        let other = entry("splines", &[]);
        let mut other2 = other.clone();
        other2.description = Some("x".into());
        let report = check(
            &snapshot(&[&old, &other]),
            &snapshot(&[&mixed, &other2]),
            "owner",
            &fake,
        );
        assert!(
            report.problems[0].starts_with("changes 2 packages at once"),
            "{:?}",
            report.problems
        );

        let mut head = snapshot(&[&mixed]);
        head.files.insert("POLICY.md".into(), "x".into());
        let report = check(&snapshot(&[&old]), &head, "owner", &fake);
        assert!(
            report.problems[0].starts_with("mixes a policy change"),
            "{:?}",
            report.problems
        );

        let mut head = snapshot(&[&old]);
        head.files.insert("src/evil.sh".into(), "x".into());
        let report = check(&snapshot(&[&old]), &head, "owner", &fake);
        assert!(
            report.problems[0].contains("`src/evil.sh`"),
            "{:?}",
            report.problems
        );
    }

    #[test]
    fn hand_formatted_entries_are_rejected() {
        let old = entry("stats", &[("1.0.0", false)]);
        let mut new = old.clone();
        new.description = Some("Stats".into());
        let mut head = snapshot(&[&new]);
        let text = head.files.get_mut("packages/stats.toml").unwrap();
        *text = text.replace("description = ", "description   = ");
        let report = check(&snapshot(&[&old]), &head, "owner", &Fake::default());
        assert!(
            report.problems[0].contains("is not in canonical form"),
            "{:?}",
            report.problems
        );
    }

    #[test]
    fn registration_needs_a_maintainer_and_a_suite_that_runs() {
        let tmp = tempfile::tempdir().unwrap();
        let commit = "f".repeat(40);
        let (fake, _) = world(tmp.path(), "", "0.1.0", &commit);
        let existing = entry("stats", &[]);
        let mut new = entry("stat", &[]);
        new.name = "stat".into();
        // `stat` is one edit from `stats`, and its repo's manifest says `stats`.
        let report = check(
            &snapshot(&[&existing]),
            &snapshot(&[&existing, &new]),
            "bot",
            &fake,
        );
        assert_eq!(report.kind, Some(ChangeKind::Registration));
        assert!(report.flags[0].contains("one edit away from the registered `stats`"));
        assert!(
            report.problems[0].contains("names the package `stats`, not `stat`"),
            "{:?}",
            report.problems
        );

        let base = snapshot(&[]);
        let fresh = entry("stats", &[]);
        let report = check(&base, &snapshot(&[&fresh]), "bot", &fake);
        assert_eq!(report.problems, Vec::<String>::new());
        assert_eq!(report.verdict(), Verdict::NeedsMaintainer);
        assert_eq!(report.exit_code(), EXIT_NEEDS_MAINTAINER);
        assert!(report.render().contains("requires maintainer approval"));

        let with_version = entry("stats", &[("1.0.0", false)]);
        let report = check(&base, &snapshot(&[&with_version]), "bot", &fake);
        assert!(report
            .problems
            .iter()
            .any(|p| p.contains("adds the name only")));
    }

    #[test]
    fn name_rules_for_registration() {
        let reserved: BTreeSet<String> = ["jax".into(), "stan".into()].into();
        let existing: BTreeSet<String> = ["splines".into()].into();
        let problems = |n: &str| name_rules(n, &reserved, &existing).0;
        assert!(problems("gaussian").is_empty());
        assert!(problems("jax")[0].contains("reserved"));
        assert!(problems("ab")[0].contains("shorter than 3"));
        assert!(problems("Stats").iter().any(|p| p.contains("lower case")));
        assert!(problems("my-pkg")[0].contains("must start with a letter"));
        assert_eq!(name_rules("spline", &reserved, &existing).1.len(), 1);
        assert!(name_rules("splinez2", &reserved, &existing).1.is_empty());
    }

    #[test]
    fn ownership_and_policy_need_a_maintainer() {
        let fake = Fake::default();
        let old = entry("stats", &[]);
        let mut moved = old.clone();
        moved.owners.push("second".into());
        let report = check(&snapshot(&[&old]), &snapshot(&[&moved]), "anyone", &fake);
        assert_eq!(
            (report.kind, report.verdict()),
            (Some(ChangeKind::Ownership), Verdict::NeedsMaintainer)
        );

        let base = snapshot(&[&old]);
        let mut head = base.clone();
        head.files.insert(
            RESERVED_NAMES_FILE.into(),
            "laplace\nstan\njax\nnumpy\n".into(),
        );
        head.files.insert(
            ".github/workflows/check.yml".into(),
            "on: pull_request\n".into(),
        );
        head.files.insert("LICENSE".into(), "MIT License\n".into());
        let report = check(&base, &head, "anyone", &fake);
        assert_eq!(
            (report.kind, report.verdict()),
            (Some(ChangeKind::Policy), Verdict::NeedsMaintainer)
        );
    }

    #[test]
    fn licenses_are_checked_against_the_accepted_list() {
        let ids: BTreeSet<String> =
            ["MIT".into(), "Apache-2.0".into(), "GPL-3.0-or-later".into()].into();
        assert!(license_problems("MIT", &ids).is_empty());
        assert!(license_problems("(MIT OR Apache-2.0)", &ids).is_empty());
        assert!(license_problems("GPL-3.0-or-later WITH Classpath-exception-2.0", &ids).is_empty());
        assert_eq!(license_problems("MIT AND WTFPL", &ids).len(), 1);
        assert!(license_problems("MIT OR", &ids)[0].contains("not an SPDX expression"));
    }

    #[test]
    fn edit_distances() {
        assert_eq!(edit_distance("stats", "stats"), 0);
        assert_eq!(edit_distance("stats", "stat"), 1);
        assert_eq!(edit_distance("stats", "statz"), 1);
        assert_eq!(edit_distance("stats", "tsats"), 2);
        assert_eq!(edit_distance("", "abc"), 3);
    }

    #[test]
    fn new_entry_writes_a_canonical_file_and_refuses_bad_names() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join(RESERVED_NAMES_FILE), RESERVED).unwrap();
        std::fs::create_dir(tmp.path().join(PACKAGES_DIR)).unwrap();
        let e = entry("stats", &[]);
        let path = new_entry(tmp.path(), &e).unwrap();
        assert_eq!(std::fs::read_to_string(path).unwrap(), e.to_toml());
        assert!(new_entry(tmp.path(), &e)
            .unwrap_err()
            .contains("already registered"));
        let mut bad = entry("stan", &[]);
        bad.name = "stan".into();
        assert!(new_entry(tmp.path(), &bad)
            .unwrap_err()
            .contains("reserved"));
    }
}
