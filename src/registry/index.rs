//! The registry index: one TOML file per registered package,
//! `packages/<name>.toml`, in the index repository
//! (`github.com/laplace-lang/laplace-registry`).
//!
//! ```toml
//! name = "stats"
//! repo = "https://github.com/someone/laplace-stats"
//! subdir = "stats"
//! owners = ["github-handle-a"]
//! license = "MIT"
//! authors = ["A. Person"]
//! description = "Common statistical helper functions"
//! registered = { issue = 12, date = "2027-01-15" }
//!
//! [[version]]
//! version = "1.0.0"
//! tag = "v1.0.0"
//! commit = "0123456789abcdef0123456789abcdef01234567"
//! checksum = "sha256:<64 hex digits>"
//! laplace = ">=0.3"
//! yanked = false
//!
//! [version.dependencies]
//! dist = "^1.0"
//! ```
//!
//! This module parses, validates and writes those files, and reads them from
//! a directory it is given. It fetches nothing.
//!
//! - **Reading ignores keys it does not know**, like `PackageManifest`, so
//!   an older compiler can read an index that a newer one extended. Every key
//!   it does know is validated strictly.
//! - **Writing is canonical** ([`IndexEntry::to_toml`]): fixed key order,
//!   versions ascending, `yanked` always written. Publishing a version adds
//!   one block at the end; yanking flips one word. That is what keeps index
//!   pull requests reviewable.
//! - The top-level `license`, `authors`, `description` and `credits` mirror
//!   the latest published version's manifest. Per-version metadata is not
//!   stored: the manifest at the recorded commit is the record.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use semver::{Version, VersionReq};
use serde::Deserialize;
use thiserror::Error;

use crate::manifest::{self, PackageKind};

/// The directory, inside the index repository, holding one file per package.
pub const PACKAGES_DIR: &str = "packages";

/// One registered package.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexEntry {
    pub name: String,
    /// The package's source repository. Versions are fetched from it by
    /// commit.
    pub repo: String,
    /// Where the package's `laplace.toml` sits inside `repo`.
    pub subdir: Option<String>,
    /// GitHub handles allowed to publish and yank. At least one.
    pub owners: Vec<String>,
    pub license: Option<String>,
    pub authors: Vec<String>,
    pub description: Option<String>,
    pub credits: Vec<String>,
    pub registered: Registration,
    /// Sorted ascending, no duplicates.
    versions: Vec<IndexVersion>,
}

/// The registration that admitted the name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Registration {
    /// The issue number in the index repository.
    pub issue: u64,
    /// `YYYY-MM-DD`.
    pub date: String,
}

/// One published version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexVersion {
    pub version: Version,
    pub tag: String,
    /// The 40-hex commit `tag` pointed to at publish time. Fetching is by
    /// commit, so a moved tag cannot change what installs.
    pub commit: String,
    /// The same `sha256:` checksum a lock entry records.
    pub checksum: String,
    /// The package manifest's `laplace` requirement, if it set one.
    pub laplace: Option<String>,
    pub kind: PackageKind,
    pub yanked: bool,
    /// Package name to version range. Ranges only: a registry package may
    /// depend only on registry packages.
    pub dependencies: BTreeMap<String, String>,
}

#[derive(Debug, Error, PartialEq, Eq)]
#[error("{}: {message}{}", path.display(), help.as_ref().map(|h| format!("\n  help: {h}")).unwrap_or_default())]
pub struct IndexError {
    pub path: PathBuf,
    pub message: String,
    pub help: Option<String>,
}

// -- reading --------------------------------------------------------------

#[derive(Deserialize)]
struct RawEntry {
    name: String,
    repo: String,
    #[serde(default)]
    subdir: Option<String>,
    #[serde(default)]
    owners: Vec<String>,
    #[serde(default)]
    license: Option<String>,
    #[serde(default)]
    authors: Vec<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    credits: Vec<String>,
    registered: RawRegistration,
    #[serde(default, rename = "version")]
    versions: Vec<RawVersion>,
}

#[derive(Deserialize)]
struct RawRegistration {
    issue: u64,
    date: String,
}

#[derive(Deserialize)]
struct RawVersion {
    version: String,
    tag: String,
    commit: String,
    checksum: String,
    #[serde(default)]
    laplace: Option<String>,
    #[serde(default)]
    kind: PackageKind,
    #[serde(default)]
    yanked: bool,
    #[serde(default)]
    dependencies: BTreeMap<String, toml::Value>,
}

/// Parse the text of `packages/<name>.toml`. `path` names the file in
/// errors, and its stem is the name the file must declare.
pub fn parse(path: &Path, text: &str) -> Result<IndexEntry, IndexError> {
    let fail = |message: String, help: Option<String>| IndexError {
        path: path.to_path_buf(),
        message,
        help,
    };
    let raw: RawEntry = toml::from_str(text).map_err(|e| fail(e.to_string(), None))?;

    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned());
    if stem.as_deref() != Some(raw.name.as_str()) {
        return Err(fail(
            format!(
                "declares `name = \"{}\"`, but an index file must be named after its package",
                raw.name
            ),
            Some(format!("rename the file to {}.toml", raw.name)),
        ));
    }
    check_name(&raw.name, "the package").map_err(|m| fail(m, None))?;
    if raw.repo.trim().is_empty() {
        return Err(fail("`repo` is empty".into(), None));
    }
    if let Some(subdir) = &raw.subdir {
        manifest::validate_subdir(subdir)
            .map_err(|reason| fail(format!("`subdir = \"{subdir}\"` {reason}"), None))?;
    }
    if raw.owners.is_empty() {
        return Err(fail(
            "`owners` is empty; a registered package has at least one owner".into(),
            None,
        ));
    }
    if let Some(bad) = raw.owners.iter().find(|o| !is_github_handle(o)) {
        return Err(fail(
            format!("owner `{bad}` is not a GitHub handle"),
            Some("a handle is letters, digits and single `-`, without the `@`".into()),
        ));
    }
    if raw.registered.issue == 0 {
        return Err(fail(
            "`registered.issue` must be an issue number".into(),
            None,
        ));
    }
    if !is_date(&raw.registered.date) {
        return Err(fail(
            format!(
                "`registered.date = \"{}\"` is not a YYYY-MM-DD date",
                raw.registered.date
            ),
            None,
        ));
    }

    let mut versions = Vec::with_capacity(raw.versions.len());
    for v in raw.versions {
        let version = parse_version(&raw.name, v).map_err(|(m, h)| fail(m, h))?;
        if versions
            .iter()
            .any(|seen: &IndexVersion| seen.version == version.version)
        {
            return Err(fail(
                format!("version {} is listed twice", version.version),
                None,
            ));
        }
        versions.push(version);
    }
    versions.sort_by(|a, b| a.version.cmp(&b.version));

    Ok(IndexEntry {
        name: raw.name,
        repo: raw.repo,
        subdir: raw.subdir,
        owners: raw.owners,
        license: raw.license,
        authors: raw.authors,
        description: raw.description,
        credits: raw.credits,
        registered: Registration {
            issue: raw.registered.issue,
            date: raw.registered.date,
        },
        versions,
    })
}

fn parse_version(package: &str, v: RawVersion) -> Result<IndexVersion, (String, Option<String>)> {
    let version = Version::parse(&v.version).map_err(|e| {
        (
            format!("`version = \"{}\"` is not a version: {e}", v.version),
            None,
        )
    })?;
    let at = |what: String| (format!("version {version}: {what}"), None);
    if v.tag.trim().is_empty() {
        return Err(at("`tag` is empty".into()));
    }
    if !(v.commit.len() == 40
        && v.commit
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
    {
        return Err(at(format!(
            "`commit = \"{}\"` is not a full 40-character lowercase hex commit id",
            v.commit
        )));
    }
    let hex = v.checksum.strip_prefix("sha256:").unwrap_or("");
    if !(hex.len() == 64 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))) {
        return Err(at(format!(
            "`checksum = \"{}\"` is not `sha256:` and 64 lowercase hex digits",
            v.checksum
        )));
    }
    if let Some(range) = &v.laplace {
        VersionReq::parse(range).map_err(|e| {
            at(format!(
                "`laplace = \"{range}\"` is not a version range: {e}"
            ))
        })?;
    }
    let mut dependencies = BTreeMap::new();
    for (name, value) in v.dependencies {
        check_name(&name, "a dependency").map_err(at)?;
        if name == package {
            return Err(at(format!("`{package}` depends on itself")));
        }
        let toml::Value::String(range) = value else {
            return Err((
                format!(
                    "version {version}: dependency `{name}` is not a version range; a registry \
                     package may depend only on other registry packages, by range"
                ),
                Some(format!(
                    "write `{name} = \"^1.0\"`; git and path sources are not allowed"
                )),
            ));
        };
        VersionReq::parse(&range).map_err(|e| {
            at(format!(
                "dependency `{name} = \"{range}\"` is not a version range: {e}"
            ))
        })?;
        dependencies.insert(name, range);
    }
    Ok(IndexVersion {
        version,
        tag: v.tag,
        commit: v.commit,
        checksum: v.checksum,
        laplace: v.laplace,
        kind: v.kind,
        yanked: v.yanked,
        dependencies,
    })
}

/// A registered name: a valid package name, in lower case.
fn check_name(name: &str, what: &str) -> Result<(), String> {
    if !manifest::is_valid_package_name(name) {
        return Err(format!(
            "{what} name `{name}` is invalid: {}",
            manifest::PACKAGE_NAME_RULE
        ));
    }
    if name.bytes().any(|b| b.is_ascii_uppercase()) {
        return Err(format!(
            "{what} name `{name}` has upper-case letters; registered names are lower case"
        ));
    }
    Ok(())
}

/// GitHub's rule: alphanumerics and single hyphens, not at either end, at
/// most 39 characters.
fn is_github_handle(handle: &str) -> bool {
    !handle.is_empty()
        && handle.len() <= 39
        && handle
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        && !handle.starts_with('-')
        && !handle.ends_with('-')
        && !handle.contains("--")
}

fn is_date(date: &str) -> bool {
    let parts: Vec<&str> = date.split('-').collect();
    let [y, m, d] = parts.as_slice() else {
        return false;
    };
    let digits = |s: &str, n: usize| s.len() == n && s.bytes().all(|b| b.is_ascii_digit());
    digits(y, 4)
        && digits(m, 2)
        && digits(d, 2)
        && (1..=12).contains(&m.parse::<u32>().unwrap())
        && (1..=31).contains(&d.parse::<u32>().unwrap())
}

// -- the entry --------------------------------------------------------------

impl IndexEntry {
    /// A newly registered package, with no versions yet.
    pub fn new(name: &str, repo: &str, owners: Vec<String>, registered: Registration) -> Self {
        IndexEntry {
            name: name.to_string(),
            repo: repo.to_string(),
            subdir: None,
            owners,
            license: None,
            authors: Vec::new(),
            description: None,
            credits: Vec::new(),
            registered,
            versions: Vec::new(),
        }
    }

    /// The versions, ascending; yanked ones only if asked for.
    pub fn versions(&self, include_yanked: bool) -> impl Iterator<Item = &IndexVersion> {
        self.versions
            .iter()
            .filter(move |v| include_yanked || !v.yanked)
    }

    pub fn get(&self, version: &Version) -> Option<&IndexVersion> {
        self.versions.iter().find(|v| &v.version == version)
    }

    pub fn get_mut(&mut self, version: &Version) -> Option<&mut IndexVersion> {
        self.versions.iter_mut().find(|v| &v.version == version)
    }

    /// The highest version, yanked ones only if asked for.
    pub fn latest(&self, include_yanked: bool) -> Option<&IndexVersion> {
        self.versions(include_yanked).last()
    }

    /// Add a version, keeping the list sorted. `Err(version)` if it is
    /// already there: a published version is never replaced.
    pub fn add_version(&mut self, version: IndexVersion) -> Result<(), Version> {
        if self.get(&version.version).is_some() {
            return Err(version.version);
        }
        let at = self
            .versions
            .partition_point(|v| v.version < version.version);
        self.versions.insert(at, version);
        Ok(())
    }

    /// The canonical text of the file: fixed key order, versions ascending,
    /// optional keys left out when unset, `yanked` always written.
    pub fn to_toml(&self) -> String {
        let mut out = String::new();
        let mut key = |k: &str, v: String| out.push_str(&format!("{k} = {v}\n"));
        key("name", string(&self.name));
        key("repo", string(&self.repo));
        if let Some(subdir) = &self.subdir {
            key("subdir", string(subdir));
        }
        key("owners", array(&self.owners));
        if let Some(license) = &self.license {
            key("license", string(license));
        }
        if !self.authors.is_empty() {
            key("authors", array(&self.authors));
        }
        if let Some(description) = &self.description {
            key("description", string(description));
        }
        if !self.credits.is_empty() {
            key("credits", array(&self.credits));
        }
        key(
            "registered",
            format!(
                "{{ issue = {}, date = {} }}",
                self.registered.issue,
                string(&self.registered.date)
            ),
        );
        for v in &self.versions {
            out.push_str("\n[[version]]\n");
            out.push_str(&format!("version = {}\n", string(&v.version.to_string())));
            out.push_str(&format!("tag = {}\n", string(&v.tag)));
            out.push_str(&format!("commit = {}\n", string(&v.commit)));
            out.push_str(&format!("checksum = {}\n", string(&v.checksum)));
            if let Some(laplace) = &v.laplace {
                out.push_str(&format!("laplace = {}\n", string(laplace)));
            }
            if !v.kind.is_functions() {
                out.push_str(&format!("kind = \"{}\"\n", v.kind.as_str()));
            }
            out.push_str(&format!("yanked = {}\n", v.yanked));
            if !v.dependencies.is_empty() {
                out.push_str("\n[version.dependencies]\n");
                for (name, range) in &v.dependencies {
                    out.push_str(&format!("{} = {}\n", bare_key(name), string(range)));
                }
            }
        }
        out
    }
}

/// A TOML string, always a basic (double-quoted) one.
fn string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c if c.is_control() => out.push_str(&format!("\\u{:04X}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn array(items: &[String]) -> String {
    let inner: Vec<String> = items.iter().map(|s| string(s)).collect();
    format!("[{}]", inner.join(", "))
}

/// A valid package name is always a valid bare key; anything else is
/// quoted, so the writer never produces invalid TOML.
fn bare_key(name: &str) -> String {
    if !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        name.to_string()
    } else {
        string(name)
    }
}

// -- reading from a directory ----------------------------------------------

/// The file an entry lives in: `<root>/packages/<name>.toml`.
pub fn entry_path(root: &Path, name: &str) -> PathBuf {
    root.join(PACKAGES_DIR).join(format!("{name}.toml"))
}

/// Read one package's entry from the index checked out at `root`. `None`
/// when the name is not registered (including any name that is not lower
/// case, which no registered name is).
pub fn read_entry(root: &Path, name: &str) -> Result<Option<IndexEntry>, IndexError> {
    if check_name(name, "the package").is_err() {
        return Ok(None);
    }
    let path = entry_path(root, name);
    match fs::read_to_string(&path) {
        Ok(text) => parse(&path, &text).map(Some),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(IndexError {
            path,
            message: format!("cannot be read: {e}"),
            help: None,
        }),
    }
}

/// Every registered name in the index at `root`, sorted.
pub fn list_names(root: &Path) -> Result<Vec<String>, IndexError> {
    let dir = root.join(PACKAGES_DIR);
    let entries = fs::read_dir(&dir).map_err(|e| IndexError {
        path: dir.clone(),
        message: format!("cannot be read: {e}"),
        help: Some("is this a laplace registry index checkout?".into()),
    })?;
    let mut names: Vec<String> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("toml"))
        .filter_map(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned()))
        .collect();
    names.sort();
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;

    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
    const SUM: &str = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    /// The canonical form, exactly as `to_toml` writes it.
    fn canonical() -> String {
        format!(
            "name = \"stats\"\n\
             repo = \"https://github.com/someone/laplace-stats\"\n\
             subdir = \"stats\"\n\
             owners = [\"handle-a\", \"handle-b\"]\n\
             license = \"MIT\"\n\
             authors = [\"A. Person\"]\n\
             description = \"Common statistical helper functions\"\n\
             credits = [\"Ported from R's stats package\"]\n\
             registered = {{ issue = 12, date = \"2027-01-15\" }}\n\
             \n\
             [[version]]\n\
             version = \"1.0.0\"\n\
             tag = \"v1.0.0\"\n\
             commit = \"{COMMIT}\"\n\
             checksum = \"{SUM}\"\n\
             yanked = false\n\
             \n\
             [[version]]\n\
             version = \"1.1.0\"\n\
             tag = \"v1.1.0\"\n\
             commit = \"{COMMIT}\"\n\
             checksum = \"{SUM}\"\n\
             laplace = \">=0.3\"\n\
             yanked = true\n\
             \n\
             [version.dependencies]\n\
             dist = \"^1.0\"\n\
             gps = \">=0.2, <0.4\"\n"
        )
    }

    fn path() -> PathBuf {
        PathBuf::from("packages/stats.toml")
    }

    fn entry() -> IndexEntry {
        parse(&path(), &canonical()).unwrap()
    }

    fn version(v: &str) -> IndexVersion {
        IndexVersion {
            version: Version::parse(v).unwrap(),
            tag: format!("v{v}"),
            commit: COMMIT.into(),
            checksum: SUM.into(),
            laplace: None,
            kind: PackageKind::Functions,
            yanked: false,
            dependencies: BTreeMap::new(),
        }
    }

    #[test]
    fn the_canonical_form_round_trips_byte_for_byte() {
        let e = entry();
        assert_eq!(e.to_toml(), canonical());
        assert_eq!(parse(&path(), &e.to_toml()).unwrap(), e);
        assert_eq!(e.subdir.as_deref(), Some("stats"));
        assert_eq!(
            e.registered,
            Registration {
                issue: 12,
                date: "2027-01-15".into()
            }
        );
        let v = e.get(&Version::new(1, 1, 0)).unwrap();
        assert!(v.yanked);
        assert_eq!(v.dependencies["gps"], ">=0.2, <0.4");
    }

    #[test]
    fn any_order_reads_and_writes_back_canonically() {
        // Versions out of order, keys shuffled, an unknown key from a newer
        // compiler: all fine, and the output is the canonical form.
        let shuffled = format!(
            "registered = {{ date = \"2027-01-15\", issue = 12 }}\n\
             future_key = \"ignored\"\n\
             credits = [\"Ported from R's stats package\"]\n\
             description = \"Common statistical helper functions\"\n\
             authors = [\"A. Person\"]\n\
             license = \"MIT\"\n\
             owners = [\"handle-a\", \"handle-b\"]\n\
             subdir = \"stats\"\n\
             repo = \"https://github.com/someone/laplace-stats\"\n\
             name = \"stats\"\n\
             \n\
             [[version]]\n\
             yanked = true\n\
             laplace = \">=0.3\"\n\
             checksum = \"{SUM}\"\n\
             commit = \"{COMMIT}\"\n\
             tag = \"v1.1.0\"\n\
             version = \"1.1.0\"\n\
             [version.dependencies]\n\
             gps = \">=0.2, <0.4\"\n\
             dist = \"^1.0\"\n\
             \n\
             [[version]]\n\
             version = \"1.0.0\"\n\
             tag = \"v1.0.0\"\n\
             commit = \"{COMMIT}\"\n\
             checksum = \"{SUM}\"\n"
        );
        assert_eq!(parse(&path(), &shuffled).unwrap().to_toml(), canonical());
    }

    #[test]
    fn optional_keys_are_left_out_and_kernels_are_marked() {
        let mut e = IndexEntry::new(
            "stats",
            "https://example.com/stats",
            vec!["me".into()],
            Registration {
                issue: 1,
                date: "2027-02-01".into(),
            },
        );
        let mut v = version("0.1.0");
        v.kind = PackageKind::Kernels;
        e.add_version(v).unwrap();
        let text = e.to_toml();
        assert_eq!(
            text,
            format!(
                "name = \"stats\"\nrepo = \"https://example.com/stats\"\nowners = [\"me\"]\n\
                 registered = {{ issue = 1, date = \"2027-02-01\" }}\n\n[[version]]\n\
                 version = \"0.1.0\"\ntag = \"v0.1.0\"\ncommit = \"{COMMIT}\"\n\
                 checksum = \"{SUM}\"\nkind = \"kernels\"\nyanked = false\n"
            )
        );
        assert_eq!(parse(&path(), &text).unwrap(), e);
        // A model package (JAX step 7) the same way.
        let mut v = version("0.2.0");
        v.kind = PackageKind::Models;
        e.add_version(v).unwrap();
        let text = e.to_toml();
        assert!(
            text.ends_with("kind = \"models\"\nyanked = false\n"),
            "{text}"
        );
        assert_eq!(parse(&path(), &text).unwrap(), e);
    }

    #[test]
    fn strings_that_need_escaping_survive() {
        let mut e = entry();
        e.description = Some("Says \"hi\" \\ bye\twith a tab".into());
        e.authors = vec!["Zoë Ñandú <z@example.com>".into()];
        assert_eq!(parse(&path(), &e.to_toml()).unwrap(), e);
    }

    #[test]
    fn publishing_appends_one_block_and_yanking_flips_one_word() {
        let mut e = entry();
        let before = e.to_toml();
        e.add_version(version("1.2.0")).unwrap();
        let after = e.to_toml();
        assert!(
            after.starts_with(&before),
            "a new highest version goes at the end"
        );
        assert!(after[before.len()..].starts_with("\n[[version]]\nversion = \"1.2.0\"\n"));

        let before = e.to_toml();
        e.get_mut(&Version::new(1, 0, 0)).unwrap().yanked = true;
        let after = e.to_toml();
        let changed: Vec<(&str, &str)> = before
            .lines()
            .zip(after.lines())
            .filter(|(a, b)| a != b)
            .collect();
        assert_eq!(changed, vec![("yanked = false", "yanked = true")]);
    }

    #[test]
    fn a_published_version_is_never_replaced_and_order_is_kept() {
        let mut e = entry();
        assert_eq!(e.add_version(version("1.0.0")), Err(Version::new(1, 0, 0)));
        e.add_version(version("0.9.0")).unwrap();
        e.add_version(version("1.0.1")).unwrap();
        let order: Vec<String> = e.versions(true).map(|v| v.version.to_string()).collect();
        assert_eq!(order, ["0.9.0", "1.0.0", "1.0.1", "1.1.0"]);
    }

    #[test]
    fn yanked_versions_are_skipped_unless_asked_for() {
        let e = entry();
        let visible: Vec<String> = e.versions(false).map(|v| v.version.to_string()).collect();
        assert_eq!(visible, ["1.0.0"]);
        assert_eq!(e.versions(true).count(), 2);
        assert_eq!(e.latest(false).unwrap().version, Version::new(1, 0, 0));
        assert_eq!(e.latest(true).unwrap().version, Version::new(1, 1, 0));
        assert!(e.get(&Version::new(9, 0, 0)).is_none());
    }

    #[test]
    fn every_validation_error_names_its_problem() {
        let c = canonical();
        let cases: Vec<(String, &str)> = vec![
            (
                c.replace("name = \"stats\"", "name = \"other\""),
                "rename the file to other.toml",
            ),
            (
                c.replace("name = \"stats\"", "name = \"Stats\""),
                "must be named after its package",
            ),
            (
                c.replace(
                    "repo = \"https://github.com/someone/laplace-stats\"",
                    "repo = \" \"",
                ),
                "`repo` is empty",
            ),
            (
                c.replace("repo = \"https://github.com/someone/laplace-stats\"\n", ""),
                "missing field `repo`",
            ),
            (
                c.replace("subdir = \"stats\"", "subdir = \"../up\""),
                "`subdir = \"../up\"`",
            ),
            (
                c.replace("owners = [\"handle-a\", \"handle-b\"]", "owners = []"),
                "at least one owner",
            ),
            (
                c.replace("\"handle-b\"", "\"@handle-b\""),
                "owner `@handle-b` is not a GitHub handle",
            ),
            (
                c.replace("issue = 12", "issue = 0"),
                "must be an issue number",
            ),
            (
                c.replace("2027-01-15", "15/01/2027"),
                "is not a YYYY-MM-DD date",
            ),
            (
                c.replace("2027-01-15", "2027-13-01"),
                "is not a YYYY-MM-DD date",
            ),
            (
                c.replace("version = \"1.1.0\"", "version = \"1.1\""),
                "`version = \"1.1\"` is not a version",
            ),
            (
                c.replace("version = \"1.1.0\"", "version = \"1.0.0\""),
                "version 1.0.0 is listed twice",
            ),
            (
                c.replacen("tag = \"v1.0.0\"", "tag = \"\"", 1),
                "version 1.0.0: `tag` is empty",
            ),
            (
                c.replacen(COMMIT, "0123abc", 1),
                "is not a full 40-character lowercase hex commit id",
            ),
            (
                c.replacen(COMMIT, &COMMIT.to_uppercase(), 1),
                "lowercase hex commit id",
            ),
            (
                c.replacen(SUM, "sha1:abc", 1),
                "is not `sha256:` and 64 lowercase hex digits",
            ),
            (
                c.replace(">=0.3", "at least 0.3"),
                "`laplace = \"at least 0.3\"` is not a version range",
            ),
            (
                c.replace(
                    "dist = \"^1.0\"",
                    "dist = { git = \"https://x\", tag = \"1.0\" }",
                ),
                "a registry package may depend only on other registry packages",
            ),
            (
                c.replace("dist = \"^1.0\"", "dist = \"one\""),
                "dependency `dist = \"one\"` is not a version range",
            ),
            (
                c.replace("dist = \"^1.0\"", "Dist = \"^1.0\""),
                "dependency name `Dist` has upper-case letters",
            ),
            (
                c.replace("dist = \"^1.0\"", "\"a__b\" = \"^1.0\""),
                "dependency name `a__b` is invalid",
            ),
            (
                c.replace("dist = \"^1.0\"", "stats = \"^1.0\""),
                "`stats` depends on itself",
            ),
            (
                c.replace("yanked = true", "yanked = \"yes\""),
                "invalid type",
            ),
            (
                c.replace("yanked = true", "yanked = true\nkind = \"widgets\""),
                "unknown variant",
            ),
        ];
        for (text, expected) in cases {
            let err = parse(&path(), &text).unwrap_err().to_string();
            assert!(err.contains(expected), "expected {expected:?} in:\n{err}");
            assert!(err.starts_with("packages/stats.toml: "), "{err}");
        }
        // A lower-case rule on the file name too.
        let upper = c.replace("name = \"stats\"", "name = \"Stats\"");
        let err = parse(Path::new("packages/Stats.toml"), &upper).unwrap_err();
        assert!(
            err.message.contains("upper-case letters"),
            "{}",
            err.message
        );
    }

    #[test]
    fn the_git_dependency_error_says_how_to_fix_it() {
        let text = canonical().replace("dist = \"^1.0\"", "dist = { path = \"../dist\" }");
        let err = parse(&path(), &text).unwrap_err();
        assert_eq!(
            err.help.as_deref(),
            Some("write `dist = \"^1.0\"`; git and path sources are not allowed")
        );
    }

    #[test]
    fn entries_are_read_from_an_index_checkout() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join(PACKAGES_DIR);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("stats.toml"), canonical()).unwrap();
        fs::write(dir.join("README.md"), "not an entry").unwrap();
        let gps = IndexEntry::new(
            "gps",
            "https://example.com/gps",
            vec!["me".into()],
            Registration {
                issue: 3,
                date: "2027-01-02".into(),
            },
        );
        fs::write(entry_path(tmp.path(), "gps"), gps.to_toml()).unwrap();

        assert_eq!(list_names(tmp.path()).unwrap(), ["gps", "stats"]);
        assert_eq!(read_entry(tmp.path(), "stats").unwrap(), Some(entry()));
        assert_eq!(read_entry(tmp.path(), "gps").unwrap(), Some(gps));
        assert_eq!(read_entry(tmp.path(), "nope").unwrap(), None);
        assert_eq!(read_entry(tmp.path(), "Stats").unwrap(), None);
        assert_eq!(read_entry(tmp.path(), "../etc").unwrap(), None);
        assert!(list_names(&tmp.path().join("missing")).is_err());

        fs::write(dir.join("stats.toml"), "name = 1").unwrap();
        let err = read_entry(tmp.path(), "stats").unwrap_err();
        assert!(err.path.ends_with("packages/stats.toml"));
    }

    #[test]
    fn handles_and_dates() {
        for ok in ["a", "mlatinov", "laplace-lang", "a1-b2"] {
            assert!(is_github_handle(ok), "{ok}");
        }
        for bad in ["", "-a", "a-", "a--b", "a_b", "@a", &"x".repeat(40)] {
            assert!(!is_github_handle(bad), "{bad}");
        }
        assert!(is_date("2027-01-15"));
        for bad in [
            "2027-1-15",
            "2027-01-32",
            "2027-00-10",
            "27-01-15",
            "2027/01/15",
        ] {
            assert!(!is_date(bad), "{bad}");
        }
    }
}
