//! `laplace publish` and `laplace yank`: record a package release in the
//! index, or flip a version's yanked flag, through a pull request.
//!
//! `publish` does not tag: `laplace release` does that, and `publish` runs
//! after it. Split like `release`: [`plan`] checks everything and computes
//! the new `[[version]]`, changing nothing but a scratch checkout; the CLI
//! then runs the package's tests on that checkout; [`submit`] writes the
//! index change on a branch and opens the pull request with `gh`.
//!
//! Everything checked here is what index CI checks too (registry phase 8),
//! minus what needs a GitHub identity (ownership). Passing locally means
//! the pull request should pass.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use semver::{Version, VersionReq};
use thiserror::Error;

use super::index::{entry_path, IndexEntry, IndexVersion};
use super::sync::{Index, RegistryError};
use crate::manifest::{self, Dependency, ManifestError, PackageKind, PackageManifest};

#[derive(Debug, Error)]
pub enum PublishError {
    #[error(transparent)]
    Manifest(#[from] ManifestError),

    #[error(transparent)]
    Registry(#[from] RegistryError),

    #[error("{} is not inside a git repository", .0.display())]
    NotARepo(PathBuf),

    #[error(
        "no tag for {name} {version} on `{remote}` (looked for {})\n  help: `laplace release` \
         tags and pushes a package release; `laplace publish` records one that already exists",
        .tried.iter().map(|t| format!("`{t}`")).collect::<Vec<_>>().join(" and ")
    )]
    NoTag {
        name: String,
        version: String,
        remote: String,
        tried: Vec<String>,
    },

    #[error(
        "tag `{tag}` exists here but not on `{remote}`: the index records where people fetch \
         from, so the tag must be pushed first\n  help: git push {remote} {tag}"
    )]
    TagNotPushed { tag: String, remote: String },

    #[error("{name} {version} is not ready to publish:\n{}", .problems.iter().map(|p| format!("  - {p}")).collect::<Vec<_>>().join("\n"))]
    Invalid {
        name: String,
        version: String,
        problems: Vec<String>,
    },

    #[error("`{name}` is not in the package index {index}")]
    NotInIndex { name: String, index: String },

    #[error("{name} {version} is not in the package index {index}")]
    VersionNotInIndex {
        name: String,
        version: String,
        index: String,
    },

    #[error("{name} {version} is {state} -- nothing to change")]
    AlreadyInState {
        name: String,
        version: String,
        state: &'static str,
    },

    #[error("could not fetch {name} at {commit}: {message}")]
    Fetch {
        name: String,
        commit: String,
        message: String,
    },

    #[error("`{program} {args}` failed: {stderr}")]
    Command {
        program: &'static str,
        args: String,
        stderr: String,
    },

    #[error("could not run {program}: {source}")]
    Spawn {
        program: &'static str,
        #[source]
        source: std::io::Error,
    },

    #[error("{}: {source}", .path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

/// What `publish` found.
#[derive(Debug)]
pub enum Plan {
    /// The name is not registered: registration is a reviewed issue, not
    /// something `publish` can do.
    NotRegistered(RegistrationRequest),
    /// Every check passed; the tests are the CLI's to run.
    Ready(Box<Publish>),
}

/// The fields of the registration issue form, pre-filled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegistrationRequest {
    pub name: String,
    pub repo: String,
    pub subdir: Option<String>,
    pub license: Option<String>,
    pub authors: Vec<String>,
    pub description: Option<String>,
    /// The issue form's URL with every field as a query parameter, when the
    /// index is on GitHub.
    pub issue_url: Option<String>,
}

/// A package release ready to record.
#[derive(Debug)]
pub struct Publish {
    pub name: String,
    pub version: Version,
    pub kind: PackageKind,
    /// The repository as the index records it (credentials dropped, an
    /// ssh remote as its `https://` form).
    pub repo: String,
    pub subdir: Option<String>,
    /// The new `[[version]]`.
    pub record: IndexVersion,
    /// The entry before and after adding it.
    pub before: IndexEntry,
    pub after: IndexEntry,
    /// The package root inside a fresh checkout of the commit: what the
    /// tests run on, and what was checksummed.
    pub checkout: PathBuf,
}

/// Check that the release of the package in `package_dir` can be recorded
/// in `index`. `scratch` is a directory for the fresh checkout.
pub fn plan(package_dir: &Path, index: &Index, scratch: &Path) -> Result<Plan, PublishError> {
    let package_dir = package_dir
        .canonicalize()
        .map_err(|source| PublishError::Io {
            path: package_dir.to_path_buf(),
            source,
        })?;
    let local = manifest::read_package_manifest(&package_dir.join("laplace.toml"))?;
    let version = Version::parse(&local.version).map_err(|_| PublishError::Invalid {
        name: local.name.clone(),
        version: local.version.clone(),
        problems: vec!["laplace.toml's version is not a semver version".into()],
    })?;

    // -- where the package lives ------------------------------------------
    let top = git(&package_dir, &["rev-parse", "--show-toplevel"])
        .map_err(|_| PublishError::NotARepo(package_dir.clone()))?;
    let top = PathBuf::from(top)
        .canonicalize()
        .map_err(|source| PublishError::Io {
            path: package_dir.clone(),
            source,
        })?;
    let subdir = package_dir
        .strip_prefix(&top)
        .ok()
        .map(|rel| rel.to_string_lossy().replace('\\', "/"))
        .filter(|rel| !rel.is_empty());
    let remote = git(&top, &["symbolic-ref", "--quiet", "--short", "HEAD"])
        .ok()
        .and_then(|branch| git(&top, &["config", &format!("branch.{branch}.remote")]).ok())
        .unwrap_or_else(|| "origin".to_string());
    let remote_url = git(&top, &["remote", "get-url", &remote])?;
    let repo = crate::metadata::public_repository_url(&remote_url).unwrap_or(remote_url.clone());

    // -- the tag, on the remote -------------------------------------------
    let tried = vec![format!("v{version}"), version.to_string()];
    let remote_tags = remote_tags(&top, &remote)?;
    let found = tried
        .iter()
        .find_map(|t| remote_tags.get(t).map(|c| (t.clone(), c.clone())));
    let (tag, commit) = match found {
        Some(found) => found,
        None => {
            for t in &tried {
                if !git(&top, &["tag", "--list", t])?.is_empty() {
                    return Err(PublishError::TagNotPushed {
                        tag: t.clone(),
                        remote,
                    });
                }
            }
            return Err(PublishError::NoTag {
                name: local.name,
                version: version.to_string(),
                remote,
                tried,
            });
        }
    };

    // -- registered? ------------------------------------------------------
    let Some(entry) = index.entry(&local.name)? else {
        return Ok(Plan::NotRegistered(registration_request(
            &local,
            &repo,
            subdir.clone(),
            index.url(),
        )));
    };

    let mut problems = Vec::new();
    let same = super::same_repo(
        &repo,
        subdir.as_deref(),
        &entry.repo,
        entry.subdir.as_deref(),
    );
    if !same {
        problems.push(format!(
            "this repository ({}) is not the one `{}` is registered with ({}); a release can \
             only be published from the registered repository",
            describe(&repo, subdir.as_deref()),
            entry.name,
            describe(&entry.repo, entry.subdir.as_deref()),
        ));
    }
    if let Some(existing) = entry.get(&version) {
        problems.push(format!(
            "{} {version} is already in the index{} -- a published version is never replaced; \
             release a new version",
            entry.name,
            if existing.yanked { " (yanked)" } else { "" }
        ));
    }

    // -- a fresh checkout of the commit: what consumers will get ----------
    let checkout_root = scratch.join(format!("{}-{}", entry.name, &commit[..12]));
    if checkout_root.exists() {
        std::fs::remove_dir_all(&checkout_root).map_err(|source| PublishError::Io {
            path: checkout_root.clone(),
            source,
        })?;
    }
    std::fs::create_dir_all(scratch).map_err(|source| PublishError::Io {
        path: scratch.to_path_buf(),
        source,
    })?;
    let fetch_from = if same { &entry.repo } else { &remote_url };
    crate::resolve::fetch_commit(fetch_from, &commit, &checkout_root).map_err(|e| {
        PublishError::Fetch {
            name: entry.name.clone(),
            commit: commit.clone(),
            message: e.to_string(),
        }
    })?;
    let checkout = match &subdir {
        Some(subdir) => checkout_root.join(subdir),
        None => checkout_root.clone(),
    };
    // Checksummed before anything (the tests) can write into it.
    let checksum = crate::resolve::checksum_dir(&checkout).map_err(|e| PublishError::Fetch {
        name: entry.name.clone(),
        commit: commit.clone(),
        message: e.to_string(),
    })?;
    let released = manifest::read_package_manifest(&checkout.join("laplace.toml"))?;
    if released.name != local.name || released.version != local.version {
        problems.push(format!(
            "tag `{tag}` points at a commit whose laplace.toml says {} {}, not {} {}",
            released.name, released.version, local.name, local.version
        ));
    }

    problems.extend(dependency_problems(&released, index));
    problems.extend(metadata_problems(&released, &local, &tag));

    let record = IndexVersion {
        version: version.clone(),
        tag,
        commit,
        checksum,
        laplace: released.laplace.clone(),
        kind: released.kind,
        yanked: false,
        dependencies: released
            .dependencies
            .iter()
            .filter_map(|(name, dep)| dep.as_range().map(|r| (name.clone(), r.to_string())))
            .collect(),
    };
    if !problems.is_empty() {
        return Err(PublishError::Invalid {
            name: entry.name,
            version: version.to_string(),
            problems,
        });
    }
    let mut after = entry.clone();
    after
        .add_version(record.clone())
        .expect("checked above: the version is not in the index");
    Ok(Plan::Ready(Box::new(Publish {
        name: entry.name.clone(),
        version,
        kind: released.kind,
        repo,
        subdir,
        record,
        before: entry,
        after,
        checkout,
    })))
}

fn describe(repo: &str, subdir: Option<&str>) -> String {
    match subdir {
        Some(subdir) => format!("{repo}, directory `{subdir}`"),
        None => repo.to_string(),
    }
}

/// A registered package depends only on registered packages, by range,
/// and each range must be satisfiable by a published, non-yanked version.
fn dependency_problems(released: &PackageManifest, index: &Index) -> Vec<String> {
    let mut problems = Vec::new();
    for (name, dep) in &released.dependencies {
        let range = match dep {
            Dependency::Range(range) => range,
            Dependency::Git(_) | Dependency::Path(_) => {
                problems.push(format!(
                    "dependency `{name}` is a {} dependency; a registered package may depend \
                     only on registered packages, by version range",
                    if matches!(dep, Dependency::Git(_)) {
                        "git"
                    } else {
                        "path"
                    }
                ));
                continue;
            }
        };
        let req = match VersionReq::parse(range) {
            Ok(req) => req,
            Err(e) => {
                problems.push(format!("dependency `{name} = \"{range}\"`: {e}"));
                continue;
            }
        };
        match index.entry(name) {
            Ok(None) => problems.push(format!(
                "dependency `{name}` is not registered in the index; it has to be registered \
                 (and published) first"
            )),
            Ok(Some(dep_entry)) => {
                if !dep_entry.versions(false).any(|v| req.matches(&v.version)) {
                    problems.push(format!(
                        "dependency `{name} = \"{range}\"`: no published version of `{name}` \
                         matches it"
                    ));
                }
            }
            Err(e) => problems.push(format!("dependency `{name}`: {e}")),
        }
    }
    problems
}

/// What the index requires of the released manifest. That is the one at
/// `tag`, not the working copy: when only the working copy has what is
/// missing (added after the release), say so, since then the fix is a new
/// release rather than an edit.
fn metadata_problems(
    released: &PackageManifest,
    local: &PackageManifest,
    tag: &str,
) -> Vec<String> {
    let mut problems = Vec::new();
    let mut missing = Vec::new();
    match released.license.as_deref() {
        None => {
            problems.push(format!(
                "laplace.toml at tag `{tag}` has no `license`; the index requires one (an SPDX \
                 expression such as \"MIT\")"
            ));
            if local.license.is_some() {
                missing.push("`license`");
            }
        }
        Some(license) => {
            if let Err(e) = crate::metadata::validate_license(license) {
                problems.push(format!(
                    "`license = \"{license}\"` at tag `{tag}` is not an SPDX expression: {e}"
                ));
            }
        }
    }
    if released.authors.is_empty() {
        problems.push(format!(
            "laplace.toml at tag `{tag}` has no `authors`; the index requires at least one"
        ));
        if !local.authors.is_empty() {
            missing.push("`authors`");
        }
    }
    if !missing.is_empty() {
        problems.push(format!(
            "your working copy has {} now, but what gets published is what tag `{tag}` holds, \
             and a tag is not moved\n    help: release a new version that includes them, then \
             publish that: laplace release patch",
            missing.join(" and ")
        ));
    }
    problems
}

/// Tag name -> commit, as the remote advertises them. An annotated tag's
/// peeled (`^{}`) line names the commit and wins over the tag object.
fn remote_tags(cwd: &Path, remote: &str) -> Result<BTreeMap<String, String>, PublishError> {
    let mut tags = BTreeMap::new();
    let mut peeled = BTreeMap::new();
    for line in git(cwd, &["ls-remote", "--tags", remote])?.lines() {
        let Some((sha, name)) = line.split_once('\t') else {
            continue;
        };
        let Some(name) = name.strip_prefix("refs/tags/") else {
            continue;
        };
        match name.strip_suffix("^{}") {
            Some(name) => peeled.insert(name.to_string(), sha.to_string()),
            None => tags.insert(name.to_string(), sha.to_string()),
        };
    }
    tags.extend(peeled);
    Ok(tags)
}

/// `owner/repo` of a GitHub repository URL.
pub fn github_slug(url: &str) -> Option<String> {
    let normalized = super::normalize_repo_url(url);
    let slug = normalized.strip_prefix("https://github.com/")?;
    (slug.split('/').count() == 2).then(|| slug.to_string())
}

fn registration_request(
    local: &PackageManifest,
    repo: &str,
    subdir: Option<String>,
    index_url: &str,
) -> RegistrationRequest {
    let mut request = RegistrationRequest {
        name: local.name.clone(),
        repo: repo.to_string(),
        subdir,
        license: local.license.clone(),
        authors: local.authors.clone(),
        description: local.description.clone(),
        issue_url: None,
    };
    request.issue_url = github_slug(index_url).map(|slug| {
        let mut fields = vec![
            ("template", "register.yml".to_string()),
            ("name", request.name.clone()),
            ("repo", request.repo.clone()),
        ];
        let optional = [
            ("subdir", request.subdir.clone()),
            ("license", request.license.clone()),
            (
                "authors",
                (!request.authors.is_empty()).then(|| request.authors.join(", ")),
            ),
            ("description", request.description.clone()),
        ];
        fields.extend(optional.into_iter().filter_map(|(k, v)| v.map(|v| (k, v))));
        let query: Vec<String> = fields
            .iter()
            .map(|(k, v)| format!("{k}={}", percent_encode(v)))
            .collect();
        format!("https://github.com/{slug}/issues/new?{}", query.join("&"))
    });
    request
}

/// Percent-encode everything but RFC 3986's unreserved characters.
fn percent_encode(value: &str) -> String {
    let mut out = String::new();
    for b in value.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

// -- the pull request ---------------------------------------------------

/// One change to one index file, as a pull request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Submission {
    pub branch: String,
    pub title: String,
    pub body: String,
    /// `packages/<name>.toml`, relative to the index root.
    pub file: String,
    /// The file's new contents.
    pub contents: String,
    /// What to do by hand when `gh` is missing.
    pub manual: String,
}

/// How the tests went, for the pull request body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TestsRun {
    /// Ran and passed; every public function is covered.
    Passed { tests: usize },
    /// A kernel package's must-pass sampler tests passed.
    KernelsPassed { kernels: usize },
    /// A model package's tests passed on the JAX backend, every function
    /// covered.
    ModelsPassed,
    /// Not run locally (`--skip-tests`).
    Skipped,
}

pub fn publish_submission(p: &Publish, tests: &TestsRun) -> Submission {
    let r = &p.record;
    let mut body = format!(
        "Publish `{}` {}.\n\n- repository: {}\n",
        p.name,
        p.version,
        describe(&p.repo, p.subdir.as_deref())
    );
    body.push_str(&format!(
        "- tag: `{}`\n- commit: `{}`\n- checksum: `{}`\n",
        r.tag, r.commit, r.checksum
    ));
    if !p.kind.is_functions() {
        body.push_str(&format!("- kind: {}\n", p.kind.as_str()));
    }
    if let Some(laplace) = &r.laplace {
        body.push_str(&format!("- requires laplace `{laplace}`\n"));
    }
    if r.dependencies.is_empty() {
        body.push_str("- dependencies: none\n");
    } else {
        let deps: Vec<String> = r
            .dependencies
            .iter()
            .map(|(n, range)| format!("`{n} = \"{range}\"`"))
            .collect();
        body.push_str(&format!("- dependencies: {}\n", deps.join(", ")));
    }
    let tests = match tests {
        TestsRun::Passed { tests } => format!(
            "passed ({tests} test{}, every public function covered)",
            if *tests == 1 { "" } else { "s" }
        ),
        TestsRun::KernelsPassed { kernels } => format!(
            "must-pass sampler tests passed ({kernels} kernel{})",
            if *kernels == 1 { "" } else { "s" }
        ),
        TestsRun::ModelsPassed => {
            "model tests passed on the JAX backend, every function covered".to_string()
        }
        TestsRun::Skipped => "not run locally (--skip-tests); index CI runs them".to_string(),
    };
    body.push_str(&format!(
        "\nChecked by `laplace publish` (laplace {}) on a fresh checkout of the commit: \
         registered repository, new version, dependencies, license and authors, checksum. \
         Tests: {tests}.\n",
        crate::version::VERSION
    ));

    let contents = p.after.to_toml();
    let file = format!("packages/{}.toml", p.name);
    let block = contents
        .strip_prefix(p.before.to_toml().as_str())
        .unwrap_or(&contents);
    let manual = format!(
        "append this to {file} in a fork of the index, and open a pull request with the \
         title and body below:\n\n{}",
        block.trim_start_matches('\n')
    );
    Submission {
        branch: format!("publish-{}-{}", p.name, p.version),
        title: format!("publish {} {}", p.name, p.version),
        body,
        file,
        contents,
        manual,
    }
}

/// The yank (or, with `undo`, unyank) of `name@version`, checked against
/// the index.
pub fn yank_submission(
    index: &Index,
    name: &str,
    version: &Version,
    undo: bool,
) -> Result<Submission, PublishError> {
    let Some(mut entry) = index.entry(name)? else {
        return Err(PublishError::NotInIndex {
            name: name.to_string(),
            index: index.url().to_string(),
        });
    };
    let Some(v) = entry.get_mut(version) else {
        return Err(PublishError::VersionNotInIndex {
            name: name.to_string(),
            version: version.to_string(),
            index: index.url().to_string(),
        });
    };
    if v.yanked != undo {
        return Err(PublishError::AlreadyInState {
            name: name.to_string(),
            version: version.to_string(),
            state: if undo { "not yanked" } else { "already yanked" },
        });
    }
    v.yanked = !undo;
    let verb = if undo { "unyank" } else { "yank" };
    let file = format!("packages/{name}.toml");
    let body = if undo {
        format!(
            "Unyank `{name}` {version}: new dependencies may resolve to it again.\n\nRequested \
             with `laplace yank --undo` (laplace {}).\n",
            crate::version::VERSION
        )
    } else {
        format!(
            "Yank `{name}` {version}: new dependencies will no longer resolve to it. Projects \
             whose lock already pins it keep it; nothing is deleted.\n\nRequested with \
             `laplace yank` (laplace {}).\n",
            crate::version::VERSION
        )
    };
    let contents = entry.to_toml();
    Ok(Submission {
        branch: format!("{verb}-{name}-{version}"),
        title: format!("{verb} {name} {version}"),
        manual: format!(
            "in a fork of the index, set `yanked = {}` on version {version} in {file}, and \
             open a pull request with the title and body below",
            !undo
        ),
        body,
        file,
        contents,
    })
}

/// Write `submission` on a branch of a fresh clone of the index (under
/// `scratch`), push it, and open the pull request with `gh`. Returns what
/// `gh pr create` printed (the pull request's URL).
///
/// The branch is pushed to the index itself when that is allowed (a
/// maintainer, or a local index in tests); otherwise, for an index on
/// GitHub, to the user's fork (`gh repo fork`, created if needed).
pub fn submit(
    index_url: &str,
    submission: &Submission,
    scratch: &Path,
    gh: &Path,
) -> Result<String, PublishError> {
    let clone = scratch.join(format!("index-{}", submission.branch));
    if clone.exists() {
        std::fs::remove_dir_all(&clone).map_err(|source| PublishError::Io {
            path: clone.clone(),
            source,
        })?;
    }
    std::fs::create_dir_all(scratch).map_err(|source| PublishError::Io {
        path: scratch.to_path_buf(),
        source,
    })?;
    let clone_str = clone.to_string_lossy().into_owned();
    git(scratch, &["clone", "--quiet", index_url, &clone_str])?;
    let base = git(
        &clone,
        &["symbolic-ref", "--short", "refs/remotes/origin/HEAD"],
    )
    .ok()
    .and_then(|b| b.strip_prefix("origin/").map(str::to_string))
    .unwrap_or_else(|| "main".to_string());
    git(&clone, &["checkout", "--quiet", "-b", &submission.branch])?;
    let path = entry_path(
        &clone,
        submission
            .file
            .trim_start_matches("packages/")
            .trim_end_matches(".toml"),
    );
    std::fs::write(&path, &submission.contents).map_err(|source| PublishError::Io {
        path: path.clone(),
        source,
    })?;
    git(&clone, &["add", "--", &submission.file])?;
    git(&clone, &["commit", "--quiet", "-m", &submission.title])?;

    let slug = github_slug(index_url);
    let head = match git(&clone, &["push", "--quiet", "origin", &submission.branch]) {
        Ok(_) => submission.branch.clone(),
        Err(direct) => {
            let Some(slug) = &slug else {
                return Err(direct);
            };
            let login = run(gh, "gh", &["api", "user", "--jq", ".login"])?;
            run(gh, "gh", &["repo", "fork", slug, "--clone=false"])?;
            let repo_name = slug.rsplit('/').next().unwrap_or(slug);
            let fork = format!("https://github.com/{login}/{repo_name}.git");
            git(&clone, &["push", "--quiet", &fork, &submission.branch])?;
            format!("{login}:{}", submission.branch)
        }
    };
    let repo_arg = slug.unwrap_or_else(|| index_url.to_string());
    run(
        gh,
        "gh",
        &[
            "pr",
            "create",
            "--repo",
            &repo_arg,
            "--base",
            &base,
            "--head",
            &head,
            "--title",
            &submission.title,
            "--body",
            &submission.body,
        ],
    )
}

fn git(cwd: &Path, args: &[&str]) -> Result<String, PublishError> {
    let out = Command::new("git")
        .args(args)
        .current_dir(cwd)
        // Never wait for a password: a push without rights fails at once.
        .env("GIT_TERMINAL_PROMPT", "0")
        .output()
        .map_err(|source| PublishError::Spawn {
            program: "git",
            source,
        })?;
    if !out.status.success() {
        return Err(PublishError::Command {
            program: "git",
            args: args.join(" "),
            stderr: String::from_utf8_lossy(&out.stderr).trim().to_string(),
        });
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn run(program_path: &Path, program: &'static str, args: &[&str]) -> Result<String, PublishError> {
    let out = Command::new(program_path)
        .args(args)
        .output()
        .map_err(|source| PublishError::Spawn { program, source })?;
    if !out.status.success() {
        return Err(PublishError::Command {
            program,
            args: args.first().copied().unwrap_or_default().to_string(),
            stderr: String::from_utf8_lossy(&out.stderr).trim().to_string(),
        });
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn github_slugs() {
        assert_eq!(
            github_slug("https://github.com/laplace-lang/laplace-registry").as_deref(),
            Some("laplace-lang/laplace-registry")
        );
        assert_eq!(
            github_slug("git@github.com:laplace-lang/laplace-registry.git").as_deref(),
            Some("laplace-lang/laplace-registry")
        );
        assert_eq!(github_slug("/tmp/index.git"), None);
        assert_eq!(github_slug("https://gitlab.com/a/b"), None);
    }

    #[test]
    fn the_registration_url_carries_every_field_encoded() {
        let mut m = PackageManifest::new("stats", "1.0.0", vec![]);
        m.license = Some("MIT OR Apache-2.0".into());
        m.authors = vec!["A. Person".into(), "B".into()];
        m.description = Some("Stats & more".into());
        let r = registration_request(
            &m,
            "https://github.com/someone/stats",
            Some("lib".into()),
            "https://github.com/laplace-lang/laplace-registry",
        );
        assert_eq!(
            r.issue_url.as_deref(),
            Some(
                "https://github.com/laplace-lang/laplace-registry/issues/new?\
                 template=register.yml&name=stats&repo=https%3A%2F%2Fgithub.com%2Fsomeone%2Fstats\
                 &subdir=lib&license=MIT%20OR%20Apache-2.0&authors=A.%20Person%2C%20B\
                 &description=Stats%20%26%20more"
            )
        );
        let r = registration_request(&m, "/x", None, "/tmp/index.git");
        assert_eq!(r.issue_url, None);
    }

    #[test]
    fn metadata_is_required() {
        let m = PackageManifest::new("stats", "1.0.0", vec![]);
        let problems = metadata_problems(&m, &m, "v1.0.0");
        assert_eq!(problems.len(), 2, "{problems:?}");
        assert!(
            problems[0].contains("at tag `v1.0.0` has no `license`"),
            "{problems:?}"
        );
        let mut m = m;
        m.license = Some("MIT".into());
        m.authors = vec!["A".into()];
        assert!(metadata_problems(&m, &m, "v1.0.0").is_empty());
    }

    #[test]
    fn metadata_added_after_the_tag_points_at_a_new_release() {
        let released = PackageManifest::new("stats", "1.0.1", vec![]);
        let mut local = released.clone();
        local.license = Some("MIT".into());
        local.authors = vec!["A".into()];
        let problems = metadata_problems(&released, &local, "1.0.1");
        assert_eq!(problems.len(), 3, "{problems:?}");
        assert_eq!(
            problems[2],
            "your working copy has `license` and `authors` now, but what gets published is \
             what tag `1.0.1` holds, and a tag is not moved\n    help: release a new version \
             that includes them, then publish that: laplace release patch"
        );
        // Only the one the working copy actually has is named.
        local.license = None;
        let problems = metadata_problems(&released, &local, "1.0.1");
        assert!(
            problems[2].starts_with("your working copy has `authors` now"),
            "{problems:?}"
        );
    }
}
