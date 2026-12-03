//! The local clone of the index: `<laplace home>/index/<hash of URL>/`.
//!
//! An [`Index`] is created once per command and synced lazily, on its
//! first lookup, and at most once: so `laplace add <pkg> --git ...` with no
//! registry dependency anywhere in the graph never touches the network for
//! the index. `build`, `install` and `doc` never create one.
//!
//! With `offline`, the existing clone is used as it is, and a missing one is
//! an error that says so.

use std::cell::{OnceCell, RefCell};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use sha2::{Digest, Sha256};
use thiserror::Error;

use super::index::{self, IndexEntry, IndexError};

#[derive(Debug, Error)]
pub enum RegistryError {
    #[error("could not update the package index {url}: {message}\n  help: check the connection, or pass --offline to use the copy from the last update")]
    Sync { url: String, message: String },

    #[error("--offline: there is no local copy of the package index {url} yet (expected at {})\n  help: run once without --offline to download it", dir.display())]
    Offline { url: String, dir: PathBuf },

    #[error(transparent)]
    Index(#[from] Box<IndexError>),
}

/// The package index for one command.
pub struct Index {
    url: String,
    dir: PathBuf,
    offline: bool,
    /// `Ok` once synced; the error message if syncing failed (repeated on
    /// every later lookup rather than retried).
    synced: OnceCell<Result<(), String>>,
    entries: RefCell<BTreeMap<String, Option<IndexEntry>>>,
}

impl Index {
    /// The index at `url`, cloned under `laplace_home`. Nothing happens
    /// until the first lookup.
    pub fn new(laplace_home: &Path, url: &str, offline: bool) -> Self {
        Index {
            url: url.to_string(),
            dir: clone_dir(laplace_home, url),
            offline,
            synced: OnceCell::new(),
            entries: RefCell::new(BTreeMap::new()),
        }
    }

    /// An index already checked out at `dir`, read as it is and never
    /// synced: for tests, and for tools working on an index checkout.
    pub fn at(url: &str, dir: &Path) -> Self {
        let synced = OnceCell::new();
        let _ = synced.set(Ok(()));
        Index {
            url: url.to_string(),
            dir: dir.to_path_buf(),
            offline: true,
            synced,
            entries: RefCell::new(BTreeMap::new()),
        }
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    /// Where the clone lives.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The entry for `name`, or `None` when the name is not registered.
    pub fn entry(&self, name: &str) -> Result<Option<IndexEntry>, RegistryError> {
        if let Some(cached) = self.entries.borrow().get(name) {
            return Ok(cached.clone());
        }
        self.ensure_synced()?;
        let entry = index::read_entry(&self.dir, name).map_err(Box::new)?;
        self.entries
            .borrow_mut()
            .insert(name.to_string(), entry.clone());
        Ok(entry)
    }

    /// Every registered package, sorted by name (`laplace search`).
    pub fn entries(&self) -> Result<Vec<IndexEntry>, RegistryError> {
        self.ensure_synced()?;
        let mut out = Vec::new();
        for name in index::list_names(&self.dir).map_err(Box::new)? {
            if let Some(entry) = self.entry(&name)? {
                out.push(entry);
            }
        }
        Ok(out)
    }

    fn ensure_synced(&self) -> Result<(), RegistryError> {
        let result = self.synced.get_or_init(|| {
            if self.offline {
                return if self.dir.join(".git").is_dir() {
                    Ok(())
                } else {
                    Err(String::new())
                };
            }
            sync(&self.url, &self.dir)
        });
        match result {
            Ok(()) => Ok(()),
            Err(message) if self.offline && message.is_empty() => Err(RegistryError::Offline {
                url: self.url.clone(),
                dir: self.dir.clone(),
            }),
            Err(message) => Err(RegistryError::Sync {
                url: self.url.clone(),
                message: message.clone(),
            }),
        }
    }
}

/// `<laplace home>/index/<first 16 hex digits of sha256(url)>`.
pub fn clone_dir(laplace_home: &Path, url: &str) -> PathBuf {
    let hash = format!("{:x}", Sha256::digest(url.as_bytes()));
    laplace_home.join("index").join(&hash[..16])
}

/// Clone the index into `dir`, or bring an existing clone up to date with
/// the remote's default branch. A first clone goes to a sibling directory
/// and is renamed into place, so an interrupted one leaves nothing behind.
fn sync(url: &str, dir: &Path) -> Result<(), String> {
    if dir.join(".git").is_dir() {
        git(dir, &["fetch", "--quiet", "--depth", "1", "origin", "HEAD"])?;
        git(dir, &["reset", "--quiet", "--hard", "FETCH_HEAD"])?;
        return Ok(());
    }
    let parent = dir.parent().expect("the clone dir has a parent");
    std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    let tmp = parent.join(format!(
        ".{}-tmp-{}",
        dir.file_name().unwrap().to_string_lossy(),
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let tmp_str = tmp.to_string_lossy().into_owned();
    if let Err(e) = git(parent, &["clone", "--quiet", "--depth", "1", url, &tmp_str]) {
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(e);
    }
    let _ = std::fs::remove_dir_all(dir);
    std::fs::rename(&tmp, dir).map_err(|e| format!("{}: {e}", dir.display()))
}

fn git(cwd: &Path, args: &[&str]) -> Result<(), String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(cwd)
        .output()
        .map_err(|e| format!("could not run git: {e}"))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!(
            "`git {}` failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::index::{IndexEntry, Registration};

    fn run(cwd: &Path, args: &[&str]) {
        let out = Command::new("git")
            .args(args)
            .current_dir(cwd)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_AUTHOR_NAME", "T")
            .env("GIT_AUTHOR_EMAIL", "t@example.com")
            .env("GIT_COMMITTER_NAME", "T")
            .env("GIT_COMMITTER_EMAIL", "t@example.com")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn entry(name: &str) -> IndexEntry {
        IndexEntry::new(
            name,
            "https://example.com/x",
            vec!["me".into()],
            Registration {
                issue: 1,
                date: "2027-01-01".into(),
            },
        )
    }

    /// A bare index repository with `names` registered, and a work tree to
    /// push more from.
    fn remote_index(root: &Path, names: &[&str]) -> (String, PathBuf) {
        let bare = root.join("index.git");
        let work = root.join("index-work");
        run(
            root,
            &[
                "init",
                "--quiet",
                "--bare",
                "-b",
                "main",
                bare.to_str().unwrap(),
            ],
        );
        run(
            root,
            &["init", "--quiet", "-b", "main", work.to_str().unwrap()],
        );
        std::fs::create_dir_all(work.join("packages")).unwrap();
        for name in names {
            std::fs::write(index::entry_path(&work, name), entry(name).to_toml()).unwrap();
        }
        run(&work, &["add", "."]);
        run(&work, &["commit", "--quiet", "-m", "init"]);
        run(&work, &["remote", "add", "origin", bare.to_str().unwrap()]);
        run(&work, &["push", "--quiet", "-u", "origin", "main"]);
        (bare.to_string_lossy().into_owned(), work)
    }

    #[test]
    fn the_index_is_cloned_on_first_lookup_and_updated_on_the_next_command() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let (url, work) = remote_index(tmp.path(), &["stats"]);

        let index = Index::new(&home, &url, false);
        assert!(!index.dir().exists(), "nothing happens before a lookup");
        assert!(index.entry("stats").unwrap().is_some());
        assert!(index.entry("gps").unwrap().is_none());
        assert!(index.dir().starts_with(home.join("index")));

        // Registered upstream after the first command.
        std::fs::write(index::entry_path(&work, "gps"), entry("gps").to_toml()).unwrap();
        run(&work, &["add", "."]);
        run(&work, &["commit", "--quiet", "-m", "gps"]);
        run(&work, &["push", "--quiet"]);
        // The same command does not sync twice...
        assert!(index.entry("gps").unwrap().is_none());
        // ...an offline one uses the copy as it is...
        assert!(Index::new(&home, &url, true)
            .entry("gps")
            .unwrap()
            .is_none());
        // ...and the next online one fetches.
        assert!(Index::new(&home, &url, false)
            .entry("gps")
            .unwrap()
            .is_some());
    }

    #[test]
    fn offline_without_a_clone_and_an_unreachable_index_are_clear_errors() {
        let tmp = tempfile::tempdir().unwrap();
        let url = tmp
            .path()
            .join("nowhere.git")
            .to_string_lossy()
            .into_owned();
        let err = Index::new(tmp.path(), &url, true)
            .entry("stats")
            .unwrap_err()
            .to_string();
        assert!(err.contains("--offline: there is no local copy"), "{err}");

        let index = Index::new(tmp.path(), &url, false);
        let err = index.entry("stats").unwrap_err().to_string();
        assert!(
            err.starts_with("could not update the package index"),
            "{err}"
        );
        assert!(err.contains("--offline"), "{err}");
        // Not retried within the command, and nothing half-cloned is left.
        assert!(index.entry("stats").is_err());
        assert!(!index.dir().exists());
    }

    #[test]
    fn different_urls_get_different_clones() {
        let home = Path::new("/h");
        assert_ne!(
            clone_dir(home, "https://a/x"),
            clone_dir(home, "https://a/y")
        );
        assert_eq!(
            clone_dir(home, "https://a/x"),
            clone_dir(home, "https://a/x")
        );
    }

    #[test]
    fn a_checkout_given_directly_is_read_without_syncing() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(tmp.path().join("packages")).unwrap();
        std::fs::write(
            index::entry_path(tmp.path(), "stats"),
            entry("stats").to_toml(),
        )
        .unwrap();
        let index = Index::at("https://example.com/index", tmp.path());
        assert_eq!(index.entry("stats").unwrap(), Some(entry("stats")));
        std::fs::write(index::entry_path(tmp.path(), "gps"), entry("gps").to_toml()).unwrap();
        let names: Vec<String> = index
            .entries()
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert_eq!(names, ["gps", "stats"]);
        assert_eq!(index.url(), "https://example.com/index");
    }
}
