//! The laplace-lang package registry: a curated, git-backed index of
//! package metadata (`github.com/laplace-lang/laplace-registry`). Sources
//! stay in their authors' repositories; the index records where each
//! version lives (repo, tag, commit) and its checksum.
//!
//! - [`index`]: the index file format, its validation and its canonical
//!   serialization. Pure.
//! - [`sync`]: the local clone of the index, fetched at most once per
//!   command and only by commands that resolve.
//!
//! In `laplace.lock` a package resolved from the index is recorded as
//!
//! ```toml
//! source = "registry+https://github.com/laplace-lang/laplace-registry"
//! fetch = "git+https://github.com/someone/laplace-stats@<40-hex commit>#stats"
//! ```
//!
//! `source` is identity (which index the name was resolved against);
//! `fetch` is location, always a commit, in the same grammar as a git
//! dependency's source. `install` reads both from the lock and never
//! consults the index.

pub mod index;
pub mod sync;

use semver::Version;

/// The official index. One constant, so it is spelled once: it is written
/// into every lock that uses the registry and must never change.
pub const DEFAULT_INDEX_URL: &str = "https://github.com/laplace-lang/laplace-registry";

/// Overrides [`DEFAULT_INDEX_URL`]: tests, mirrors, a private fork.
pub const INDEX_URL_ENV: &str = "LAPLACE_INDEX";

/// The prefix of a lock `source` naming an index.
pub const REGISTRY_SOURCE_PREFIX: &str = "registry+";

/// The first compiler that understands `registry+` lock sources. An older
/// one would misread such a lock (re-resolving the package against its
/// local filesystem registry), so a project that uses the registry must
/// require at least this version ([`REGISTRY_REQUIREMENT`]).
pub const REGISTRY_SINCE: Version = Version::new(0, 4, 0);

/// What `laplace add` writes into a project's `laplace = "..."` key once
/// the project uses the registry.
pub const REGISTRY_REQUIREMENT: &str = ">=0.4";

/// The index URL for this process: `LAPLACE_INDEX`, else the official one.
pub fn index_url() -> String {
    std::env::var(INDEX_URL_ENV)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_INDEX_URL.to_string())
}

/// The lock `source` of a package resolved against the index at `url`.
pub fn registry_source(url: &str) -> String {
    format!("{REGISTRY_SOURCE_PREFIX}{url}")
}

/// The index URL of a `registry+<url>` lock source.
pub fn parse_registry_source(source: &str) -> Option<&str> {
    source
        .strip_prefix(REGISTRY_SOURCE_PREFIX)
        .filter(|url| !url.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_sources_round_trip_and_are_distinct_from_the_local_registry() {
        let source = registry_source(DEFAULT_INDEX_URL);
        assert_eq!(
            source,
            "registry+https://github.com/laplace-lang/laplace-registry"
        );
        assert_eq!(parse_registry_source(&source), Some(DEFAULT_INDEX_URL));
        // `registry` alone is the local filesystem registry, not an index.
        assert_eq!(parse_registry_source("registry"), None);
        assert_eq!(parse_registry_source("registry+"), None);
        assert_eq!(parse_registry_source("git+https://x@1.0"), None);
    }

    #[test]
    fn the_requirement_excludes_every_pre_registry_compiler() {
        let req = semver::VersionReq::parse(REGISTRY_REQUIREMENT).unwrap();
        assert!(req.matches(&REGISTRY_SINCE));
        assert!(!req.matches(&Version::new(0, 3, 9)));
        assert!(crate::manifest::excludes_compilers_before(
            &req,
            &REGISTRY_SINCE
        ));
    }
}
