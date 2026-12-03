//! The laplace-lang package registry: a curated, git-backed index of
//! package metadata (`github.com/laplace-lang/laplace-registry`). Sources
//! stay in their authors' repositories; the index records where each
//! version lives (repo, tag, commit) and its checksum.
//!
//! [`index`] is the pure part: the index file format, its validation and
//! its canonical serialization.

pub mod index;
