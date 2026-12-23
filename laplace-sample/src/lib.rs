//! `laplace-sample`: the optional custom-sampler runtime for laplace.
//!
//! A compiled `.stan` model is loaded through BridgeStan (log density and
//! gradient on the unconstrained scale) and sampled with one of the kernels
//! in [`kernels`]. Output is CmdStan-shaped CSV that `cmdstanr::as_cmdstan_fit()`
//! reads (see `docs/sampler/phase-0-report.md` for the header contract).
//!
//! The `laplace` compiler never links this crate; `laplace sample ...` finds
//! the `laplace-sample` binary on `PATH` and forwards its arguments (D1).

pub mod adapt;
pub mod authoring;
pub mod blocks;
pub mod bridgestan_src;
pub mod combinators;
pub mod compiler;
pub mod csv;
pub mod diagnostics;
pub mod health;
pub mod jax;
pub mod jax_target;
pub mod kernel;
pub mod kernels;
pub mod lapis;
pub mod lapsampler;
pub mod model;
pub mod model_tests;
pub mod optimize;
pub mod output;
pub mod population;
pub mod posterior;
pub mod profile;
pub mod runner;
pub mod sample;
pub mod sbc;
pub mod state;
pub mod suite;
pub mod summary;
pub mod target;

// Parsing, the model-free checks and kernel-package lookup live in
// laplace-sampler-syntax (shared with the editor); these keep their paths.
pub use laplace_sampler_syntax::{editor, libraries};

/// Version recorded in every CSV this binary writes.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Lower-case hex SHA-256 (provenance hashes, download verification).
pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
