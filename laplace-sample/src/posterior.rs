//! `laplace sample` on a model with a `posterior quantities` block: once
//! the chains are written, run stage 2 over them and write the block's
//! results next to the CSV files.
//!
//! Stage 2 runs through BridgeStan, like stage 1, so `laplace sample` needs
//! nothing it did not already need. Stage 2 has no parameters: one
//! `param_constrain` call with generated quantities on runs its block once.
//! The chains keep the variables the block reads in memory
//! ([`crate::output`]), so it sees every draw whatever `--variables` and
//! `--output-format` save. Writing the result is the compiler library's
//! (`laplace::posterior::draws`), shared with `laplace posterior`, which
//! runs stage 2 with CmdStan instead.

use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Context;
use bridgestan::Model;
use laplace::posterior::draws::{self, ManifestFile, Provenance};

use crate::model::HessianMode;
use crate::output::{Options, Run};

/// The manifest `laplace build` wrote for `model`, if `model` is a
/// `.laplace` file with the block: `<dir>/build/<stem>.posterior.json`.
pub fn manifest_for(model: &Path) -> Option<PathBuf> {
    if model.extension()? != "laplace" {
        return None;
    }
    let stem = model.file_stem()?.to_string_lossy();
    let file = Path::new("build").join(format!("{stem}.posterior.json"));
    let path = match model.parent().filter(|p| !p.as_os_str().is_empty()) {
        Some(dir) => dir.join(file),
        None => file,
    };
    path.is_file().then_some(path)
}

fn read(p: &Path) -> anyhow::Result<String> {
    std::fs::read_to_string(p).with_context(|| format!("cannot read {}", p.display()))
}

/// `options`, with the variables `model`'s block reads, so the chains keep
/// them for [`run`] whatever is saved. Call it after the model is built.
pub fn with_stage2(options: &Options, model: &Path) -> anyhow::Result<Options> {
    let stage2 = match manifest_for(model) {
        Some(path) => draws::csv_columns(&ManifestFile::parse(&path, &read(&path)?)?)
            .into_iter()
            .map(str::to_owned)
            .collect(),
        None => vec![],
    };
    Ok(Options {
        stage2,
        ..options.clone()
    })
}

/// Run stage 2 over a finished run's draws and write the result to
/// `<output_dir>/<stem>-posterior.json`. Returns that path.
pub fn run(
    manifest_path: &Path,
    run: &Run,
    data: Option<&Path>,
    output_dir: &Path,
) -> anyhow::Result<PathBuf> {
    let manifest = ManifestFile::parse(manifest_path, &read(manifest_path)?)?;
    let build_dir = manifest_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let stage2_path = build_dir.join(&manifest.stage2);
    let stage2_source = read(&stage2_path)?;

    // A block that reads no variable still needs the draws counted.
    let chains: Vec<draws::ChainDraws> = run
        .chains
        .iter()
        .map(|c| {
            c.stage2.clone().unwrap_or_else(|| draws::ChainDraws {
                path: c.label.clone().into(),
                columns: vec![],
                rows: vec![vec![]; c.draws()],
                seed: None,
                only: None,
            })
        })
        .collect();
    let needed = draws::model_data_names(&manifest, &stage2_source);
    let user_data = data
        .map(|p| laplace::stan_data::read(p, &stage2_source, Some(&needed)))
        .transpose()?;
    let prepared = draws::stage2_data(&manifest, &stage2_source, &chains, user_data.as_deref(), 1)?;
    for warning in &prepared.warnings {
        eprintln!("warning: {warning}");
    }

    let built = crate::model::prepare_for(&stage2_path, HessianMode::FiniteDiff)?;
    let lib = Arc::new(bridgestan::open_library(&built.library)?);
    let seed = chains.first().and_then(|c| c.seed).unwrap_or(1);
    // BridgeStan takes the data as a JSON string as well as a file.
    let model = Model::new(lib.clone(), Some(CString::new(prepared.json)?), seed as u32)
        .map_err(|e| anyhow::anyhow!("stage 2 ({}): {e}", stage2_path.display()))?;
    let mut rng = bridgestan::Rng::new(lib, seed as u32)?;
    let mut out = vec![0.0; model.param_num(true, true)];
    model
        .param_constrain(&[], true, true, &mut out, Some(&mut rng))
        .map_err(|e| anyhow::anyhow!("stage 2 ({}) failed: {e}", stage2_path.display()))?;
    let names = crate::sample::names(model.param_names(true, true));
    let values: Vec<String> = out.iter().map(|v| format!("{v:?}")).collect();

    use sha2::{Digest, Sha256};
    let provenance = Provenance {
        source: manifest.source.clone(),
        stage2: stage2_path.display().to_string(),
        stage2_sha256: format!("{:x}", Sha256::digest(stage2_source.as_bytes())),
        draw_files: run.files.iter().map(|p| p.display().to_string()).collect(),
        draws: prepared.draws,
        thin: 1,
        seed,
        runner: format!("BridgeStan {}", crate::bridgestan_src::BRIDGESTAN_VERSION),
    };
    let result = draws::render_output(&manifest, &names, &values, &provenance)?;
    let stem = Path::new(&manifest.source)
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "model".to_string());
    let path = output_dir.join(format!("{stem}-posterior.json"));
    std::fs::write(&path, result)?;
    Ok(path)
}
