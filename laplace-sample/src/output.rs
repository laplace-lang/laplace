//! Where a run's draws go (S12): one CmdStan-style CSV per chain, or one
//! `.npz` per run, and only the variables asked for.
//!
//! Both backends and population runs write through [`ChainSink`], one per
//! chain. It keeps the saved draws in memory as well, so the checks that
//! follow a run ([`crate::health`], [`crate::summary`]) and a model's
//! `posterior quantities` block read numbers, not files, and work the same
//! for either format. The block gets its variables from *every* column,
//! before `--variables` drops any.
//!
//! The `.npz` (`numpy.load`, `arviz.from_dict`): each variable is a
//! `float64` array of shape `(chains, draws, *dims)` with Stan's index
//! order, each sampler column (`lp__`, ...) one of `(chains, draws)`, and
//! `_provenance.json` holds what the CSV header does. Stored, undated, in
//! column order: the same run is the same bytes.

use std::collections::HashMap;
use std::io::BufWriter;
use std::path::{Path, PathBuf};

use laplace::arrays::NpzWriter;
use laplace::posterior::draws::ChainDraws;
use serde_json::{json, Map, Value};

use crate::csv::{adaptation_lines, num, Header, Writer, SAMPLER_COLUMNS};
use crate::kernel::{InvMetric, Tuning};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Format {
    #[default]
    Csv,
    Npz,
}

/// `--output-format` and `--variables`, and what stage 2 needs.
#[derive(Clone, Debug, Default)]
pub struct Options {
    pub format: Format,
    /// `None`: every variable.
    pub variables: Option<Vec<String>>,
    /// The variables a `posterior quantities` block reads (`lp__` among
    /// them, perhaps); empty without one.
    pub stage2: Vec<String>,
}

/// One variable's columns.
#[derive(Clone, Debug, PartialEq)]
struct Variable {
    name: String,
    shape: Vec<usize>,
    /// Its columns' positions, in row-major order of the indices.
    cells: Vec<usize>,
}

/// The variable a column belongs to: `beta.1.2` is `beta`'s, and
/// `t:1.2`, part of a tuple, `t`'s.
fn root(column: &str) -> &str {
    column.split(['.', ':']).next().unwrap_or(column)
}

/// Columns grouped into arrays, in column order. Columns whose names are
/// not a complete grid of indices (parts of an array of tuples) stay
/// single numbers under their own names.
fn group(columns: &[String]) -> Vec<Variable> {
    let mut order: Vec<&str> = vec![];
    /// A column's indices (`None`: not whole numbers) and its position.
    type Cell = (Option<Vec<usize>>, usize);
    let mut cells: HashMap<&str, Vec<Cell>> = HashMap::new();
    for (at, column) in columns.iter().enumerate() {
        let (name, rest) = column.split_once('.').unwrap_or((column.as_str(), ""));
        let index = rest
            .split('.')
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<usize>().ok().filter(|i| *i > 0))
            .collect::<Option<Vec<_>>>();
        let slot = cells.entry(name).or_insert_with(|| {
            order.push(name);
            vec![]
        });
        slot.push((index, at));
    }
    let mut out = vec![];
    for name in order {
        let found = &cells[name];
        let rank = found[0].0.as_ref().map(Vec::len);
        let mut shape = vec![0; rank.unwrap_or(0)];
        let mut grid: Vec<(&Vec<usize>, usize)> = vec![];
        for (index, at) in found {
            if let Some(index) = index.as_ref().filter(|i| Some(i.len()) == rank) {
                for (s, i) in shape.iter_mut().zip(index) {
                    *s = (*s).max(*i);
                }
                grid.push((index, *at));
            }
        }
        grid.sort();
        grid.dedup_by(|a, b| a.0 == b.0);
        if grid.len() == found.len() && grid.len() == shape.iter().product::<usize>() {
            out.push(Variable {
                name: name.to_string(),
                shape,
                cells: grid.into_iter().map(|(_, at)| at).collect(),
            });
        } else {
            out.extend(found.iter().map(|(_, at)| Variable {
                name: columns[*at].clone(),
                shape: vec![],
                cells: vec![*at],
            }));
        }
    }
    out
}

/// The positions `--variables` keeps, in column order. An unknown name is
/// an error listing the model's variables.
pub fn select(columns: &[String], variables: Option<&[String]>) -> anyhow::Result<Vec<usize>> {
    let Some(wanted) = variables else {
        return Ok((0..columns.len()).collect());
    };
    let mut known: Vec<&str> = vec![];
    for c in columns {
        if !known.contains(&root(c)) {
            known.push(root(c));
        }
    }
    let unknown: Vec<String> = wanted
        .iter()
        .filter(|w| !known.contains(&w.as_str()) && !SAMPLER_COLUMNS.contains(&w.as_str()))
        .map(|w| format!("`{w}`"))
        .collect();
    anyhow::ensure!(
        unknown.is_empty(),
        "--variables: the model has no {}; its variables are: {}",
        unknown.join(", "),
        known.join(", ")
    );
    Ok((0..columns.len())
        .filter(|&i| wanted.iter().any(|w| w == root(&columns[i])))
        .collect())
}

/// One chain's saved draws.
#[derive(Clone, Debug, Default)]
pub struct Chain {
    /// For messages: the CSV's file name, or `chain 2`.
    pub label: String,
    /// The CSV header's lines, without `# `.
    header: Vec<String>,
    tuning: Option<Tuning>,
    /// The sampler's columns, then the kept variables'.
    pub columns: Vec<String>,
    /// How many of `columns` are the sampler's.
    pub sampler_columns: usize,
    /// Row by row.
    pub values: Vec<f64>,
    /// What stage 2 reads, as the CSV would have it.
    pub stage2: Option<ChainDraws>,
}

impl Chain {
    pub fn draws(&self) -> usize {
        self.values.len() / self.columns.len().max(1)
    }

    pub fn column(&self, at: usize) -> impl Iterator<Item = f64> + '_ {
        self.values
            .iter()
            .skip(at)
            .step_by(self.columns.len())
            .copied()
    }

    pub fn find(&self, name: &str) -> Option<usize> {
        self.columns.iter().position(|c| c == name)
    }

    /// A chain from CSV text, for tests.
    #[cfg(test)]
    pub fn from_csv(label: &str, text: &str) -> Self {
        let mut lines = text.lines().filter(|l| !l.starts_with('#'));
        let columns: Vec<String> = lines
            .next()
            .unwrap()
            .split(',')
            .map(str::to_owned)
            .collect();
        Chain {
            label: label.to_string(),
            sampler_columns: columns.iter().filter(|c| c.ends_with("__")).count(),
            values: lines
                .flat_map(|l| l.split(','))
                .map(|v| v.parse().unwrap())
                .collect(),
            columns,
            ..Default::default()
        }
    }
}

/// Where one chain writes.
pub struct ChainSink {
    csv: Option<Writer<BufWriter<std::fs::File>>>,
    /// Positions among the model's columns: what is saved.
    keep: Vec<usize>,
    /// What stage 2 reads: positions among the sampler's and the model's
    /// columns together.
    capture: Vec<usize>,
    kept: Vec<f64>,
    chain: Chain,
}

impl ChainSink {
    /// `suffix` names the chain: `<stem>-<suffix>.csv`. `extra` are the
    /// sampler's columns after the standard ones.
    pub fn create(
        options: &Options,
        dir: &Path,
        stem: &str,
        suffix: &str,
        mut header: Header,
        extra: &[String],
        params: &[String],
    ) -> anyhow::Result<Self> {
        let keep = select(params, options.variables.as_deref())?;
        header.variables = options.variables.as_ref().map(|v| v.join(","));
        let kept_names: Vec<String> = keep.iter().map(|&i| params[i].clone()).collect();
        let path = csv_path(dir, stem, suffix);
        let csv = match options.format {
            Format::Csv => {
                // An earlier run's file must not pass for this one's.
                match std::fs::remove_file(&path) {
                    Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
                    _ => {}
                }
                let file = BufWriter::new(std::fs::File::create(partial(&path))?);
                Some(Writer::with_block_columns(
                    file,
                    &header,
                    extra,
                    &kept_names,
                )?)
            }
            Format::Npz => None,
        };
        let sampler: Vec<String> = SAMPLER_COLUMNS
            .iter()
            .map(|s| s.to_string())
            .chain(extra.iter().cloned())
            .collect();
        let all: Vec<&String> = sampler.iter().chain(params).collect();
        let capture: Vec<usize> = (0..all.len())
            .filter(|&i| options.stage2.iter().any(|v| v == root(all[i])))
            .collect();
        Ok(ChainSink {
            csv,
            kept: Vec::with_capacity(keep.len()),
            chain: Chain {
                label: match options.format {
                    Format::Csv => format!("{stem}-{suffix}.csv"),
                    Format::Npz => format!("chain {suffix}"),
                },
                header: header
                    .lines()
                    .iter()
                    .map(|l| l.trim_start_matches("# ").to_string())
                    .collect(),
                tuning: None,
                sampler_columns: sampler.len(),
                stage2: (!capture.is_empty()).then(|| ChainDraws {
                    path,
                    columns: capture.iter().map(|&i| all[i].clone()).collect(),
                    rows: vec![],
                    seed: Some(header.seed),
                    only: None,
                }),
                columns: sampler.into_iter().chain(kept_names).collect(),
                values: vec![],
            },
            keep,
            capture,
        })
    }

    /// CmdStan's adaptation block.
    pub fn tuning(&mut self, t: Tuning) -> std::io::Result<()> {
        if let Some(w) = &mut self.csv {
            w.comment_lines(&adaptation_lines(&t))?;
        }
        self.chain.tuning = Some(t);
        Ok(())
    }

    /// A `key = value` line known only after warmup.
    pub fn note(&mut self, line: String) -> std::io::Result<()> {
        if let Some(w) = &mut self.csv {
            w.comment_lines(&[format!("# {line}")])?;
        }
        self.chain.header.push(line);
        Ok(())
    }

    pub fn row(&mut self, sampler: &[String], params: &[f64]) -> std::io::Result<()> {
        self.kept.clear();
        self.kept.extend(self.keep.iter().map(|&i| params[i]));
        if let Some(w) = &mut self.csv {
            w.row(sampler, &self.kept)?;
        }
        self.chain
            .values
            .extend(sampler.iter().map(|s| s.parse::<f64>().unwrap_or(f64::NAN)));
        self.chain.values.extend(&self.kept);
        if let Some(d) = &mut self.chain.stage2 {
            d.rows.push(
                self.capture
                    .iter()
                    .map(|&i| match i.checked_sub(sampler.len()) {
                        None => sampler[i].clone(),
                        Some(p) => num(params[p]),
                    })
                    .collect(),
            );
        }
        Ok(())
    }

    pub fn finish(self) -> std::io::Result<Chain> {
        if let Some(w) = self.csv {
            w.finish()?;
        }
        Ok(self.chain)
    }
}

pub fn csv_path(dir: &Path, stem: &str, suffix: &str) -> PathBuf {
    dir.join(format!("{stem}-{suffix}.csv"))
}

/// Where `path` is written until every chain of the run is done, so that
/// what a failed or stopped run leaves is not taken for its result.
fn partial(path: &Path) -> PathBuf {
    let mut p = path.as_os_str().to_owned();
    p.push(".partial");
    p.into()
}

/// A finished run.
#[derive(Debug)]
pub struct Run {
    /// What was written, in chain order.
    pub files: Vec<PathBuf>,
    /// In the same order.
    pub chains: Vec<Chain>,
    /// Population runs: how many populations the chains are members of.
    pub populations: Option<usize>,
}

impl Run {
    /// Every chain is done: give the CSV files their names, or, for `npz`,
    /// write the file now. `suffixes` are
    /// the chains' ([`ChainSink::create`]).
    pub fn finish(
        options: &Options,
        dir: &Path,
        stem: &str,
        suffixes: &[String],
        chains: Vec<Chain>,
        populations: Option<usize>,
    ) -> anyhow::Result<Self> {
        let files = match options.format {
            Format::Csv => {
                let files: Vec<PathBuf> = suffixes.iter().map(|s| csv_path(dir, stem, s)).collect();
                for f in &files {
                    std::fs::rename(partial(f), f)?;
                }
                files
            }
            Format::Npz => {
                let path = dir.join(format!("{stem}.npz"));
                let out = BufWriter::new(std::fs::File::create(partial(&path))?);
                // Closed before it is renamed.
                drop(write_npz(out, &chains)?.into_inner()?);
                std::fs::rename(partial(&path), &path)?;
                vec![path]
            }
        };
        Ok(Run {
            files,
            chains,
            populations,
        })
    }
}

fn write_npz<W: std::io::Write + std::io::Seek>(out: W, chains: &[Chain]) -> anyhow::Result<W> {
    let first = chains.first().expect("at least one chain");
    let draws = first.draws();
    anyhow::ensure!(
        chains
            .iter()
            .all(|c| c.draws() == draws && c.columns == first.columns),
        "the chains saved different draws"
    );
    let width = first.columns.len();
    let mut w = NpzWriter::new(out);
    let mut array = |v: &Variable, base: usize| {
        let mut shape = vec![chains.len(), draws];
        shape.extend(&v.shape);
        w.array(
            &v.name,
            &shape,
            chains.iter().flat_map(|c| {
                (0..draws)
                    .flat_map(move |d| v.cells.iter().map(move |&k| c.values[d * width + base + k]))
            }),
        )
    };
    let (sampler, params) = first.columns.split_at(first.sampler_columns);
    for (at, name) in sampler.iter().enumerate() {
        let single = Variable {
            name: name.clone(),
            shape: vec![],
            cells: vec![at],
        };
        array(&single, 0)?;
    }
    for v in group(params) {
        array(&v, sampler.len())?;
    }
    let text = serde_json::to_string_pretty(&provenance(chains))?;
    w.bytes("_provenance.json", format!("{text}\n").as_bytes())?;
    Ok(w.finish()?)
}

/// The CSV headers as JSON: under `run` what every chain's says alike,
/// under `chains` the rest, with each chain's adapted tuning.
fn provenance(chains: &[Chain]) -> Value {
    // Constants the CSV has only because CmdStan's readers insist on them.
    const FOR_READERS: [&str; 2] = ["algorithm", "max_depth"];
    let pairs: Vec<Vec<(&str, &str)>> = chains
        .iter()
        .map(|c| {
            c.header
                .iter()
                .filter_map(|l| l.split_once(" = "))
                .filter(|(k, _)| !FOR_READERS.contains(k))
                .collect()
        })
        .collect();
    let typed = |v: &str| -> Value {
        if let Ok(i) = v.parse::<u64>() {
            json!(i)
        } else if let Some(x) = v.parse::<f64>().ok().filter(|x| x.is_finite()) {
            json!(x)
        } else {
            v.parse::<bool>().map_or_else(|_| json!(v), |b| json!(b))
        }
    };
    let shared = |p: &(&str, &str)| pairs.iter().all(|c| c.contains(p));
    let mut run = Map::new();
    for (k, v) in pairs[0].iter().filter(|p| *p.0 != *"id" && shared(p)) {
        run.insert(k.to_string(), typed(v));
    }
    let each: Vec<Value> = chains
        .iter()
        .zip(&pairs)
        .map(|(c, pairs)| {
            let mut own = Map::new();
            for (k, v) in pairs.iter().filter(|p| p.0 == "id" || !shared(p)) {
                own.insert(k.to_string(), typed(v));
            }
            if let Some(t) = &c.tuning {
                if let Some(eps) = t.step_size {
                    own.insert("step_size".into(), json!(eps));
                }
                match &t.inv_metric {
                    Some(InvMetric::Diag(m)) => {
                        own.insert("inv_metric".into(), json!(m));
                    }
                    Some(InvMetric::Dense(m)) => {
                        let rows: Vec<Vec<f64>> =
                            m.row_iter().map(|r| r.iter().copied().collect()).collect();
                        own.insert("inv_metric".into(), json!(rows));
                    }
                    None => {}
                }
            }
            Value::Object(own)
        })
        .collect();
    json!({ "format": 1, "run": run, "chains": each })
}

#[cfg(test)]
mod tests {
    use super::*;
    use laplace::arrays::{Arrays, Values};

    /// A run's files have their names only once every chain is done, and an
    /// earlier run's do not stand in for them.
    #[test]
    fn unfinished_files_are_partial() {
        let dir = std::env::temp_dir().join(format!("laplace-partial-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("m-1.csv"), "an earlier run's").unwrap();
        let options = Options::default();
        let header = crate::csv::tests::header();
        let mut sink =
            ChainSink::create(&options, &dir, "m", "1", header, &[], &strings(&["x"])).unwrap();
        sink.row(&vec!["1".to_string(); SAMPLER_COLUMNS.len()], &[0.5])
            .unwrap();
        let there = |f: &str| dir.join(f).exists();
        assert!(!there("m-1.csv") && there("m-1.csv.partial"));
        let chain = sink.finish().unwrap();
        assert!(!there("m-1.csv"));
        let run = Run::finish(&options, &dir, "m", &strings(&["1"]), vec![chain], None).unwrap();
        assert_eq!(run.files, [dir.join("m-1.csv")]);
        assert!(there("m-1.csv") && !there("m-1.csv.partial"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn strings(s: &[&str]) -> Vec<String> {
        s.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn stan_columns_become_row_major_arrays() {
        let g = group(&strings(&["mu", "m.1.1", "m.2.1", "m.1.2", "m.2.2"]));
        assert_eq!(g[0].shape, Vec::<usize>::new());
        assert_eq!((g[1].name.as_str(), &g[1].shape[..]), ("m", &[2, 2][..]));
        assert_eq!(g[1].cells, [1, 3, 2, 4]);
        // An array of tuples has no grid: its columns stay as they are.
        let g = group(&strings(&["t.1:1", "t.2:1", "s:1", "s:2.1", "s:2.2"]));
        let shown: Vec<(&str, &[usize])> =
            g.iter().map(|v| (v.name.as_str(), &v.shape[..])).collect();
        assert_eq!(
            shown,
            [
                ("t.1:1", &[][..]),
                ("t.2:1", &[][..]),
                ("s:1", &[][..]),
                ("s:2", &[2][..])
            ]
        );
    }

    #[test]
    fn variables_are_whole_and_unknown_ones_are_listed() {
        let columns = strings(&["mu", "b.1", "b.2", "bb", "t:1"]);
        let pick = |v: &[&str]| select(&columns, Some(&strings(v)));
        assert_eq!(pick(&["b", "lp__"]).unwrap(), [1, 2]);
        assert_eq!(pick(&["t", "mu"]).unwrap(), [0, 4]);
        assert_eq!(select(&columns, None).unwrap().len(), 5);
        let e = pick(&["b.1", "nu", "mu"]).unwrap_err().to_string();
        assert_eq!(
            e,
            "--variables: the model has no `b.1`, `nu`; its variables are: mu, b, bb, t"
        );
    }

    fn chain(id: u64, shift: f64) -> Chain {
        Chain {
            label: format!("chain {id}"),
            header: strings(&["model = m", "max_depth = 10", "seed = 7"])
                .into_iter()
                .chain([format!("id = {id}"), format!("note = {shift}")])
                .collect(),
            tuning: Some(Tuning {
                step_size: Some(0.5),
                inv_metric: Some(InvMetric::Diag(vec![1.0, 2.0])),
            }),
            columns: strings(&["lp__", "m.1.1", "m.2.1", "m.1.2", "m.2.2"]),
            sampler_columns: 1,
            // Two draws.
            values: (0..10).map(|i| i as f64 + shift).collect(),
            stage2: None,
        }
    }

    #[test]
    fn an_npz_holds_every_chain_and_the_header() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.npz");
        let chains = [chain(1, 0.0), chain(2, 100.0)];
        write_npz(std::fs::File::create(&path).unwrap(), &chains).unwrap();
        let a = Arrays::open(&path).unwrap();
        assert_eq!(a.names(), ["lp__", "m"]);
        let (info, v) = a.read("m").unwrap().unwrap();
        assert_eq!(info.shape, [2, 2, 2, 2]);
        let Values::Real(v) = v else { panic!() };
        assert_eq!(v[..8], [1.0, 3.0, 2.0, 4.0, 6.0, 8.0, 7.0, 9.0]);
        assert_eq!(v[8], 101.0);
        assert_eq!(
            provenance(&chains),
            json!({
                "format": 1,
                "run": {"model": "m", "seed": 7},
                "chains": [
                    {"id": 1, "note": 0, "step_size": 0.5, "inv_metric": [1.0, 2.0]},
                    {"id": 2, "note": 100, "step_size": 0.5, "inv_metric": [1.0, 2.0]}
                ]
            })
        );
    }
}
