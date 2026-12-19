//! Extensions C2 end to end: population mode through `laplace-sample
//! sample` (design §10).
//!
//! Compiles Stan models (BridgeStan), so ignored by default:
//!   cargo test -p laplace-sample --test population -- --ignored

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn dir(sub: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(sub)
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("laplace-population-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

/// `laplace-sample sample <model> --sampler <fixture> ...`.
fn sample(
    model: &str,
    sampler: &str,
    out: &Path,
    extra: &[&str],
    env: &[(&str, String)],
) -> Output {
    let t = dir("tests/targets");
    let mut c = Command::new(env!("CARGO_BIN_EXE_laplace-sample"));
    c.arg("sample")
        .arg(t.join(model))
        .arg("--sampler")
        .arg(dir("tests/fixtures/population").join(sampler))
        .arg("--output-dir")
        .arg(out)
        .args(extra);
    if model == "corr_gauss_split.stan" {
        c.arg("--data").arg(t.join("corr_gauss_10.json"));
    }
    for (k, v) in env {
        c.env(k, v);
    }
    let o = c.output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    o
}

fn csvs(d: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(d)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "csv"))
        .collect();
    v.sort();
    v
}

/// The draw rows (header and comments dropped).
fn rows(p: &Path) -> Vec<Vec<String>> {
    std::fs::read_to_string(p)
        .unwrap()
        .lines()
        .filter(|l| !l.starts_with('#'))
        .skip(1)
        .map(|l| l.split(',').map(str::to_string).collect())
        .collect()
}

fn column(p: &Path, name: &str) -> Vec<f64> {
    let text = std::fs::read_to_string(p).unwrap();
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let header: Vec<&str> = lines.next().unwrap().split(',').collect();
    let i = header.iter().position(|h| *h == name).unwrap();
    lines
        .map(|l| l.split(',').nth(i).unwrap().parse().unwrap())
        .collect()
}

fn comments(p: &Path) -> Vec<String> {
    std::fs::read_to_string(p)
        .unwrap()
        .lines()
        .filter(|l| l.starts_with('#'))
        .map(str::to_string)
        .collect()
}

/// E8 / design §4.2: byte-identical CSVs for every worker count, with
/// shared adaptation (DE-MC), and with a shared archive, per-member
/// adaptation and an ordinary block between the barriers (mixed).
#[test]
#[ignore]
fn csvs_are_byte_identical_for_every_worker_count() {
    for (model, sampler, k) in [
        ("std_normal_10.stan", "demc.lapsampler", "2"),
        ("corr_gauss_split.stan", "mixed.lapsampler", "3"),
    ] {
        let mut first: Option<Vec<(PathBuf, Vec<u8>)>> = None;
        for t in ["1", "3", "8", "32"] {
            let out = tmp(&format!("det-{sampler}-{t}"));
            let o = sample(
                model,
                sampler,
                &out,
                &["--chains", k, "--seed", "11", "--parallel-chains", t],
                &[],
            );
            let stderr = String::from_utf8_lossy(&o.stderr);
            assert!(stderr.contains("barrier wait"), "{stderr}");
            let files: Vec<(PathBuf, Vec<u8>)> = csvs(&out)
                .into_iter()
                .map(|p| (p.file_name().unwrap().into(), std::fs::read(&p).unwrap()))
                .collect();
            match &first {
                None => first = Some(files),
                Some(f) => assert!(*f == files, "{sampler}: T = {t} differs from T = 1"),
            }
        }
        // Nothing about workers or time reaches a CSV.
        for (_, bytes) in first.unwrap() {
            let s = String::from_utf8(bytes).unwrap();
            assert!(!s.contains("worker") && !s.contains("wait"));
        }
    }
}

/// E8: a population kernel that never reads its population, adapted per
/// member, reproduces the ordinary kernel on the member's stream exactly
/// (`LAPLACE_SAMPLE_TEST_STREAM_OFFSET` moves ordinary chain c to stream
/// 2^63 | 1 << 32 | c, member c of population 1).
#[test]
#[ignore]
fn a_population_kernel_that_ignores_others_is_the_ordinary_kernel() {
    let (pop, ord) = (tmp("red-pop"), tmp("red-ord"));
    let n = ["--seed", "9", "--warmup", "150", "--draws", "100"];
    sample(
        "std_normal_10.stan",
        "rwm_pop.lapsampler",
        &pop,
        &[&n[..], &["--chains", "1"]].concat(),
        &[],
    );
    let offset = ((1u64 << 63) | (1u64 << 32)).to_string();
    sample(
        "std_normal_10.stan",
        "rwm_ordinary.lapsampler",
        &ord,
        &[&n[..], &["--chains", "6"]].concat(),
        &[("LAPLACE_SAMPLE_TEST_STREAM_OFFSET", offset)],
    );
    // Identical but for the lines that name the run: id, sampler file,
    // kernel line and population headers.
    let body = |p: &Path| -> Vec<String> {
        std::fs::read_to_string(p)
            .unwrap()
            .lines()
            .filter(|l| !l.starts_with("# laplace_") && !l.starts_with("# id"))
            .map(str::to_string)
            .collect()
    };
    for j in 1..=6 {
        let a = body(&pop.join(format!("std_normal_10-1-{j}.csv")));
        let b = body(&ord.join(format!("std_normal_10-{j}.csv")));
        assert!(a.len() > 100);
        assert_eq!(a, b, "member {j}");
    }
}

/// E8: half A moves first and half B reads A's new positions (sequential
/// halves), and `others` is the other half.
#[test]
#[ignore]
fn halves_update_in_turn() {
    let out = tmp("halves");
    sample(
        "std_normal_10.stan",
        "copy_half.lapsampler",
        &out,
        &["--chains", "2"],
        &[],
    );
    let files = csvs(&out);
    assert_eq!(files.len(), 16);
    for k in 1..=2 {
        let member = |j: usize| rows(&out.join(format!("std_normal_10-{k}-{j}.csv")));
        let x = |r: &Vec<String>| r[r.len() - 10..].to_vec();
        let first = member(1);
        for j in 2..=8 {
            for (a, b) in first.iter().zip(member(j)) {
                assert_eq!(x(a), x(&b), "population {k}, member {j}");
            }
        }
    }
    // The two populations are independent.
    let a = rows(&out.join("std_normal_10-1-1.csv"));
    let b = rows(&out.join("std_normal_10-2-1.csv"));
    assert_ne!(a[0][a[0].len() - 1], b[0][b[0].len() - 1]);
}

/// E9: under `adapt = shared` every member of a population ends warmup with
/// the same step size, and populations adapt separately.
#[test]
#[ignore]
fn shared_adaptation_gives_every_member_the_same_tuning() {
    let out = tmp("shared");
    sample(
        "std_normal_10.stan",
        "demc.lapsampler",
        &out,
        &["--chains", "2", "--seed", "3"],
        &[],
    );
    let mut per_pop = vec![];
    for k in 1..=2 {
        let steps: Vec<Vec<f64>> = (1..=20)
            .map(|j| {
                column(
                    &out.join(format!("std_normal_10-{k}-{j}.csv")),
                    "stepsize__",
                )
            })
            .collect();
        assert!(steps.iter().all(|s| s == &steps[0]), "population {k}");
        per_pop.push(steps[0][0]);
    }
    assert_ne!(per_pop[0], per_pop[1]);
}

/// E10 / design §7.1: file names, headers, and what is refused.
#[test]
#[ignore]
fn output_names_headers_and_refusals() {
    let out = tmp("headers");
    let o = sample(
        "corr_gauss_split.stan",
        "mixed.lapsampler",
        &out,
        &["--chains", "2", "--seed", "4"],
        &[],
    );
    let stderr = String::from_utf8_lossy(&o.stderr);
    assert!(
        stderr.contains("compare populations (nested R-hat)"),
        "{stderr}"
    );
    assert!(stderr.contains("2 x 12 members on"), "{stderr}");
    let names: Vec<String> = csvs(&out)
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    let want: Vec<String> = (1..=2)
        .flat_map(|k| (1..=12).map(move |j| format!("corr_gauss_split-{k}-{j}.csv")))
        .collect();
    let mut want = want;
    want.sort();
    assert_eq!(names, want);
    let c = comments(&out.join("corr_gauss_split-2-7.csv"));
    for line in [
        "# id = 19",
        "# laplace_population = 2 (of K = 2)",
        "# laplace_member = 7 (of N = 12; half A = 1..6)",
        "# laplace_population_adapt = per_member",
        "# laplace_population_shared_archive = initial 50, thin 5, max 400 (block a)",
    ] {
        assert!(c.iter().any(|l| l == line), "{line} missing: {c:#?}");
    }
    assert!(c
        .iter()
        .any(|l| l.starts_with("# laplace_ensemble = population")));
    assert!(!c.iter().any(|l| l.starts_with("# laplace_init_jitter")));

    // A JSON --init is jittered per member and recorded.
    let init = tmp("init-json");
    std::fs::create_dir_all(&init).unwrap();
    let json = init.join("init.json");
    std::fs::write(&json, format!("{{\"x\": [{}]}}", ["0.5"; 10].join(", "))).unwrap();
    let out = tmp("jitter");
    let o = sample(
        "std_normal_10.stan",
        "copy_half.lapsampler",
        &out,
        &["--chains", "1", "--init", json.to_str().unwrap()],
        &[],
    );
    let c = comments(&out.join("std_normal_10-1-1.csv"));
    assert!(
        c.iter().any(|l| l == "# laplace_init_jitter = 0.1"),
        "{c:#?}"
    );
    // One population: nothing to compare it with.
    assert!(String::from_utf8_lossy(&o.stderr).contains("--chains 1 runs one population"));
    // copy_half collapses the population onto member 5's start, which is
    // the file's point jittered: within 0.1 of 0.5 and not equal to it.
    let x = column(&out.join("std_normal_10-1-1.csv"), "x.1")[0];
    assert!((x - 0.5).abs() <= 0.1 && x != 0.5, "{x}");

    // A population kernel alone is refused, with the way to run it.
    let k = dir("tests/fixtures/population/demc.lapkernel");
    let o = Command::new(env!("CARGO_BIN_EXE_laplace-sample"))
        .arg("sample")
        .arg(dir("tests/targets/std_normal_10.stan"))
        .arg("--sampler")
        .arg(&k)
        .arg("--output-dir")
        .arg(tmp("alone"))
        .output()
        .unwrap();
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("is a population kernel"));
}

/// Rough edge 55: `demc` and `demcz` ship by name, and recover a
/// standard normal from a `population { }` sampler with no kernel file.
#[test]
#[ignore]
fn the_shipped_population_kernels_run_by_name() {
    for (sampler, out) in [
        ("shipped_demc.lapsampler", tmp("shipped-demc")),
        ("shipped_demcz.lapsampler", tmp("shipped-demcz")),
    ] {
        sample(
            "std_normal_10.stan",
            sampler,
            &out,
            &[
                "--seed", "3", "--chains", "2", "--warmup", "2000", "--draws", "10000",
            ],
            &[],
        );
        let mut xs = vec![];
        for p in csvs(&out) {
            xs.extend(column(&p, "x.1"));
        }
        let n = xs.len() as f64;
        let m = xs.iter().sum::<f64>() / n;
        let v = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0);
        assert!(
            m.abs() < 0.1 && (v - 1.0).abs() < 0.15,
            "{sampler}: mean {m}, variance {v}"
        );
    }
}
