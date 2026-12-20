//! S12, S14 end to end: data from arrays, draws to `.npz`, `--variables`,
//! and the summary, through `laplace-sample sample`.
//!
//! Compiles Stan models (BridgeStan), so ignored by default:
//!   cargo test -p laplace-sample --test draw_files -- --ignored

use std::path::{Path, PathBuf};
use std::process::Command;

use laplace::arrays::{Arrays, Values};

fn targets() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/targets")
}

/// Runs in `dir`; returns stdout and stderr.
fn run(dir: &Path, args: &[&str]) -> (bool, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_laplace-sample"))
        .arg("sample")
        .args(args)
        .args(["--seed", "5", "--warmup", "200", "--draws", "300"])
        .args(["--chains", "2"])
        .current_dir(dir)
        .output()
        .unwrap();
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    (o.status.success(), text(&o.stdout), text(&o.stderr))
}

fn npy(path: &Path, descr: &str, shape: &str, data: Vec<u8>) {
    let dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}\n");
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend((dict.len() as u16).to_le_bytes());
    out.extend(dict.as_bytes());
    out.extend(data);
    std::fs::write(path, out).unwrap();
}

/// Eight schools' data as a directory of `.npy` files.
fn arrays(dir: &Path) {
    std::fs::create_dir(dir).unwrap();
    let json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(targets().join("eight_schools_nc.json")).unwrap(),
    )
    .unwrap();
    npy(&dir.join("J.npy"), "<i4", "()", 8i32.to_le_bytes().to_vec());
    for name in ["y", "sigma"] {
        let data = json[name]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|x| (x.as_f64().unwrap() as f32).to_le_bytes())
            .collect();
        npy(&dir.join(format!("{name}.npy")), "<f4", "(8,)", data);
    }
}

/// A CSV's columns and rows.
fn csv(path: &Path) -> (Vec<String>, Vec<Vec<f64>>) {
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let head = lines.next().unwrap().split(',').map(String::from).collect();
    let rows = lines
        .map(|l| l.split(',').map(|v| v.parse().unwrap()).collect())
        .collect();
    (head, rows)
}

#[test]
#[ignore]
fn arrays_in_and_out_are_the_json_and_csv_run() {
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    let model = targets().join("eight_schools_nc.stan");
    let (model, json) = (
        model.to_str().unwrap(),
        targets().join("eight_schools_nc.json"),
    );
    arrays(&d.join("data"));

    let (ok, out, err) = run(d, &[model, "--data", json.to_str().unwrap()]);
    assert!(ok, "{err}");
    assert_eq!(out, "./eight_schools_nc-1.csv\n./eight_schools_nc-2.csv\n");
    assert!(err.contains("\nsummary: max R-hat "), "{err}");
    assert!(err.contains(" divergent; 0 at max tree depth\n"), "{err}");
    let text = std::fs::read_to_string(d.join("eight_schools_nc-1.csv")).unwrap();
    assert!(text.contains("\n# lp__ = stan (constants dropped by ~)\n"));

    // The same data as arrays: the same bytes. And --quiet.
    std::fs::create_dir(d.join("a")).unwrap();
    let (ok, _, err) = run(
        d,
        &[model, "--data", "data", "--output-dir", "a", "--quiet"],
    );
    assert!(ok && !err.contains("summary:"), "{err}");
    for c in ["eight_schools_nc-1.csv", "eight_schools_nc-2.csv"] {
        assert_eq!(
            std::fs::read(d.join(c)).unwrap(),
            std::fs::read(d.join("a").join(c)).unwrap()
        );
    }

    // The same draws as one .npz, the same bytes twice.
    let npz = |out: &str| {
        let (ok, said, err) = run(
            d,
            &[
                model,
                "--data",
                "data",
                "--output-dir",
                out,
                "--output-format",
                "npz",
                "--variables",
                "theta,mu",
            ],
        );
        assert!(ok, "{err}");
        assert_eq!(said, format!("{out}/eight_schools_nc.npz\n"));
        d.join(out).join("eight_schools_nc.npz")
    };
    let file = npz("b");
    assert_eq!(
        std::fs::read(&file).unwrap(),
        std::fs::read(npz("c")).unwrap()
    );
    let a = Arrays::open(&file).unwrap();
    assert_eq!(a.names().last().unwrap(), "theta");
    assert!(!a.names().contains(&"tau".to_string()));
    let read = |name: &str| {
        let (info, v) = a.read(name).unwrap().unwrap();
        let Values::Real(v) = v else { panic!() };
        (info.shape, v)
    };
    let (shape, theta) = read("theta");
    assert_eq!(shape, [2, 300, 8]);
    let (shape, lp) = read("lp__");
    assert_eq!(shape, [2, 300]);
    for c in 0..2 {
        let (head, rows) = csv(&d.join(format!("eight_schools_nc-{}.csv", c + 1)));
        let at = |n: &str| head.iter().position(|h| h == n).unwrap();
        let first = at("theta.1");
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row[at("lp__")], lp[c * 300 + i]);
            let k = (c * 300 + i) * 8;
            assert_eq!(row[first..first + 8], theta[k..k + 8]);
        }
    }

    let (ok, _, err) = run(d, &[model, "--data", "data", "--variables", "mu,nu"]);
    assert!(
        !ok && err
            .contains("the model has no `nu`; its variables are: mu, tau, theta_tilde, theta"),
        "{err}"
    );
    std::fs::remove_file(d.join("data/y.npy")).unwrap();
    let (ok, _, err) = run(d, &[model, "--data", "data"]);
    assert!(!ok && err.contains("no array `y`"), "{err}");
}

/// Stage 2 sees every draw of every variable, whatever is saved. Needs
/// `laplace` on PATH to build the model.
#[test]
#[ignore]
fn posterior_quantities_see_what_is_not_saved() {
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    std::fs::write(
        d.join("m.laplace"),
        "data {\n  int N;\n  vector[N] y;\n}\nparameters {\n  real mu;\n  real<lower=0> s;\n}\n\
         model {\n  y ~ normal(mu, s);\n  mu ~ normal(0, 5);\n  s ~ normal(0, 5);\n}\n\
         posterior quantities {\n  real s_mean = mean(s);\n  real best = max(@lp);\n  \
         real n = N + size(mu);\n}\n",
    )
    .unwrap();
    std::fs::write(d.join("d.json"), "{\"N\": 3, \"y\": [1, 2, 4.5]}").unwrap();
    let mut results = vec![];
    for (out, extra) in [
        ("all", &[][..]),
        ("csv", &["--variables", "mu"][..]),
        ("npz", &["--variables", "mu", "--output-format", "npz"][..]),
    ] {
        let mut args = vec!["m.laplace", "--data", "d.json", "--output-dir", out];
        args.extend(extra);
        let (ok, _, err) = run(d, &args);
        assert!(ok, "{err}");
        let text = std::fs::read_to_string(d.join(out).join("m-posterior.json")).unwrap();
        let mut v: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["n"], 603);
        v.as_object_mut().unwrap().remove("_provenance");
        results.push(v);
    }
    assert_eq!(results[0], results[1]);
    assert_eq!(results[0], results[2]);
    let (head, _) = csv(&d.join("csv/m-1.csv"));
    assert!(!head.contains(&"s".to_string()), "{head:?}");
}
