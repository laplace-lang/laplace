//! A model that throws at initialisation: the error shows the model's own
//! exception, as CmdStan prints it, not only "not finite".
//!
//! Compiles a Stan model (BridgeStan), so it is ignored by default:
//!   cargo test -p laplace-sample --test init_errors -- --ignored

use std::process::Command;

#[test]
#[ignore]
fn init_error_shows_the_models_exception() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/init_errors");
    let out = std::env::temp_dir().join(format!("laplace-init-errors-{}", std::process::id()));
    std::fs::create_dir_all(&out).unwrap();
    for init in ["2", "0"] {
        let run = Command::new(env!("CARGO_BIN_EXE_laplace-sample"))
            .args(["sample", &format!("{dir}/throws.stan")])
            .args(["--data", &format!("{dir}/throws.json")])
            .args([
                "--chains", "1", "--warmup", "5", "--draws", "5", "--seed", "1",
            ])
            .args(["--init", init, "--output-dir"])
            .arg(&out)
            .output()
            .unwrap();
        assert!(!run.status.success());
        let err = String::from_utf8_lossy(&run.stderr);
        assert!(err.contains("the model threw:"), "init {init}: {err}");
        assert!(
            err.contains("Exception: add:") && err.contains("must match in size"),
            "init {init}: {err}"
        );
        assert!(
            err.contains(&format!("(in '{dir}/throws.stan', line 12")),
            "init {init}: {err}"
        );
        assert!(
            !err.contains("Exception: Exception") && !err.contains("failed with exception"),
            "{err}"
        );
    }
    let _ = std::fs::remove_dir_all(&out);
}
