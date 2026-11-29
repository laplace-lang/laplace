//! Extensions Phase A4.1 (E4): warmup-only state, growable arrays,
//! `is_warmup` and `iteration`, on the analytic standard normal.

use std::sync::Arc;

use laplace_sample::kernel::StepInfo;
use laplace_sample::runner::{chain_rng, run_chain, Init, Sampler};
use laplace_sample::target::analytic::DiagGaussian;
use laplace_sample::target::Target;

/// Writes `src` as `<name>.lapkernel` in the test scratch directory.
fn kernel_file(name: &str, src: &str) -> String {
    let p = format!("{}/{name}.lapkernel", env!("CARGO_TARGET_TMPDIR"));
    std::fs::write(&p, src).unwrap();
    p
}

/// Runs one chain; every saved draw's statistics, or the run's error.
fn run(path: &str, warmup: u64, draws: u64) -> Result<Vec<StepInfo>, String> {
    let t: Arc<dyn Target> = Arc::new(DiagGaussian::std_normal(3));
    let sampler = Sampler::from_arg(path, &[]).map_err(|e| format!("{e:#}"))?;
    let mut k = sampler
        .build(t.clone(), warmup, draws)
        .map_err(|e| format!("{e:#}"))?;
    let mut out = vec![];
    run_chain(
        t.as_ref(),
        k.as_mut(),
        &Init::Radius(2.0),
        warmup,
        draws,
        &mut chain_rng(7, 1),
        |_| Ok(()),
        |_, i, _| {
            out.push(i.clone());
            Ok(())
        },
    )
    .map_err(|e| format!("{e:#}"))?;
    Ok(out)
}

fn stat(i: &StepInfo, name: &str) -> f64 {
    i.stats
        .iter()
        .find(|(n, _)| n == name)
        .unwrap_or_else(|| panic!("no stat {name}"))
        .1
}

const ARCHIVE: &str = r#"
kernel archive {
  tuning {
    real<lower=0> eps = 0.5;
  }
  state {
    array[] vector[dim] archive @warmup;
    int seen;
  }
  step {
    array[] real xs;
    append(xs, 1);
    append(xs, 2.5);
    xs[1] += 0.5;
    array[] array[] real nested;
    append(nested, xs);
    if (is_warmup) {
      append(archive, q);
    }
    seen = size(archive);
    stat("local", size(xs) + xs[1] + xs[2] + nested[1, 2]);
    stat("warm", is_warmup);
    stat("it", iteration);
    stat("arch", seen);
    stat("first", archive[1, 1]);
    vector[dim] z = std_normal_rng(dim);
    propose(q + eps * z, 0);
  }
}
"#;

/// A growable array in `state` (filled during warmup, frozen after) and
/// as locals; `is_warmup` is 0 and `iteration` counts on after warmup.
#[test]
fn arrays_fill_in_warmup_and_freeze() {
    let p = kernel_file("archive", ARCHIVE);
    let draws = run(&p, 20, 10).unwrap();
    assert_eq!(draws.len(), 10);
    let first = stat(&draws[0], "first");
    for (k, i) in draws.iter().enumerate() {
        assert_eq!(stat(i, "local"), 2.0 + 1.5 + 2.5 + 2.5);
        assert_eq!(stat(i, "warm"), 0.0);
        assert_eq!(stat(i, "it"), (21 + k) as f64);
        assert_eq!(
            stat(i, "arch"),
            20.0,
            "one entry per warmup step, none after"
        );
        assert_eq!(stat(i, "first"), first, "the archive does not change");
    }
}

const WRITES_ALWAYS: &str = r#"
kernel careless {
  state {
    array[] vector[dim] archive @warmup;
    real scale @warmup;
  }
  step {
    WRITE;
    propose(q + 0.5 * std_normal_rng(dim), 0);
  }
}
"#;

/// The E4 check: a write to a `@warmup` field after warmup is an error
/// naming the kernel, the field and the iteration, whichever way it is
/// written.
#[test]
fn a_write_after_warmup_is_an_error() {
    for (tag, write, field) in [
        ("append", "append(archive, q)", "archive"),
        ("assign", "scale = 2", "scale"),
        ("compound", "scale += 1", "scale"),
        ("whole", "array[] vector[dim] a; archive = a", "archive"),
    ] {
        let p = kernel_file(
            &format!("careless_{tag}"),
            &WRITES_ALWAYS.replace("WRITE", write),
        );
        let e = run(&p, 15, 5).unwrap_err();
        for want in [
            "kernel `careless`".to_string(),
            format!("`{field}` is a @warmup field"),
            "iteration 16 after warmup ended".to_string(),
        ] {
            assert!(e.contains(&want), "{tag}: {e:?} lacks {want:?}");
        }
        // With no warmup, the first step is already after it.
        let e = run(&p, 0, 5).unwrap_err();
        assert!(e.contains("iteration 1 after warmup ended"), "{tag}: {e}");
        // Warmup alone is fine.
        assert!(run(&p, 15, 0).is_ok(), "{tag}");
    }
}

/// A local of the same name as a `@warmup` field, inside a function, is
/// not the field.
#[test]
fn only_the_state_field_is_guarded() {
    let src = r#"
kernel shadow {
  functions {
    real bump(real scale) {
      real s = scale;
      s += 1;
      return s;
    }
  }
  state {
    real scale @warmup;
  }
  step {
    if (is_warmup) {
      scale = bump(scale);
    }
    stat("scale", bump(scale));
    propose(q + 0.5 * std_normal_rng(dim), 0);
  }
}
"#;
    let p = kernel_file("shadow", src);
    let draws = run(&p, 5, 3).unwrap();
    assert!(draws.iter().all(|i| stat(i, "scale") == 6.0));
}
