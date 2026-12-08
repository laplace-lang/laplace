//! JAX step 0: growable arrays with a declared capacity, `array[<= N] T`,
//! on the analytic standard normal. The capacity means the same on both
//! backends: going past it is a run-time error naming the kernel, the
//! array and the capacity. Arrays without one keep working here.

use std::sync::Arc;

use laplace_sample::kernel::StepInfo;
use laplace_sample::runner::{chain_rng, run_chain, Init, Sampler};
use laplace_sample::target::analytic::DiagGaussian;
use laplace_sample::target::Target;

fn kernel_file(name: &str, src: &str) -> String {
    let p = format!("{}/capacity_{name}.lapkernel", env!("CARGO_TARGET_TMPDIR"));
    std::fs::write(&p, src).unwrap();
    p
}

/// Runs one chain with `--set` values; every saved draw's statistics, or
/// the run's error.
fn run(path: &str, sets: &[&str], warmup: u64, draws: u64) -> Result<Vec<StepInfo>, String> {
    let t: Arc<dyn Target> = Arc::new(DiagGaussian::std_normal(3));
    let sets: Vec<String> = sets.iter().map(|s| s.to_string()).collect();
    let sampler = Sampler::from_arg(path, &sets).map_err(|e| format!("{e:#}"))?;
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

/// A warmup archive whose capacity is a tuning value.
const ARCHIVE: &str = r#"
kernel bounded {
  tuning {
    int<lower=1> cap = 10;
  }
  state {
    array[<= cap] vector[dim] archive @warmup;
  }
  step {
    if (is_warmup) {
      append(archive, q);
    }
    stat("arch", size(archive));
    propose(q + 0.5 * std_normal_rng(dim), 0);
  }
}
"#;

#[test]
fn an_archive_within_its_capacity_runs() {
    let p = kernel_file("archive_ok", ARCHIVE);
    let draws = run(&p, &[], 10, 5).unwrap();
    assert!(draws.iter().all(|i| stat(i, "arch") == 10.0));
}

#[test]
fn appending_past_the_capacity_is_an_error() {
    let p = kernel_file("archive_full", ARCHIVE);
    let e = run(&p, &[], 11, 1).unwrap_err();
    for want in [
        "append(): `archive` is full",
        "kernel `bounded`",
        "at most 10 elements",
        "help:",
    ] {
        assert!(e.contains(want), "{e:?} lacks {want:?}");
    }
}

/// The capacity is evaluated when the array is declared, so `--set` on
/// the tuning value it names raises it.
#[test]
fn a_tuning_capacity_can_be_raised_with_set() {
    let p = kernel_file("archive_set", ARCHIVE);
    let draws = run(&p, &["cap=50"], 30, 2).unwrap();
    assert!(draws.iter().all(|i| stat(i, "arch") == 30.0));
    let e = run(&p, &["cap=0"], 1, 1).unwrap_err();
    assert!(e.contains("cap"), "{e}");
}

/// Locals, nested arrays and whole-array assignment: the variable keeps
/// its own capacity, at every level.
#[test]
fn every_way_of_filling_an_array_respects_the_capacity() {
    let src = |body: &str| {
        format!(
            "kernel locals {{\n  step {{\n{body}\n    propose(q + 0.5 * std_normal_rng(dim), 0);\n  }}\n}}\n"
        )
    };
    let ok = src(
        "    array[<= 3] real xs;\n    append(xs, 1);\n    append(xs, 2);\n    \
         array[<= 2] array[<= 3] real nested;\n    append(nested, xs);\n    \
         array[<= 3] real ys = xs;\n    ys = nested[1];\n    \
         stat(\"n\", size(ys) + nested[1, 2]);",
    );
    let p = kernel_file("ok", &ok);
    assert!(run(&p, &[], 2, 2)
        .unwrap()
        .iter()
        .all(|i| stat(i, "n") == 4.0));

    for (tag, body, want) in [
        (
            "append",
            "    array[<= 2] real xs;\n    append(xs, 1);\n    append(xs, 2);\n    append(xs, 3);",
            "`xs` is full",
        ),
        (
            "assignment",
            "    array[] real big;\n    for (i in 1:4) append(big, i);\n    \
             array[<= 3] real xs;\n    xs = big;",
            "`xs` holds at most 3 elements",
        ),
        (
            "initializer",
            "    array[] real big;\n    for (i in 1:4) append(big, i);\n    \
             array[<= 3] real xs = big;",
            "`xs` holds at most 3 elements",
        ),
        (
            "nested",
            "    array[] real big;\n    for (i in 1:4) append(big, i);\n    \
             array[<= 2] array[<= 3] real nested;\n    append(nested, big);",
            "`nested` holds at most 3 elements",
        ),
    ] {
        let p = kernel_file(tag, &src(body));
        let e = run(&p, &[], 1, 0).unwrap_err();
        assert!(e.contains(want), "{tag}: {e:?} lacks {want:?}");
        assert!(e.contains("kernel `locals`"), "{tag}: {e}");
    }
}

/// Arrays without a capacity still run on this backend (the checker only
/// warns about them).
#[test]
fn an_array_without_a_capacity_still_runs() {
    let src =
        "kernel free {\n  step {\n    array[] real xs;\n    for (i in 1:100) append(xs, i);\n    \
               stat(\"n\", size(xs));\n    propose(q + 0.5 * std_normal_rng(dim), 0);\n  }\n}\n";
    let p = kernel_file("free", src);
    assert!(run(&p, &[], 1, 1)
        .unwrap()
        .iter()
        .all(|i| stat(i, "n") == 100.0));
}
