//! JAX step 1: `kernel name : jax` only adds checks. A marked kernel runs
//! on this (Rust) backend exactly as the unmarked one: same draws, bit for
//! bit, with the same seed.

use std::sync::Arc;

use laplace_sample::runner::{chain_rng, run_chain, Init, Sampler};
use laplace_sample::target::analytic::DiagGaussian;
use laplace_sample::target::Target;

fn draws(path: &str) -> Vec<Vec<f64>> {
    let t: Arc<dyn Target> = Arc::new(DiagGaussian::std_normal(4));
    let sampler = Sampler::from_arg(path, &[]).unwrap();
    let mut k = sampler.build(t.clone(), 100, 50).unwrap();
    let mut out = vec![];
    run_chain(
        t.as_ref(),
        k.as_mut(),
        &Init::Radius(2.0),
        100,
        50,
        &mut chain_rng(11, 1),
        |_| Ok(()),
        |s, _, _| {
            out.push(s.q.clone());
            Ok(())
        },
    )
    .unwrap();
    out
}

#[test]
fn a_marked_kernel_runs_exactly_like_the_unmarked_one() {
    let shipped = concat!(env!("CARGO_MANIFEST_DIR"), "/kernels/mala.lapkernel");
    // The shipped twin is marked (it runs on the JAX backend too).
    let src = std::fs::read_to_string(shipped).unwrap();
    assert!(src.contains("kernel mala : jax(float32) {"));
    let dir = env!("CARGO_TARGET_TMPDIR");
    let plain = format!("{dir}/jax_marker_plain_mala.lapkernel");
    let marked = format!("{dir}/jax_marker_marked_mala.lapkernel");
    std::fs::write(
        &plain,
        src.replace("kernel mala : jax(float32) {", "kernel mala {"),
    )
    .unwrap();
    std::fs::write(&marked, &src).unwrap();
    let (a, b) = (draws(&plain), draws(&marked));
    assert_eq!(a.len(), 50);
    assert_eq!(a, b);
}
