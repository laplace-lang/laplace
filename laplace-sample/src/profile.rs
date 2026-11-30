//! Wall-time counters for the `.lapkernel` interpreter (A3 review, item 2).
//!
//! Only with `--features profile`; otherwise [`time`] is a plain call and
//! nothing is recorded. Counters are per thread: run one chain per thread
//! and read them on that thread.

#[cfg(feature = "profile")]
mod imp {
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::time::{Duration, Instant};

    thread_local! {
        static COUNTERS: RefCell<BTreeMap<String, (Duration, u64)>> = RefCell::default();
    }

    pub fn time<T>(label: impl FnOnce() -> String, f: impl FnOnce() -> T) -> T {
        let t0 = Instant::now();
        let out = f();
        let dt = t0.elapsed();
        COUNTERS.with(|c| {
            let mut c = c.borrow_mut();
            let e = c.entry(label()).or_default();
            e.0 += dt;
            e.1 += 1;
        });
        out
    }

    pub fn take() -> Vec<(String, Duration, u64)> {
        COUNTERS.with(|c| {
            std::mem::take(&mut *c.borrow_mut())
                .into_iter()
                .map(|(k, (d, n))| (k, d, n))
                .collect()
        })
    }
}

#[cfg(feature = "profile")]
pub use imp::{take, time};

/// Without the feature: just run `f`.
#[cfg(not(feature = "profile"))]
#[inline(always)]
pub fn time<T>(_label: impl FnOnce() -> String, f: impl FnOnce() -> T) -> T {
    f()
}
