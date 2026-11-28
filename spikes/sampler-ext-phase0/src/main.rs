use bridgestan::{open_library, Model};
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let lib = open_library(&a[1]).unwrap();
    let data = std::ffi::CString::new(a[2].clone()).unwrap();
    let m = Model::new(&lib, Some(data), 1).unwrap();
    let n = m.param_unc_num();
    let x: Vec<f64> = (0..n).map(|i| 0.1 * i as f64 - 0.3).collect();
    let (mut g, mut h) = (vec![0.0; n], vec![0.0; n * n]);
    let reps = 2000;
    let t = Instant::now();
    for _ in 0..reps { m.log_density_gradient(&x, true, true, &mut g).unwrap(); }
    let tg = t.elapsed().as_secs_f64() / reps as f64;
    let t = Instant::now();
    for _ in 0..reps { m.log_density_hessian(&x, true, true, &mut g, &mut h).unwrap(); }
    let th = t.elapsed().as_secs_f64() / reps as f64;
    let v: Vec<f64> = (0..n).map(|i| 1.0 + i as f64).collect();
    let mut hv = vec![0.0; n];
    let t = Instant::now();
    for _ in 0..reps { m.log_density_hessian_vector_product(&x, &v, true, true, &mut hv).unwrap(); }
    let thv = t.elapsed().as_secs_f64() / reps as f64;
    // reference: central differences of the gradient, h = 1e-5
    let mut maxrel: f64 = 0.0;
    for j in 0..n {
        let (mut xp, mut xm) = (x.clone(), x.clone());
        xp[j] += 1e-5; xm[j] -= 1e-5;
        let (mut gp, mut gm) = (vec![0.0; n], vec![0.0; n]);
        m.log_density_gradient(&xp, true, true, &mut gp).unwrap();
        m.log_density_gradient(&xm, true, true, &mut gm).unwrap();
        for i in 0..n {
            let fd = (gp[i] - gm[i]) / 2e-5;
            let rel = (h[i * n + j] - fd).abs() / fd.abs().max(1.0);
            maxrel = maxrel.max(rel);
        }
    }
    let mut hvmax: f64 = 0.0;
    for i in 0..n { let s: f64 = (0..n).map(|j| h[i*n+j]*v[j]).sum(); hvmax = hvmax.max((s-hv[i]).abs()/s.abs().max(1.0)); }
    println!("dim={n} info_adhess={} grad={:.2}us hess={:.2}us ({:.1}x grad) hvp={:.2}us ({:.1}x grad) maxrel(H vs FD-of-grad)={:.1e} maxrel(Hv vs H*v)={:.1e}",
        m.info().to_string_lossy().contains("BRIDGESTAN_AD_HESSIAN=true"), tg*1e6, th*1e6, th/tg, thv*1e6, thv/tg, maxrel, hvmax);
}
