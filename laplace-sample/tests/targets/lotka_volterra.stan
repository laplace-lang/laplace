// Extensions C3 benchmark target (report only, not in the suite): an ODE
// model, whose every density evaluation integrates the system (ode_rk45),
// so a population's barrier cost is small next to the work between
// barriers. Predator-prey after Carpenter's "Predator-Prey Population
// Dynamics" case study; data simulated by make_lotka_volterra.R.
functions {
  vector dz_dt(real t, vector z, real alpha, real beta, real gamma, real delta) {
    vector[2] dz;
    dz[1] = (alpha - beta * z[2]) * z[1];
    dz[2] = (-gamma + delta * z[1]) * z[2];
    return dz;
  }
}
data {
  int<lower=1> T;
  array[T] real ts;
  array[2] real<lower=0> y_init;
  array[T, 2] real<lower=0> y;
}
parameters {
  array[4] real<lower=0> theta;   // alpha, beta, gamma, delta
  vector<lower=0>[2] z_init;
  array[2] real<lower=0> sigma;
}
transformed parameters {
  array[T] vector[2] z = ode_rk45_tol(dz_dt, z_init, 0, ts, 1e-6, 1e-6, 1000,
                                      theta[1], theta[2], theta[3], theta[4]);
}
model {
  theta[{1, 3}] ~ normal(1, 0.5);
  theta[{2, 4}] ~ normal(0.05, 0.05);
  sigma ~ lognormal(-1, 1);
  z_init ~ lognormal(log(10), 1);
  for (k in 1:2) {
    y_init[k] ~ lognormal(log(z_init[k]), sigma[k]);
    y[ : , k] ~ lognormal(log(z[ : , k]), sigma[k]);
  }
}
