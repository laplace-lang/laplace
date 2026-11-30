// Throws at every point: `a + b` adds vectors of sizes N and N + 1, the
// same kind of mistake as axon 0.1.2's affine(X, W, b) (rows(b) for rows(X)).
data {
  int<lower=1> N;
}
parameters {
  real mu;
}
model {
  vector[N] a = rep_vector(mu, N);
  vector[N + 1] b = rep_vector(1, N + 1);
  target += -0.5 * dot_self(a + b);
}
