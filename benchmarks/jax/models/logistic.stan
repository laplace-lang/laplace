data {
  int<lower=1> N;
  int<lower=1> D;
  matrix[N, D] X;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  real alpha;
  vector[D] beta;
}
model {
  target += bernoulli_logit_lpmf(y | alpha + X * beta);
  target += normal_lpdf(alpha | 0, 2) + normal_lpdf(beta | 0, 1);
}
