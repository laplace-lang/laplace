data {
  int<lower=1> J;
  vector[J] y;
  vector<lower=0>[J] sigma;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[J] theta_tilde;
}
model {
  target += normal_lpdf(y | mu + tau * theta_tilde, sigma);
  target += normal_lpdf(mu | 0, 5) + cauchy_lpdf(tau | 0, 5) + std_normal_lpdf(theta_tilde);
}
