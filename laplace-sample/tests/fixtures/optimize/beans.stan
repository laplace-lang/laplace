data { int<lower=1> N; vector[N] day; vector[N] cm; }
parameters { real<lower=0> height; real<lower=0> midpoint; real<lower=0> speed; real<lower=0> sigma; }
model {
  height ~ normal(50, 20); midpoint ~ normal(20, 10); speed ~ normal(0, 1); sigma ~ normal(0, 5);
  cm ~ normal(height * inv_logit(speed * (day - midpoint)), sigma);
}
