# Data for lotka_volterra.stan: the system integrated by RK4 (step 1e-3)
# from fixed true values, observed with lognormal noise. Deterministic.
set.seed(20261129)
alpha <- 0.55; beta <- 0.028; gamma <- 0.80; delta <- 0.024
z0 <- c(33, 6); sigma <- c(0.25, 0.25); T <- 20; ts <- 1:T
f <- function(z) c((alpha - beta * z[2]) * z[1], (-gamma + delta * z[1]) * z[2])
h <- 1e-3; z <- z0; out <- matrix(0, T, 2); t <- 0
for (i in seq_len(T)) {
  while (t < ts[i] - 1e-12) {
    k1 <- f(z); k2 <- f(z + h / 2 * k1); k3 <- f(z + h / 2 * k2); k4 <- f(z + h * k3)
    z <- z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); t <- t + h
  }
  out[i, ] <- z
}
y_init <- z0 * exp(sigma * rnorm(2))
y <- out * exp(matrix(rnorm(2 * T), T, 2) %*% diag(sigma))
writeLines(jsonlite::toJSON(list(T = T, ts = ts, y_init = y_init, y = y), digits = NA, auto_unbox = TRUE),
           "lotka_volterra.json")
