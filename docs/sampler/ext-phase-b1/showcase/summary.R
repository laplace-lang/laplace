# B1 showcase summary: one row per run.
#   Rscript summary.R <test_reg.json> <run dir>...
# ESS on identifiable quantities only (lp__, sigma, alpha, f_tau, the
# fitted values f.i): the networks' raw weights have sign and permutation
# symmetries. ESS/s divides by the sampling seconds summed over chains, as
# the A5 survey did, and by the wall time of the whole run (compile cached;
# warmup, and for optimize the L-BFGS, included). Held-out: mean log
# predictive density over the M test points, log mean_s N(y | alpha_s +
# f_s(x), sigma_s).
suppressMessages({ library(posterior); library(jsonlite) })
args <- commandArgs(trailingOnly = TRUE)
test <- fromJSON(args[1]); Xt <- as.matrix(test$X); yt <- test$y
logmeanexp <- function(x) { m <- max(x); m + log(mean(exp(x - m))) }
for (dir in args[-1]) {
  files <- readLines(file.path(dir, "paths.txt"))
  err <- readLines(file.path(dir, "err.txt"))
  wall <- as.numeric(sub("wall ([0-9.]+) s", "\\1", readLines(file.path(dir, "wall.txt"))))
  samp <- sum(as.numeric(sub(".* ([0-9.]+) s sampling.*", "\\1", grep("s sampling", err, value = TRUE))))
  d <- lapply(files, function(f) read.csv(text = readLines(f)[!startsWith(readLines(f), "#")]))
  idf <- grep("^(lp__|sigma|alpha|f_tau|f\\.[0-9]+)$", names(d[[1]]), value = TRUE)
  arr <- aperm(simplify2array(lapply(d, function(x) as.matrix(x[, idf]))), c(1, 3, 2))
  s <- summarise_draws(as_draws_array(arr), "mean", "rhat", "ess_bulk", "ess_tail")
  get <- function(v, k) s[[k]][s$variable == v]
  fs <- s[grepl("^f\\.", s$variable), ]
  # Held-out density from every kept draw of every chain.
  all <- do.call(rbind, d)
  H <- 8; P <- ncol(Xt)
  lp <- sapply(seq_len(nrow(all)), function(i) {
    r <- all[i, ]
    W <- matrix(unlist(r[paste0("f_W.", rep(1:H, P), ".", rep(1:P, each = H))]), H, P)
    b <- unlist(r[paste0("f_b.", 1:H)]); v <- unlist(r[paste0("f_v.", 1:H)])
    mu <- r$alpha + tanh(sweep(Xt %*% t(W), 2, b, "+")) %*% v
    dnorm(yt, mu, r$sigma, log = TRUE)
  })
  lpd <- mean(apply(lp, 1, logmeanexp))
  ngrad <- sum(unlist(lapply(d, `[[`, "n_grad__")))
  cat(sprintf(paste0(
    "%s: %d chains x %d kept; wall %.1f s, sampling %.1f s (summed over chains); ",
    "kept-draw gradients %d (%.0f per kept draw)\n",
    "  ESS bulk: lp__ %.0f, sigma %.0f, alpha %.0f, f_tau %.0f, f min %.0f (median %.0f); min tail %.0f; max R-hat %.3f\n",
    "  ESS/s (sampling s): lp__ %.2f, worst %.2f | ESS/s (wall): lp__ %.2f, worst %.2f\n",
    "  posterior means: sigma %.4f, f_tau %.3f, lp__ %.1f | held-out mean log predictive density %.4f\n"),
    basename(dir), length(d), nrow(d[[1]]), wall, samp, ngrad, ngrad / nrow(all),
    get("lp__", "ess_bulk"), get("sigma", "ess_bulk"), get("alpha", "ess_bulk"),
    get("f_tau", "ess_bulk"), min(fs$ess_bulk), median(fs$ess_bulk), min(s$ess_tail), max(s$rhat),
    get("lp__", "ess_bulk") / samp, min(s$ess_bulk) / samp,
    get("lp__", "ess_bulk") / wall, min(s$ess_bulk) / wall,
    get("sigma", "mean"), get("f_tau", "mean"), get("lp__", "mean"), lpd))
}
