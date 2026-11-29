# NUTS diagnostics for one model's CSVs: tree depth, divergences, ESS, time.
suppressMessages(library(posterior))
args <- commandArgs(trailingOnly = TRUE)
files <- args[-1]; name <- args[1]
read1 <- function(f) {
  lines <- readLines(f)
  el <- grep("Elapsed|seconds", lines, value = TRUE)
  d <- read.csv(text = lines[!startsWith(lines, "#")])
  list(d = d, el = el)
}
r <- lapply(files, read1)
d <- lapply(r, `[[`, "d")
pars <- setdiff(names(d[[1]]), grep("__$", names(d[[1]]), value = TRUE))
arr <- simplify2array(lapply(d, function(x) as.matrix(x[, pars])))  # iter x par x chain
arr <- aperm(arr, c(1, 3, 2))
s <- summarise_draws(as_draws_array(arr), "rhat", "ess_bulk", "ess_tail")
td <- unlist(lapply(d, `[[`, "treedepth__"))
lf <- sum(unlist(lapply(d, `[[`, "n_leapfrog__")))
cat(sprintf("%s dim=%d mean_depth=%.2f max_depth=%d at_10=%.1f%% divergent=%d leapfrog=%d max_rhat=%.3f min_bulk=%.0f min_tail=%.0f stepsize=%s\n",
  name, length(pars), mean(td), max(td), 100 * mean(td >= 10),
  sum(unlist(lapply(d, `[[`, "divergent__"))), lf,
  max(s$rhat, na.rm = TRUE), min(s$ess_bulk, na.rm = TRUE), min(s$ess_tail, na.rm = TRUE),
  paste(sprintf("%.3g", sapply(d, function(x) x$stepsize__[1])), collapse = ",")))
cat(r[[1]]$el, sep = "\n")
# Identifiable quantities only: lp__, scales, intercepts, function values.
idf <- grep("^(lp__|sigma|alpha|.*_tau|f\\.|f1\\.|f2\\.|eta\\.|f_new\\.)", names(d[[1]]), value = TRUE)
a2 <- aperm(simplify2array(lapply(d, function(x) as.matrix(x[, idf, drop = FALSE]))), c(1, 3, 2))
s2 <- summarise_draws(as_draws_array(a2), "rhat", "ess_bulk", "ess_tail")
w <- s2$variable[which.min(s2$ess_bulk)]
cat(sprintf("  identifiable (%d): max_rhat=%.3f min_bulk=%.0f (%s) median_bulk=%.0f min_tail=%.0f lp_bulk=%.0f\n",
  length(idf), max(s2$rhat), min(s2$ess_bulk), w, median(s2$ess_bulk), min(s2$ess_tail),
  s2$ess_bulk[s2$variable == "lp__"]))
