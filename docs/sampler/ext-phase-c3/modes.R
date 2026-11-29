# Per-chain behaviour of the worst identifiable quantities: do chains sit in
# different function-space modes (separated, rarely switching), or mix slowly?
suppressMessages(library(posterior))
fs <- commandArgs(TRUE); d <- lapply(fs, function(f) read.csv(f, comment.char = "#"))
fcols <- grep("^f\\.", names(d[[1]]), value = TRUE)
arr <- aperm(simplify2array(lapply(d, function(x) as.matrix(x[, c("lp__", "sigma", fcols)]))), c(1, 3, 2))
s <- summarise_draws(as_draws_array(arr), "rhat", "ess_bulk")
worst <- head(s[order(s$ess_bulk), ], 3)
print(as.data.frame(worst), digits = 4)
for (v in c(worst$variable, "lp__")) {
  x <- sapply(d, `[[`, v)
  w <- nrow(x) %/% 5
  win <- sapply(1:5, function(i) colMeans(x[((i - 1) * w + 1):(i * w), , drop = FALSE]))
  cat(sprintf("\n%s: pooled sd %.3f; per chain mean (sd), then the mean of each fifth of the run:\n", v, sd(x)))
  for (c in seq_len(ncol(x))) cat(sprintf("  chain %d: %7.3f (%.3f) | %s\n", c, mean(x[, c]), sd(x[, c]),
    paste(sprintf("%7.3f", win[c, ]), collapse = " ")))
  # Bimodality of the pooled draws: share of draws below the pooled median of chain means.
  h <- hist(x, breaks = 30, plot = FALSE)
  cat("  pooled histogram:", paste(sprintf("%d", h$counts), collapse = " "), "\n")
}
