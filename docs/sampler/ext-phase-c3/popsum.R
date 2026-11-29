# Population run summary over identifiable quantities (lp__, scales, f):
# worst nested R-hat (rank-normalized) and worst population ESS, as
# laplace_population_summary() computes them.
suppressMessages(library(posterior))
a <- commandArgs(TRUE); name <- a[1]; fs <- a[-1]
pop <- as.integer(sub(".*-([0-9]+)-[0-9]+\\.csv$", "\\1", fs)); K <- max(pop)
d <- lapply(fs, function(f) read.csv(f, comment.char = "#"))
idf <- grep("^(lp__|sigma|f\\.|f_new\\.|theta\\.|z_init\\.)", names(d[[1]]), value = TRUE)
r <- t(sapply(idf, function(v) {
  x <- sapply(d, `[[`, v); z <- z_scale(x)
  m <- sapply(1:K, function(k) rowMeans(z[, pop == k, drop = FALSE]))
  c(nrhat = rhat_nested(z, superchain_ids = pop),
    ess = ess_basic(m) * var(as.vector(z)) / var(as.vector(m)), ess_members = ess_bulk(x))
}))
w <- which.min(r[, "ess"])
cat(sprintf("%s: K=%d N=%d draws/member=%d  max nested R-hat=%.4f  min population ESS=%.0f (%s; members' ESS %.0f)  median population ESS=%.0f\n",
  name, K, sum(pop == 1), nrow(d[[1]]), max(r[, "nrhat"]), r[w, "ess"], idf[w], r[w, "ess_members"], median(r[, "ess"])))
