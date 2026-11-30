suppressMessages(library(posterior)); fs <- commandArgs(TRUE)[-1]; name <- commandArgs(TRUE)[1]
d <- lapply(fs, function(f) read.csv(f, comment.char = "#"))
idf <- grep("^(lp__|sigma|f\\.|theta\\.|z_init\\.)", names(d[[1]]), value = TRUE)
a <- aperm(simplify2array(lapply(d, function(x) as.matrix(x[, idf, drop = FALSE]))), c(1, 3, 2))
s <- summarise_draws(as_draws_array(a), "rhat", "ess_bulk"); w <- which.min(s$ess_bulk)
cat(sprintf("%s: %d chains x %d  max R-hat=%.4f  min bulk ESS=%.0f (%s)  median=%.0f  divergent=%d\n", name, length(d), nrow(d[[1]]),
  max(s$rhat), s$ess_bulk[w], s$variable[w], median(s$ess_bulk), sum(sapply(d, function(x) sum(x$divergent__)))))
