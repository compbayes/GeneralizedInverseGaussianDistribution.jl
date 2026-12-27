# Reference values from the R package GIGrvg, for test/reference.jl. Run from this directory with
#   Rscript make_reference.R
# GIGrvg uses the same parametrization: dgig(x, lambda, chi, psi) and rgig(n, lambda, chi, psi).

library(GIGrvg)

header <- sprintf("# GIGrvg %s, %s", packageVersion("GIGrvg"), R.version.string)
write_reference <- function(table, file) {
  writeLines(header, file)
  suppressWarnings(write.table(table, file, append = TRUE, sep = ",", row.names = FALSE, quote = FALSE))
}

parameters <- rbind(
  # mode shift
  c(2, 1.5, 0.8), c(0.4, 3, 4), c(30, 10, 2), c(1.5, 1e-4, 1),
  # no mode shift
  c(0.3, 0.6, 0.7), c(0.95, 0.2, 0.5), c(1, 0.01, 1),
  # small lambda and omega
  c(0, 0.01, 0.5), c(0.5, 0.001, 2), c(0.1, 1e-6, 1),
  # negative lambda
  c(-2, 1.5, 0.8), c(-0.5, 0.5, 0.9), c(-0.3, 0.02, 0.6),
  # boundary cases
  c(2.5, 0, 1.2), c(-2.5, 1.2, 0),
  # large |lambda|, as for a variance given many observations
  c(-24.5, 1e-6, 100), c(-217, 0.01, 1), c(-499.5, 10, 0.01), c(217, 1, 50)
)
colnames(parameters) <- c("lambda", "chi", "psi")

set.seed(20261227)
n <- 10000
draws <- apply(parameters, 1, function(p) rgig(n, p[1], p[2], p[3]))

# The log density at quantiles of the draws, and further out on both sides
density <- do.call(rbind, lapply(seq_len(nrow(parameters)), function(i) {
  p <- unname(parameters[i, ])
  q <- unname(quantile(draws[, i], c(0.001, 0.1, 0.5, 0.9, 0.999)))
  x <- signif(c(q[1] / 3, q, 3 * q[5]), 6)
  data.frame(lambda = p[1], chi = p[2], psi = p[3], x = x,
             logpdf = sprintf("%.17g", dgig(x, p[1], p[2], p[3], log = TRUE)))
}))

write_reference(density, "logpdf.csv")
write_reference(parameters, "parameters.csv")
colnames(draws) <- paste0("set", seq_len(ncol(draws)))
write_reference(signif(draws, 7), "draws.csv") # column i has the draws for row i of parameters.csv
