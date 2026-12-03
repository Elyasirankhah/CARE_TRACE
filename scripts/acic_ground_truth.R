# Official ACIC 2016 generator. Writes ground truth only.
# Args: parameter number, first simulation, last simulation, output csv.
# Does not relabel x_1..x_58.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4L) {
  stop("usage: acic_ground_truth.R parameter start end output.csv")
}
parameter <- as.integer(args[[1L]])
start <- as.integer(args[[2L]])
end <- as.integer(args[[3L]])
output <- args[[4L]]

lib <- file.path("data", "acic", "r-lib")
library(aciccomp2016, lib.loc = lib)

column_names <- names(input_2016)
expected <- paste0("x_", seq_along(column_names))
if (!identical(column_names, expected)) {
  stop("input_2016 column names changed; refuse to assume a clinical dictionary")
}

dir.create(dirname(output), recursive = TRUE, showWarnings = FALSE)
rows <- vector("list", end - start + 1L)
for (simulation in seq.int(start, end)) {
  generated <- dgp_2016(input_2016, parameter, simulation)
  treatment <- as.integer(generated$z)
  if (!all(treatment %in% c(0L, 1L))) {
    stop("treatment coding from dgp_2016 was not 0/1")
  }
  contrast <- as.numeric(generated$mu.1) - as.numeric(generated$mu.0)
  rows[[simulation - start + 1L]] <- data.frame(
    simulation = simulation,
    n = length(treatment),
    prevalence = mean(treatment),
    ate = mean(contrast),
    att = mean(contrast[treatment == 1L]),
    stringsAsFactors = FALSE
  )
  rm(generated)
}
write.csv(do.call(rbind, rows), output, row.names = FALSE)
