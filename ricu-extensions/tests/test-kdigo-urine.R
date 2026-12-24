# Checks of the urine output part of the KDIGO staging on synthetic stays (no patient data needed).
# Run from the repository root, with ricu installed: Rscript ricu-extensions/tests/test-kdigo-urine.R

library(ricu)
library(data.table)
source("ricu-extensions/callbacks/callback-kdigo.R")

# Stage a single stay from measurement hours and volumes in mL, as load_concepts("kdigo_urine") would
stage <- function(time, urine, kg = 70, weight_id = 1L) {
  x <- as_ts_tbl(data.table(stay_id = 1L, time = hours(time), val = as.double(urine)), "stay_id", "time", hours(1L))
  rate <- urine_rate(x)
  setnames(rate, data_vars(rate), "urine_rate")
  rate <- rate[, list(urine_rate = max(urine_rate)), by = c("stay_id", "time")]
  weight <- as_id_tbl(data.table(stay_id = weight_id, weight = kg), "stay_id")
  res <- kdigo_urine(urine_rate = rate, weight = weight)
  res <- res[stay_id == 1L & !is.na(time)]
  list(max = max(res$kdigo_urine), onset = as.integer(res[kdigo_urine > 0]$time[1L]))
}

check <- function(what, actual, max, onset = NA_integer_) {
  ok <- actual$max == max && identical(actual$onset, as.integer(onset))
  cat(if (ok) "ok    " else "FAILED", what, "\n")
  ok
}

h <- 1:48
res <- c(
  # Table 16 of the YAIB paper, hourly measurements at 70kg
  check("hourly, 1.0 mL/kg/h: no AKI", stage(h, rep(70, 48)), 0),
  check("hourly, 0.6 mL/kg/h: no AKI", stage(h, rep(42, 48)), 0),
  check("hourly, 0.4 mL/kg/h: stage 2", stage(h, rep(28, 48)), 2, 6),
  check("hourly, 0.2 mL/kg/h: stage 3", stage(h, rep(14, 48)), 3, 6),
  check("0.4 mL/kg/h for 8h only: stage 1", stage(h, ifelse(h <= 8, 28, 140)), 1, 6),
  check("no urine for 12h: stage 3", stage(1:12, rep(0, 12)), 3, 6),
  check("one hour without urine: no AKI", stage(h, ifelse(h == 20, 0, 70)), 0),
  # The result must not depend on how often urine is recorded
  check("every 2h, 0.4 mL/kg/h: stage 2", stage(seq(2, 48, 2), rep(56, 24)), 2, 8),
  check("every 4h, 0.4 mL/kg/h: stage 2", stage(seq(4, 48, 4), rep(112, 12)), 2, 12),
  check("every 6h, 0.4 mL/kg/h: stage 2", stage(seq(6, 48, 6), rep(168, 8)), 2, 12),
  check("every 6h, 0.6 mL/kg/h: no AKI", stage(seq(6, 48, 6), rep(252, 8)), 0),
  check("every 8h, 0.52 mL/kg/h: no AKI", stage(seq(8, 48, 8), rep(0.52 * 70 * 8, 6)), 0),
  # Volumes recorded within the same hour are added up
  check("3 x 20 mL per hour: no AKI", stage(rep(h, each = 3), rep(20, 144)), 0),
  # Unknown hours are not evidence of oliguria
  check("a single measurement: no AKI", stage(10, 30), 0),
  check("gap above 24h: no AKI", stage(c(1:5, 40), c(rep(70, 5), 30)), 0),
  # Weight: 75kg if missing, also if the stay has no weight row
  check("no weight row, 15 mL/h: stage 3", stage(h, rep(15, 48), weight_id = 2L), 3, 6),
  check("weight NA, 45 mL/h: no AKI", stage(h, rep(45, 48), kg = NA_real_), 0)
)

if (!all(res)) quit(status = 1L)
