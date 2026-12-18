# Cross-check: do the R and Python engines produce the same numbers?
#   Rscript R/crosscheck.R [data_dir] [python_output_dir]
# Run the Python back-tests and forecast on the same data first. Exits with
# status 1 if any value differs by more than 1e-6 (relative), or if a value
# exists in one engine's output but not in the other's. Cells that neither
# engine can compute (a county lacking an input) are counted in
# no_value_in_either and listed in output/crosscheck/no_value_cells.csv; they
# are not a disagreement. Disagreements are listed in
# output/crosscheck/disagreements.csv.
# In RStudio: setwd() to the repository, optionally set data_dir / py_out, then source() this file.

source("R/hnf_engine.R")
args <- commandArgs(trailingOnly = TRUE)
if (!exists("data_dir")) data_dir <- if (length(args) >= 1) args[1] else "data/processed"
if (!exists("py_out")) py_out <- if (length(args) >= 2) args[2] else "output"
cfg <- hnf_config(".")
tol <- 1e-6
rows <- list()
no_value <- list()
mismatch <- list()
cat(R.version.string, "| data.table", as.character(packageVersion("data.table")), "\n")

# Compare one table; m holds the key columns plus r_value and py_value.
compare <- function(run, table, m, keys) {
  has_r <- !is.na(m$r_value)
  has_py <- !is.na(m$py_value)
  both <- has_r & has_py
  rel <- abs(m$r_value - m$py_value) / pmax(abs(m$py_value), 1)
  rel[!both] <- NA
  if (any(!has_r & !has_py)) {
    no_value[[length(no_value) + 1]] <<- data.table(run = run, table = table,
                                                    m[!has_r & !has_py, keys, with = FALSE])
  }
  bad <- xor(has_r, has_py) | (both & rel >= tol)
  if (any(bad)) {
    mismatch[[length(mismatch) + 1]] <<- data.table(run = run, table = table,
                                                    m[bad, c(keys, "r_value", "py_value"), with = FALSE])
  }
  data.table(run = run, table = table, compared = sum(both),
             no_value_in_either = sum(!has_r & !has_py),
             only_in_one = sum(xor(has_r, has_py)),
             max_rel_diff = if (any(both)) max(rel, na.rm = TRUE) else 0)
}

for (run in c("production", "testA10", "testA5", "testB5")) {
  py_file <- file.path(py_out, run, "summary.csv")
  if (!file.exists(py_file)) { message("no Python output for ", run, "; skipped"); next }
  r <- hnf_run(run, cfg, data_dir)
  py <- fread(py_file, colClasses = c(geoid = "character", date = "character"))
  keys <- c("geoid", "date", "horizon", "scenario", "measure")
  m <- merge(r$summary[, c(keys, "value"), with = FALSE],
             py[, .(geoid, date, horizon, scenario, measure, py_value = value)], by = keys, all = TRUE)
  setnames(m, "value", "r_value")
  rows[[length(rows) + 1]] <- compare(run, "summary", m, keys)
  if (!is.null(r$errors)) {
    pe <- fread(file.path(py_out, run, "errors.csv"), colClasses = c(geoid = "character"))
    ekeys <- c("geoid", "measure", "method")
    me <- merge(r$errors[, .(geoid, measure, method, r_value = forecast)],
                pe[, .(geoid, measure, method, py_value = forecast)], by = ekeys, all = TRUE)
    rows[[length(rows) + 1]] <- compare(run, "errors", me, ekeys)
  }
}
report <- rbindlist(rows)
report[, agree := max_rel_diff < tol & only_in_one == 0]
print(report)
out_dir <- file.path(py_out, "crosscheck")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
fwrite(report, file.path(out_dir, "r_vs_python.csv"))
for (f in c("no_value_cells.csv", "disagreements.csv")) unlink(file.path(out_dir, f))
if (length(no_value)) {
  nv <- rbindlist(no_value, fill = TRUE)
  fwrite(nv, file.path(out_dir, "no_value_cells.csv"))
  cat("\nCells that neither engine can compute (listed in ", file.path(out_dir, "no_value_cells.csv"),
      "):\n", sep = "")
  print(nv[, .(cells = .N), by = .(run, table, geoid)])
}
if (length(mismatch)) {
  dis <- rbindlist(mismatch, fill = TRUE)
  fwrite(dis, file.path(out_dir, "disagreements.csv"))
  cat("\nCells where the engines disagree (listed in ", file.path(out_dir, "disagreements.csv"),
      "):\n", sep = "")
  print(dis[, .(cells = .N), by = .(run, table, geoid)])
}
if (!all(report$agree)) {
  msg <- "R and Python disagree; see the tables above."
  if (interactive()) stop(msg) else { message(msg); quit(status = 1) }
}
cat("\nR and Python engines agree on every value either of them computes.\n")
