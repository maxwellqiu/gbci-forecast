# Dev-run archive (Task 7)

`dev_run.py` is the throwaway script that produced every run in `../bayes-dev-log.md`.
It asserts that only the WHO dev origins (2004, 2006) are fitted. `runs/` holds each
run's summary JSON (settings, MASE/coverage vs the ensemble, wall time) and its
convergence diagnostics. Per-cell forecasts and probabilities were not archived (size).
Archived after the `bayes-frozen` tag; nothing here changes the frozen model.
