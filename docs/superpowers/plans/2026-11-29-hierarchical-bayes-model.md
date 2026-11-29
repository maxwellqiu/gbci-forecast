# Hierarchical Bayesian Model and Retrospective GBCI Check Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a proposed hierarchical Bayesian damped-local-linear-trend model (`bayes`) to the `gbci` pipeline. Also add a retrospective GBCI check (confusion matrix, Brier score, calibration) for all models, a takeover rule fixed before testing, and a "required annual decline from the latest year" analysis. Then update the paper.

**Architecture:** A new model module `models/bayes.py` (NumPyro) exposes a fit object with posterior draws. A forecaster wrapper keeps the existing `f(train, h)` contract. Its own backtest runner also returns retrospective on-track probabilities from draws. New modules `retro.py` (retrospective check) and `decline.py` (required decline) are pure functions over existing tables. `evaluate.takeover` decides, on WHO test origins only, whether `bayes` replaces the pre-registered selection as the main projection model. The pre-registered selection (`CANDIDATES`, `select_model`) is untouched.

**Tech Stack:** Python 3.11, existing stack plus `numpyro==0.22.0`, `jax==0.10.2`, `jaxlib==0.10.2` (CPU). Pytest, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-11-29-hierarchical-bayes-model-design.md` (Chinese, approved 2026-11-29). Read it before any task. The earlier spec and plan (`2026-11-27-*`) describe the existing pipeline.

## Global Constraints

- Repo root: the repository root (`gbci-forecast/`). Work on branch `feat/bayes`; merge to `main` with `--no-ff` at the end.
- Do not change `config.CANDIDATES`, `ENSEMBLE_MEMBERS`, `SELECTION_TOL`, `select_model`, or how `selection.json` fields `best`/`second` are computed. `bayes` is never in `CANDIDATES` or the ensemble.
- Modelling scale `y = log(rate)`; `bayes` returns `FORECAST_COLS` like every forecaster, with `y_hat` = posterior-predictive median and bounds = predictive quantiles (2.5/97.5, 10/90).
- `bayes` structure (spec §5.1) is fixed. Only these may change, and only in Task 7 on WHO dev origins 2004 and 2006: window W ∈ {20, 30, None(all)}, prior scales, the φ prior, warmup/samples/chains, centred vs non-centred parametrisation.
- Dev origins `(2004, 2006)`; test origins `(2008, 2010, 2012)`. No code may compute `bayes` results on test origins, GBD or Eurostat before the git tag `bayes-frozen` exists (Task 7).
- Takeover (WHO only): on test origins, at h=10, on identical cells, all three must hold: `mase_bayes <= 1.05 * mase_ensemble`; `|cov95_bayes − 0.95| <= |cov95_ensemble − 0.95|`; `brier_bayes <= brier_ensemble` (retrospective check, test origins).
- Retrospective check: B = mean of observed log rates at o−2, o−1, o; A = mean at o+8, o+9, o+10; all six years observed (not imputed); label = `A <= B + 10*log(0.975)`; call = `p >= 0.5`; Brier is the primary metric.
- `bayes` 2020 baseline = draws of latent level μ[c,2020] from the same fit as the projection (spec Q8). Imputed years are treated as missing by `bayes`.
- Seed 42. NumPyro chains run with `chain_method="sequential"` (deterministic on one machine). Convergence warning if any R-hat > 1.01 or any divergence; it is logged and written to `outputs/<ds>/bayes_diagnostics.csv`, never silently ignored.
- Paper and README in English; no unfavourable result may be dropped.

## Review Focus

1. **Imputed years inside the window** (WHO: 66 imputed country-years). `bayes` must treat them as missing, not as data, and must still forecast those countries. Test in Task 1: `test_bayes_masks_missing_years`.
2. **Regions with one or two countries** (WHO: Sub-Saharan Africa 1, North America 2; GBD "Unclassified" 1). The fit must not fail and those countries must get finite forecasts. Test in Task 1: `test_bayes_singleton_region`.
3. **Countries whose last year is before 2020** (WHO: 2 end in 2018, 2 in 2019). The μ[c,2020] baseline is then a forecast, and the assessment must still produce 2030 and 2040 rows. Test in Task 2: `test_assess_bayes_last_year_before_2020`.
4. **A `bayes` failure must not move old-model numbers.** If `bayes` is missing on some cells, `T1_scores.csv`, `T2_dm.csv` and `selection.json` (`best`, `second`) must equal the `pre-bayes` archive. Test in Task 6: `test_t1_unchanged_when_bayes_present`.
5. **Retrospective samples near the data edge.** Origin 2012 needs observed 2020–2022, and some countries lack 2022 or have it imputed. Such samples are dropped, not filled, and the count is reported. Test in Task 3: `test_retro_drops_imputed_or_missing_years`.

---

### Task 0: Archive, dependencies, CI

**Files:**
- Modify: `requirements.txt`, `requirements.lock`, `.github/workflows/tests.yml` (only if the install step needs changes)

- [ ] **Step 1:** On `main`, run `git tag pre-bayes` and `git push origin pre-bayes`. Copy `outputs/` to `outputs_pre_bayes/` (local only; add `outputs_pre_bayes/` to `.gitignore`).
- [ ] **Step 2:** `git checkout -b feat/bayes`. Add `numpyro`, `jax` to `requirements.txt`. Run `.venv/bin/pip install numpyro==0.22.0 jax==0.10.2 jaxlib==0.10.2`. Check that `pip freeze | grep -E "^(numpy|scipy|pandas)=="` still shows numpy 2.4.6, scipy 1.17.1, pandas 2.3.3. If any changed, stop and report.
- [ ] **Step 3:** Regenerate `requirements.lock` with `pip freeze`. Run `make test`. Expected: 148 passed.
- [ ] **Step 4:** Commit `chore: add numpyro and jax; tag pre-bayes archive`.

### Task 1: The `bayes` model

**Files:**
- Create: `src/gbci/models/bayes.py`, `tests/test_models_bayes.py`
- Modify: `src/gbci/config.py` (add `BAYES`), `src/gbci/models/registry.py`

**Interfaces:**
- Produces:
  - `config.BAYES = dict(window=30, num_warmup=500, num_samples=500, num_chains=4, rhat_max=1.01)`. These are initial values; Task 7 finalises them.
  - `@dataclass BayesFit: ids: list[str]; years: np.ndarray (int); mu: np.ndarray (S, C, T) latent level; delta: np.ndarray (S, C, T); params: dict[str, np.ndarray]; diagnostics: pd.DataFrame (columns: param, rhat, ess, n_divergent)`
  - `fit_bayes(train: pd.DataFrame, groups: pd.Series, missing: pd.DataFrame | None = None, window: int | None = 30, num_warmup=500, num_samples=500, num_chains=4, seed=42) -> BayesFit`. `train` has `unique_id, ds, y`; `groups` maps unique_id → region string (a missing region maps to "Unclassified"); `missing` has `unique_id, ds` rows treated as unobserved.
  - `predict_draws(fit: BayesFit, h: int, seed=42) -> tuple[np.ndarray, np.ndarray]`: returns (`y_draws` of shape (S, C, h), the posterior-predictive log rates, including observation noise, for the h years after each country's own last year; `mu_draws`, the same shape, latent level).
  - `level_draws(fit: BayesFit, year: int, seed=42) -> np.ndarray (S, C)`: latent μ[c, year]. In-sample years use the smoothed state; years after a country's last year use simulation, consistent with `predict_draws` under the same seed.
  - `forecast_bayes(train, h, groups, missing=None, **BAYES) -> pd.DataFrame` (FORECAST_COLS, model `"bayes"`).
  - `registry.get_forecaster(name, profile=PROFILES["who"], groups: pd.Series | None = None, missing: pd.DataFrame | None = None)`: the new keyword arguments are used only by `"bayes"`, which raises `ValueError` if `groups is None`.

- [ ] **Step 1: Write the failing tests** in `tests/test_models_bayes.py`. Use a small fast config (`num_warmup=150, num_samples=150, num_chains=1`) and a fixture `bayes_long` with 6 countries in 2 regions. Region "A" (4 countries, 40 years each) has log-rate slope −0.02/yr plus noise sd 0.02. Region "B" (2 countries, 40 years) has slope +0.005/yr. Tests:
  - `test_forecast_bayes_shape_and_order`: h=10 → 60 rows; `lo95 <= lo80 <= y_hat <= hi80 <= hi95` on every row; `model == "bayes"`.
  - `test_bayes_recovers_declining_trend`: the mean over region A countries of `(y_hat[h=10] − last observed y)` is in `[−0.30, −0.10]`.
  - `test_bayes_deterministic`: two calls with the same seed give identical `y_hat`.
  - `test_bayes_masks_missing_years`: mark 3 interior years of one country as `missing` and set their `y` to 99.0. Forecasts stay finite, and that country's `y_hat[h=1]` is within 0.2 of its last observed `y`.
  - `test_bayes_singleton_region`: add a 7th country alone in region "C" with 15 years. The fit succeeds and its 10 forecast rows are finite.
  - `test_bayes_pools_short_series`: a region-A country with only its last 12 years gets a 10-year change between −0.35 and −0.05 (it borrows A's slope).
  - `test_bayes_window`: with `window=20`, `fit.years` spans at most 20 years per country (assert via `fit.years.max() - fit.years.min() + 1 <= 20` for a single-end-year fixture).
  - `test_get_forecaster_bayes_needs_groups`: `get_forecaster("bayes")` with no groups raises `ValueError`.
- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_models_bayes.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement `models/bayes.py`.** Model (spec §5.1), on each country's last W years (W=None means all):
  - `y[c,t] ~ Normal(mu[c,t], sigma_obs[c])`, masked where unobserved, missing or outside the country's range.
  - `mu[c,t] = mu[c,t−1] + delta[c,t−1] + sigma_level[c]·z1[c,t]`
  - `delta[c,t] = beta[c] + phi·(delta[c,t−1] − beta[c]) + sigma_slope[c]·z2[c,t]`
  - `beta[c] ~ Normal(m[region(c)], tau_beta)`, `m[r] ~ Normal(m_global, tau_region)`
  - `log sigma_*[c] ~ Normal(mean_*, sd_*)`, with shared hyperparameters per sigma type
  - `phi ~ Beta(8, 2)`; the initial state comes from the first observed value and the OLS slope of the first 5 points (as prior means).

  Countries share one calendar grid from the minimum to the maximum year in the window, with masks. Implement the state recursion with `jax.lax.scan` over years, non-centred (z1, z2 standard normal). Use `numpyro.infer.MCMC(NUTS(...), chain_method="sequential")` with `PRNGKey(seed)`. Compute diagnostics with `numpyro.diagnostics.summary`; emit `warnings.warn` when `rhat > rhat_max` or there are divergences. `predict_draws` simulates forward from each draw's last state per country.
- [ ] **Step 4:** Register `"bayes"` in `registry.py` (factory reads `config.BAYES`, binds `groups`, `missing`). Run `.venv/bin/pytest tests/test_models_bayes.py -v` then `make test`. Expected: all PASS; the new test file takes under 3 minutes.
- [ ] **Step 5:** Commit `feat: hierarchical Bayesian damped local linear trend model`.

### Task 2: Draw-based on-track assessment for `bayes`

**Files:**
- Modify: `src/gbci/target.py`, `src/gbci/project.py`, `tests/test_target.py`, `tests/test_project.py`

**Interfaces:**
- Consumes: `fit_bayes`, `predict_draws`, `level_draws` (Task 1).
- Produces:
  - `target.prob_below_draws(draws: np.ndarray, threshold: np.ndarray | float) -> float`: mean of `draws <= threshold`. `threshold` is broadcast per draw; NaN draws are ignored, and the result is NaN if all are NaN.
  - `project.assess_bayes(long_df, groups, missing=None, end_year=2040, checkpoints=CHECKPOINTS, profile=PROFILES["who"]) -> pd.DataFrame` with `project.COLS`. It does one fit. Per draw: baseline = μ[c,2020]; threshold = baseline + (year−2020)·log(0.975); p = `prob_below_draws(y_draws[year], threshold)`. `baseline_rate`, `target_rate` and `y_hat_rate` are exp of draw medians; `lo95_rate`/`hi95_rate` are exp of the 2.5/97.5% quantiles of y.
  - `project.assess_model(long_df, model_name, profile, groups=None, missing=None, end_year=2040) -> pd.DataFrame`: dispatch; `"bayes"` → `assess_bayes`, everything else → existing `assess`.
  - `project.run_assessments(..., main_model: str | None = None, groups=None)`: when `main_model` is given and differs from `best`, `main`, `pre2020`, `covid_interp` and `nofill` use `main_model`. An extra entry `"preregistered"` holds the `best` model's main assessment, and `"second_best"` keeps the pre-registered `second`. Without `main_model` the behaviour is unchanged.

- [ ] **Step 1: Write the failing tests:**
  - `test_prob_below_draws`: draws `[0,1,2,3]`, threshold 1.5 → 0.5; per-draw thresholds `[1,1,3,3]` → 0.75; all-NaN → NaN.
  - `test_assess_bayes_columns_and_years` (synthetic_long plus groups for all four ids): rows for 2030 and 2040 per country, `0 <= p_on_track <= 1`, and `target_rate / baseline_rate == pytest.approx(0.975**10)` at 2030.
  - `test_assess_bayes_last_year_before_2020`: `BBB` ends in 2018 in synthetic_long; it still has 2030 and 2040 rows with finite p.
  - `test_run_assessments_main_model_override`: with a selection.json naming `best="naive"` and `main_model="drift"`, `res["main"].model` is `"drift"` and `res["preregistered"].model` is `"naive"`. Without the override there is no `"preregistered"` key.
- [ ] **Step 2:** Run them; expected FAIL.
- [ ] **Step 3:** Implement the functions above. Use fast BAYES overrides in tests via a `bayes_kwargs` fixture.
- [ ] **Step 4:** `make test`; expected all PASS.
- [ ] **Step 5:** Commit `feat: draw-based GBCI assessment for the Bayesian model`.

### Task 3: Retrospective GBCI check

**Files:**
- Create: `src/gbci/retro.py`, `tests/test_retro.py`

**Interfaces:**
- Produces:
  - `retro_samples(long_df, imputations, bt_keys: pd.DataFrame, horizon=10) -> pd.DataFrame` with columns `unique_id, origin, B, A, target, label`. `bt_keys` are the `(unique_id, origin)` pairs present in the backtest. Samples lacking any of the six observed years, or with any of them imputed, are dropped.
  - `retro_probs_gaussian(bt: pd.DataFrame, samples) -> pd.DataFrame` with columns `unique_id, origin, model, p`, for every model in `bt` that has bounds. Mean = mean of `y_hat` at h=8,9,10; sigma from the h=10 interval via `target.prob_below` (pass `lo95`/`hi95` of h=10 shifted to that mean).
  - `retro_scores(samples, probs, splits: dict[str, tuple[int, ...]], n_boot=2000, seed=42) -> pd.DataFrame` with columns `model, split, n, n_pos, tp, fp, tn, fn, sensitivity, specificity, balanced_acc, brier, brier_lo, brier_hi`. The bootstrap resamples countries.
  - `retro_calibration(samples, probs, bins=(0, .1, .2, .3, .5, 1.0)) -> pd.DataFrame` with columns `model, bin, n, mean_p, frac_pos`.

- [ ] **Step 1: Write the failing tests:**
  - `test_retro_label`: a country with log rates falling 0.03/yr → label True; flat → False. B, A and target are checked numerically (`target == B + 10*log(0.975)`).
  - `test_retro_drops_imputed_or_missing_years`: imputing o+9, or removing o−2, drops that sample; the others are kept.
  - `test_retro_probs_gaussian`: one row per (country, origin, model); a model whose h=8–10 mean is far below target gets p > 0.99.
  - `test_retro_scores_confusion`: hand-built probs `[0.9, 0.2, 0.7, 0.1]` with labels `[T, F, F, T]` → tp=1, fp=1, tn=1, fn=1; Brier `== mean([(0.1)^2, 0.2^2, 0.7^2, 0.9^2])`.
  - `test_retro_scores_no_positives`: all labels False → sensitivity NaN, no exception.
- [ ] **Step 2:** Run; expected FAIL.
- [ ] **Step 3:** Implement `retro.py`.
- [ ] **Step 4:** `make test`; expected all PASS.
- [ ] **Step 5:** Commit `feat: retrospective GBCI check with confusion matrix and Brier score`.

### Task 4: Bayes backtest runner and takeover rule

**Files:**
- Modify: `src/gbci/backtest.py`, `src/gbci/evaluate.py`, `src/gbci/config.py`, `tests/test_backtest.py`, `tests/test_evaluate.py`

**Interfaces:**
- Consumes: `fit_bayes`, `predict_draws` (Task 1); `retro_samples` (Task 3).
- Produces:
  - `config.DEV_ORIGINS = (2004, 2006)`, `config.TEST_ORIGINS = (2008, 2010, 2012)`, `config.TAKEOVER_TOL = 0.05`, `DatasetProfile.takeover: bool = False` (True only for `who`).
  - `backtest.run_backtest_bayes(long_df, groups, origins, horizon, min_train, imputations=None, bayes_kwargs=None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]`: (rows in `FC_COLS` with model `"bayes"`; retro probs `unique_id, origin, model, p` computed from draws of the mean of y at h=8–10 against each sample's target; diagnostics with an `origin` column). It uses `make_folds` exactly as `run_backtest` does: one fit per origin, `missing` = imputed training years.
  - `evaluate.takeover(bt, scales, retro_scores_test: pd.DataFrame, reference: str, proposed="bayes", origins=TEST_ORIGINS, h=10, tol=TAKEOVER_TOL) -> dict` with keys `proposed, reference, origins, n_cells, mase_ref, mase_prop, cov95_ref, cov95_prop, brier_ref, brier_prop, pass_mase, pass_cov, pass_brier, takeover`. MASE and coverage use `score` restricted to `origins` and to the cells both models share.
  - `evaluate.write_selection(..., takeover: dict | None = None)` adds keys `proposed` and `takeover` (the dict), and `main_model` (= proposed if takeover else best). `evaluate.read_main_model(path) -> str` returns `main_model` if present, else `best`.

- [ ] **Step 1: Write the failing tests:**
  - `test_run_backtest_bayes_matches_folds`: on synthetic_long with origins (2008, 2010), the (unique_id, origin) pairs equal those of `run_backtest` with `naive`.
  - `test_takeover_all_three_pass` / `test_takeover_one_fails`: build a tiny bt where the proposed model has MASE 1.04× the reference with better coverage and Brier → takeover True. Make the MASE 1.06× → False with `pass_mase` False.
  - `test_takeover_uses_only_test_origins`: a huge proposed error at a dev origin does not change the result.
  - `test_read_main_model`: no `main_model` key → `best`; with key → that model.
- [ ] **Step 2:** Run; expected FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `make test`; expected all PASS.
- [ ] **Step 5:** Commit `feat: Bayesian backtest runner and the takeover rule`.

### Task 5: Required annual decline from the latest year

**Files:**
- Create: `src/gbci/decline.py`, `tests/test_decline.py`
- Modify: `src/gbci/report.py` (add `plot_required_vs_recent`)

**Interfaces:**
- Produces:
  - `required_decline(long_df, imputations, assessment_main: pd.DataFrame, checkpoints=(2030, 2040), recent_years=10) -> pd.DataFrame` with columns `unique_id, last_year, current_rate, req_2030_pct, req_2040_pct, below_2030, below_2040, recent_pct, recent_lo, recent_hi, gap_2040_pct`. Current = exp(mean of observed log rates over last_year−2..last_year), using whichever are observed. `req_Y_pct = 100*((target_Y/current)^(1/(Y−last_year)) − 1)`, where target_Y is `target_rate` from `assessment_main` at year Y. `recent_pct` = 100*(exp(OLS slope of observed log rates over the last 10 observed years) − 1), with a 95% CI from the slope SE. `gap_2040_pct = req_2040_pct − recent_pct`.
  - `report.plot_required_vs_recent(table, groups, path)`.

- [ ] **Step 1: Write the failing tests:**
  - `test_required_decline_math`: current 20, target_2040 10, last_year 2020 → `req_2040_pct == pytest.approx(100*(0.5**(1/20)−1))`.
  - `test_required_decline_below_target`: current below target → `below_2040` True and `req_2040_pct > 0`.
  - `test_recent_pct_exact_trend`: a series with exact slope log(0.98) gives `recent_pct == pytest.approx(-2.0)`, and the CI collapses (width < 1e-6).
  - `test_required_decline_skips_imputed`: an imputed last year is excluded from current and from the slope.
- [ ] **Step 2:** Run; expected FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `make test`; expected all PASS.
- [ ] **Step 5:** Commit `feat: required annual decline from the latest observed year`.

### Task 6: Pipeline integration

**Files:**
- Modify: `src/gbci/pipeline.py`, `src/gbci/crossval.py`, `src/gbci/report.py`, `Makefile`, `tests/test_pipeline.py`, `tests/test_crossval.py`

**Interfaces:**
- Consumes: all of Tasks 1–5.
- Produces (per dataset, under `outputs/<ds>/`):
  - `ALL_MODELS` gains `"bayes"`, so it runs on all three datasets (Eurostat's exclusions stay `hybrid`, `mlp`). The retrospective check (`retro_probs.csv`, T9, T9b, F9) runs only when `profile.horizon >= 10`, i.e. not for Eurostat (spec §5.5).
  - backtest: `bayes` rows appended to `backtest_h{H}.csv`; `retro_probs.csv` (all models: Gaussian ones from `retro_probs_gaussian`, plus bayes); `bayes_diagnostics.csv`. `bayes` is not in the h15 backtest.
  - evaluate: unchanged `T1_scores.csv`, `T2_dm.csv` and `selection.json` `best`/`second` (computed on CANDIDATES exactly as before). New: `tables/T1b_scores_with_bayes.csv`, `T2` rows for `bayes`, `tables/T9_retro_scores.csv`, `tables/T9b_retro_calibration.csv`, and, for `who` only, the `takeover` block in `selection.json`.
  - project: if `main_model` ≠ `best`, run assessments with `main_model` (Task 2). Always write `tables/T3_assessment_bayes.csv` when `bayes` is not the main model. Write `tables/T8_required_decline.csv`.
  - report: `figures/F8_required_vs_recent.png`, `figures/F9_retro_calibration.png`.
  - crossdataset: T7b `models` = dedupe([who main_model, gbd main_model, "bayes"]); `same_model_comparison` gains `groups_by_ds: dict[str, pd.Series] | None` and passes groups to `assess_model`.
  - `--bayes-origins dev|all` CLI flag, default `all`. With `dev` the backtest stage runs `bayes` only on `DEV_ORIGINS` into `bayes_dev/` and skips everything else (used in Task 7).
  - A guard: running `bayes` with `--bayes-origins all` raises `PipelineError` unless `git tag --points-at HEAD` or an ancestor tag `bayes-frozen` exists (`git merge-base --is-ancestor bayes-frozen HEAD`). Tests bypass it with the env var `GBCI_ALLOW_UNFROZEN=1`.
  - `scripts/check_reproduction.py OLD_DIR NEW_DIR`: compares non-bayes rows of every `backtest_h*.csv` (tolerance 1e-9; 1e-6 for `hybrid`, `mlp`), plus `T1_scores.csv`, `T2_dm.csv` (non-bayes rows) and `selection.json` `best`/`second`. It prints the differences and exits non-zero if there are any.

- [ ] **Step 1: Write the failing tests:**
  - `test_pipeline_smoke_with_bayes` (synthetic_long, `--models naive,drift,bayes`, fast BAYES via env `GBCI_BAYES_FAST=1`): every new file listed above exists.
  - `test_t1_unchanged_when_bayes_present`: T1 from a run with `naive,drift` equals T1 from `naive,drift,bayes`.
  - `test_unfrozen_guard`: without the env var and without the tag, `--bayes-origins all` exits non-zero with "bayes-frozen".
  - `test_check_reproduction_detects_change`: two tiny output dirs differing in one `y_hat` → exit code 1.
- [ ] **Step 2:** Run; expected FAIL.
- [ ] **Step 3:** Implement. `GBCI_BAYES_FAST=1` sets warmup=samples=100, chains=1 (tests and CI only).
- [ ] **Step 4:** `make test`; expected all PASS. CI time < 10 min.
- [ ] **Step 5:** Commit `feat: wire the Bayesian model, retrospective check and required decline into the pipeline`.

### Task 7: Development on dev origins, then freeze (no test data)

**Files:**
- Create: `docs/bayes-dev-log.md`
- Modify: `src/gbci/config.py` (`BAYES` final values)

- [ ] **Step 1:** For W in (20, 30, None), run `GBCI_ALLOW_UNFROZEN=1 .venv/bin/python -m gbci.pipeline backtest --dataset who --bayes-origins dev --out outputs_dev/W{W}` with `config.BAYES["window"] = W`. Score h=10 MASE and cov95 on dev cells together with the ensemble (from the `pre-bayes` backtest, restricted to dev origins).
- [ ] **Step 2:** Choose W by the selection rule: lowest dev MASE at h=10; among values within 5%, the one with cov95 closest to 0.95. Any R-hat > 1.01 or divergences: switch parametrisation or raise warmup (allowed tuning), and rerun. Record every run, its numbers and the reason for each change in `docs/bayes-dev-log.md`.
- [ ] **Step 3:** Set the final `config.BAYES`. Run `make test`; expected all PASS.
- [ ] **Step 4:** Commit `chore: freeze Bayesian model settings from dev origins`, then `git tag bayes-frozen` and `git push origin bayes-frozen`. From here on, no change to `models/bayes.py`, `config.BAYES`, `takeover`, or `retro.py` until Task 8 is complete.

### Task 8: Full run, reproduction check, takeover result

- [ ] **Step 1:** On the frozen commit: `make all-datasets` (WHO, Eurostat, GBD, crossdataset). Record wall-clock time per dataset.
- [ ] **Step 2:** `.venv/bin/python scripts/check_reproduction.py outputs_pre_bayes outputs`. Expected: exit 0. If not, stop and report the differences to the author; do not continue.
- [ ] **Step 3:** Read `outputs/who/selection.json` → `takeover`. Write the three criteria values and the decision into the commit message. Check `bayes_diagnostics.csv` for every dataset and report any R-hat > 1.01 or divergences.
- [ ] **Step 4:** Commit nothing in `src/`. Commit `docs: record Bayesian test results` with the README results section updated (T1b, T9, takeover decision, T8 summary, the `bayes` vs `bayes` WHO–GBD row).

### Task 9: Paper update

**Files:**
- Modify: `paper/manuscript.md`, `paper/references.bib`, `README.md`

- [ ] **Step 1:** Methods: add "Proposed model" (structure, priors, inference, window, dev/test split, freeze tag, takeover rule) and "Retrospective GBCI check" (definition per Global Constraints, Brier as primary metric, bootstrap) and "Required decline" subsections. Add citations to `references.bib` and verify every new DOI against Crossref (as on 2026-11-29). Expected candidates: NumPyro (Phan et al. 2019, arXiv), Brier 1950 (Monthly Weather Review), a damped-trend reference (Gardner & McKenzie 1985, Management Science).
- [ ] **Step 2:** Results: a T1b-based paragraph; the T9 table (confusion matrix, sensitivity, specificity, Brier with CI) and the F9 calibration figure; the takeover decision with the three numbers; the main projection under the decided main model; the T8 paragraph and F8 figure; the GBD `bayes` results.
- [ ] **Step 3:** Discussion, Limitations and Abstract are rewritten per the decision. If takeover: the Gaussian-approximation and fixed-baseline limitations now apply only to the other models. Either way, state that the model was proposed after the main analysis and tuned only on 2004 and 2006 origins.
- [ ] **Step 4:** `pandoc paper/manuscript.md --citeproc -o /tmp/check.html` gives no missing citations. Every number in the new text appears in an `outputs/` table.
- [ ] **Step 5:** Commit `docs: manuscript with the proposed Bayesian model`, merge `feat/bayes` into `main` with `--no-ff`, push.
