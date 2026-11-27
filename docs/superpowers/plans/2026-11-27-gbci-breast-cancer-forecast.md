# GBCI Breast Cancer Mortality Forecast Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A reproducible Python repo that backtests classical, global-LightGBM, hybrid and ensemble forecasters on national female breast-cancer mortality (OWID/WHO), selects one model by a pre-registered rule, projects every country to 2030/2040, and reports each country's probability of meeting the WHO GBCI target, plus the paper built on those outputs.

**Architecture:** One package `gbci` with focused modules: data cleaning → calendar-aligned rolling-origin folds → model functions sharing one forecaster signature → tidy forecast table → scoring/selection → projection/target assessment → tables and figures. A CLI `python -m gbci.pipeline <stage>` and a `Makefile` chain the stages through files in `outputs/`. The selection result is written to `outputs/selection.json` before the projection stage runs, and the projection stage only reads it.

**Tech Stack:** Python 3.11, pandas, numpy, scipy, statsforecast, mlforecast, lightgbm, torch (CPU), matplotlib, pytest, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-11-27-gbci-breast-cancer-forecast-design.md` (Chinese). Read it before starting any task.

## Global Constraints

- Repo root: the repository root (`gbci-forecast/`) (new git repo). Paths below are relative to it.
- Data source: OWID `https://ourworldindata.org/grapher/breast-cancer-death-rate-in-women.csv?v=1&csvType=full&useColumnShortNames=false`, sent with header `User-Agent: Research data fetch/1.0`. The dated snapshot is committed, and the pipeline reads the snapshot (network only with `--refresh`).
- Inclusion: ≥30 years of data **in the longest contiguous run ending at the country's last year**, last year ≥2018, code matches `^[A-Z]{3}$`.
- Modelling scale: `y = log(rate)`. Metrics are reported on the rate scale. Interval levels are 80 and 95.
- Backtest: horizon 10. Calendar-aligned origins `(2004, 2006, 2008, 2010, 2012)`. A country is in a fold only if it has ≥20 training years ending at the origin **and** observed data through origin+10.
- Long-horizon supplement: horizon 15, origins `(1998, 2001, 2004)`, countries with ≥50 years only.
- GBCI: baseline year 2020, annual reduction 0.025, checkpoints 2030 (ratio 0.975¹⁰) and 2040 (ratio 0.975²⁰).
- Selection rule (fixed before any projection is run): among `CANDIDATES`, pick the lowest mean MASE at h=10. Among models within 5% of that MASE, pick the one with the smallest |cov95 − 0.95|. The second-best model comes from the same rule after removing the best. `hybrid` is never a candidate.
- Three datasets (author request 2026-11-27, spec §5.4b): `who` (main), `gbd`, `eurostat`. Each has a `DatasetProfile` in config (Task 2b). Every stage takes `--dataset` and writes to `outputs/<dataset>/`. The raw GBD file is never committed.
- Seed 42 everywhere. Torch runs on CPU only (MPS is non-deterministic). Dependencies are locked in `requirements.lock`.
- Paper and README are in English. No result may be dropped or hidden because it is unfavourable (spec anti-goal).

## Review Focus

1. OWID aggregate rows carry codes like `OWID_WRL` (not null), so a null-code filter lets them through. Expected: only 3-letter ISO codes survive. Test: Task 2 `test_drops_owid_aggregates`.
2. Series with internal gaps or a rate of 0 (small countries) would break `log` and Nixtla's regular-frequency assumption. Expected: keep only the longest contiguous run, and exclude countries with any non-positive rate, recording the reason. Tests: Task 2 `test_longest_contiguous_run`, `test_nonpositive_rate_excluded`.
3. Calendar-time leakage in the global model: if countries' training sets ended in different years, the model would learn 2011–2013 dynamics from one country while forecasting 2011 for another. Expected: every training series in a fold ends exactly at the origin year. Test: Task 4 `test_all_train_series_end_at_origin`.
4. Countries whose data end in 2018 or 2019 have no observed 2020 value and need a longer projection horizon. Expected: the baseline is the model's 2020 prediction from data ≤ last year, and the 2030/2040 rows still exist. Test: Task 10 `test_baseline_for_country_ending_2018`.
5. Degenerate numerics: a constant training series (MASE scale 0) or a zero-width interval (σ=0). Expected: MASE is NaN and excluded from the mean, and probability is 1.0 or 0.0 by the sign. Tests: Task 3 `test_mase_constant_train_is_nan`, Task 10 `test_prob_below_zero_sigma`.

## Schedule and Cut Gates

| Week (from 2026-11-30) | Tasks |
|---|---|
| 1 | 0, 1, 2, 3 |
| 2 | 4, 5 |
| 3 | 6, 7 (**gate:** if Task 6 isn't merged by end of week 3, skip Task 7 and drop `hybrid` everywhere) |
| 4 | 8, 9 |
| 5 | 10, 11 (**gate:** if Task 10 hasn't started by the first day of week 5, skip Task 11) |
| 6 | 12, start 13 |
| 7–8 | 13 |

## Shared Data Contracts

All tasks use these; they are defined in Task 1's `src/gbci/config.py` and Task 4's `src/gbci/backtest.py`.

- **Long series frame:** columns `unique_id: str` (ISO3), `ds: int` (year), `y: float` (log rate), sorted by `unique_id, ds`.
- **Forecaster:** `Callable[[pd.DataFrame, int], pd.DataFrame]`: takes a long series frame and horizon `h`, and returns a **forecast frame** with columns `unique_id, ds, model, y_hat, lo80, hi80, lo95, hi95` (log scale; NaN bounds when a model has no intervals). Each series is forecast from its own last `ds`.
- **Backtest frame:** forecast frame plus `origin: int`, `h: int` (= ds − origin), `y: float` (actual log rate). The constant `FC_COLS` lists its columns in order: `unique_id, origin, ds, h, model, y_hat, lo80, hi80, lo95, hi95, y`.

---

### Task 0: Novelty literature check (non-code, week 1)

**Files:**
- Create: `docs/lit-check.md`

- [ ] **Step 1:** Search PubMed and Google Scholar for: `"Global Breast Cancer Initiative" projection`, `breast cancer mortality forecast 2040 countries`, `breast cancer mortality projections WHO mortality database`, `GBCI target 2.5% mortality on track`. Also read the 2025 Nature Medicine GBCI-progress paper and the Torres-Roman 2023 Latin America paper.
- [ ] **Step 2:** In `docs/lit-check.md`, list every paper that projects country-level breast cancer mortality forward. For each, record: countries covered, method, horizon, whether the forecasts were backtested, and whether they compare against the 2.5%/yr target.
- [ ] **Step 3:** End the file with one line, `VERDICT: novel` or `VERDICT: reframe`. Use `reframe` only if some paper already does backtested per-country projections against the GBCI target. With `reframe`, the paper becomes a methods comparison and validation study (spec §7). Tell the author before Task 13.

### Task 1: Repo scaffold, config, CI

**Files:**
- Create: `pyproject.toml`, `requirements.txt`, `requirements.lock`, `src/gbci/__init__.py`, `src/gbci/config.py`, `tests/test_config.py`, `.github/workflows/tests.yml`, `.gitignore`, `Makefile` (stub targets), `README.md` (stub)
- Copy into repo: the spec to `docs/superpowers/specs/` and this plan to `docs/superpowers/plans/`

**Interfaces:**
- Produces: `gbci.config` constants: `OWID_URL, USER_AGENT, MIN_YEARS=30, MIN_LAST_YEAR=2018, MIN_TRAIN=20, HORIZON=10, ORIGINS=(2004,2006,2008,2010,2012), LONG_HORIZON=15, LONG_ORIGINS=(1998,2001,2004), LONG_MIN_YEARS=50, LEVELS=(80,95), BASELINE_YEAR=2020, CHECKPOINTS=(2030,2040), ANNUAL_REDUCTION=0.025, SELECTION_H=10, SELECTION_TOL=0.05, ENSEMBLE_MEMBERS=("drift","ets","arima","lgbm_id"), CANDIDATES=("linear","naive","drift","ets","arima","lgbm_id","lgbm_noid","ensemble"), SEED=42, DATA_RAW=Path("data/raw"), OUTPUTS=Path("outputs")`.

- [ ] **Step 1:** `git init gbci-forecast`. Create a Python 3.11 venv. Put the unpinned deps in `requirements.txt`: pandas, numpy, scipy, statsforecast, mlforecast, lightgbm, torch, matplotlib, pytest. Install them, then run `pip freeze > requirements.lock`.
- [ ] **Step 2:** Write `tests/test_config.py::test_constants`, asserting `ORIGINS[-1] + HORIZON <= 2023`, `LONG_ORIGINS[-1] + LONG_HORIZON <= 2019`, `set(ENSEMBLE_MEMBERS) <= set(CANDIDATES)`, and `"hybrid" not in CANDIDATES`.
- [ ] **Step 3:** Run `pytest tests/test_config.py -v`. Expected: FAIL (module missing).
- [ ] **Step 4:** Write `src/gbci/config.py` with the constants above. Configure `pyproject.toml` so `pip install -e .` exposes `gbci` from `src/`.
- [ ] **Step 5:** Run `pytest -v`. Expected: PASS.
- [ ] **Step 6:** Add a CI workflow: on push, ubuntu, Python 3.11, `pip install -r requirements.lock && pip install -e . && pytest -q`. Ignore `.venv/` and `outputs/` in `.gitignore`.
- [ ] **Step 7:** Commit `chore: scaffold gbci-forecast repo`.

### Task 2: Data loading, cleaning, country groups

**Files:**
- Create: `src/gbci/data.py`, `tests/test_data.py`, `data/raw/owid_breast_<YYYY-MM-DD>.csv` (snapshot), `data/raw/wb_countries_<YYYY-MM-DD>.json`

**Interfaces:**
- Consumes: Task 1 config.
- Produces:
  - `fetch_owid_snapshot(out_dir: Path, today: str) -> Path`
  - `read_owid(path: Path) -> pd.DataFrame`, columns `entity, code, year, rate`; renames the one column whose name contains "breast" to `rate`.
  - `clean(df, min_years=MIN_YEARS, min_last_year=MIN_LAST_YEAR) -> tuple[pd.DataFrame, pd.DataFrame]`: returns (kept rows `entity, code, year, rate`, exclusions `code, entity, reason`), where reason ∈ {`too_short`, `stale`, `nonpositive_rate`}. Aggregates are dropped silently.
  - `to_long(df) -> pd.DataFrame`: the long series frame.
  - `fetch_wb_groups(out_path: Path) -> Path`: World Bank `https://api.worldbank.org/v2/country?format=json&per_page=400`.
  - `read_groups(path: Path) -> pd.DataFrame`, columns `code, region, income`.
  - `attach_groups(df, groups) -> pd.DataFrame`: adds `region, income`; codes without a match get `"Unclassified"`.

- [ ] **Step 1:** Write the failing tests in `tests/test_data.py`, using small in-memory frames:
  - `test_drops_owid_aggregates`: codes `["CAN","OWID_WRL",None]` → only `CAN` remains.
  - `test_longest_contiguous_run`: years 1950–1960 plus 1965–2020 → kept years are exactly 1965–2020.
  - `test_too_short_and_stale`: a 29-year contiguous run → excluded with `too_short`; a 40-year run ending 2017 → excluded with `stale`.
  - `test_nonpositive_rate_excluded`: a country with one `rate == 0` → excluded with `nonpositive_rate`.
  - `test_to_long_log`: columns exactly `["unique_id","ds","y"]`, `ds` dtype int, `y == np.log(rate)`.
  - `test_attach_groups_unclassified`: a code missing from groups → `region == income == "Unclassified"`.
- [ ] **Step 2:** Run `pytest tests/test_data.py -v`. Expected: 6 FAIL.
- [ ] **Step 3:** Implement the functions above in `src/gbci/data.py`. Apply the contiguous-run trim before the length/last-year rules, and the non-positive check on the trimmed run.
- [ ] **Step 4:** Run `pytest tests/test_data.py -v`. Expected: 6 PASS.
- [ ] **Step 5:** Fetch the real snapshot and WB groups once. Run `clean`, and print the number of kept countries and the exclusion counts by reason. Record those numbers in the commit message. Sanity check: `CAN` and `USA` are kept.
- [ ] **Step 6:** Commit `feat: OWID loading, cleaning and country groups` (including both snapshots).

### Task 2b: Dataset profiles and the GBD and Eurostat loaders

**Files:**
- Modify: `src/gbci/config.py`, `src/gbci/data.py`, `.gitignore` (add `data/raw/gbd2023_*`)
- Create: `src/gbci/sources.py`, `tests/test_sources.py`, `data/raw/eurostat_breast_<YYYY-MM-DD>.json` (snapshot)

**Interfaces:**
- Consumes: `clean`, `to_long` from Task 2.
- Produces:
  - In config: `@dataclass(frozen=True) class DatasetProfile` with fields `name: str, min_years: int, min_last_year: int, origins: tuple[int,...], horizon: int, min_train: int, long_horizon: int | None, long_origins: tuple[int,...] | None, long_min_years: int | None, conformal_h_cal: int, conformal_min_fit: int, project: bool, exclude_models: tuple[str,...]`, and `PROFILES: dict[str, DatasetProfile]` with exactly these values:
    - `who`: 30, 2018, ORIGINS, 10, 20, 15, LONG_ORIGINS, 50, 10, 15, True, ()
    - `gbd`: 30, 2018, (2009,2010,2011,2012,2013), 10, 20, None, None, None, 10, 10, True, ()
    - `eurostat`: 12, 2020, (2018,2019,2020), 3, 8, None, None, None, 3, 5, False, ("hybrid","mlp")
    The existing module-level constants stay, and `PROFILES["who"]` is built from them.
  - `read_gbd(path: Path, iso_map: dict[str,str]) -> pd.DataFrame` with columns `entity, code, year, rate`. It reads the GBD Results CSV export (columns include `measure_name, location_name, sex_name, age_name, cause_name, metric_name, year, val`) and keeps only `measure_name == "Deaths"`, `sex_name == "Female"`, `age_name == "Age-standardized"`, `cause_name == "Breast cancer"`, `metric_name == "Rate"`. It raises `ValueError` if any of those filters leaves 0 rows. Locations not in `iso_map` are dropped and logged; subnational GBD locations are simply absent from the map.
  - `gbd_iso_map(wb_groups_json: Path) -> dict[str,str]`: maps country names to ISO3 using the WB names plus a small explicit override dict for GBD spellings (for example "United States of America"→USA, "Russian Federation"→RUS, "Iran (Islamic Republic of)"→IRN, "Republic of Korea"→KOR, "Türkiye"→TUR, "Viet Nam"→VNM). The implementer extends the overrides until every GBD national location in the real file maps.
  - `fetch_eurostat(out_path: Path) -> Path`: `https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/hlth_cd_asdr2?format=JSON&icd10=C50&sex=F&unit=RT&age=TOTAL&lang=en`.
  - `read_eurostat(path: Path) -> pd.DataFrame` with columns `entity, code, year, rate`. It decodes the JSON-stat payload, keeps only the 2-letter country geos (it drops NUTS-1/2 codes and the EU aggregates `EU27_2020` and `EU28`), and maps 2-letter codes to ISO3 (EL→GRC, UK→GBR, others via WB `iso2Code`).
  - `load_long(dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]` returns (long frame, exclusions) for `who|gbd|eurostat`. It applies `clean` with that profile's `min_years` and `min_last_year` (add those two parameters to `clean` if it doesn't take them) and then `to_long`. For `gbd`, a missing raw file raises `FileNotFoundError` naming the expected path and the download steps in README.

- [ ] **Step 1:** Write the failing tests in `tests/test_sources.py`, using tiny fixture files written in `tmp_path`:
  - `test_profiles_values`: `PROFILES["eurostat"].horizon == 3`, `PROFILES["gbd"].origins == (2009,2010,2011,2012,2013)`, and for every profile `max(origins) + horizon` ≤ 2023 (eurostat) / 2023 (gbd) / 2024 (who).
  - `test_read_gbd_filters`: a fixture with Female and Male rows, and Age-standardized and All ages rows → only Female age-standardized rates survive, mapped to ISO3.
  - `test_read_gbd_unmapped_dropped`: a location missing from `iso_map` is not in the output.
  - `test_read_eurostat_country_only`: a minimal JSON-stat fixture with geos `DE`, `DE1`, `EL`, `EU27_2020` → codes exactly `{"DEU","GRC"}`.
  - `test_load_long_gbd_missing_file`: raises `FileNotFoundError` mentioning `gbd2023_breast_female_asr.csv`.
- [ ] **Step 2:** Run `pytest tests/test_sources.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement the config additions, `sources.py`, and the `clean` parameters.
- [ ] **Step 4:** Run `pytest -q`. Expected: all PASS.
- [ ] **Step 5:** Fetch the real Eurostat snapshot, run `load_long("eurostat")`, and report the kept-country count. Skip GBD if the raw file is absent and say so in the report.
- [ ] **Step 6:** Commit `feat: dataset profiles, GBD and Eurostat loaders`.

### Task 3: Metrics

**Files:**
- Create: `src/gbci/metrics.py` (port `mae`, `rmse`, `smape` from `../jbi-cancer-forecast/src/metrics.py`; do not port `dm_test`), `tests/test_metrics.py`

**Interfaces:**
- Produces: `mae(y, yhat) -> float`, `rmse(y, yhat) -> float`, `smape(y, yhat) -> float` (percent), `mase_scale(y_train_rate: np.ndarray) -> float` (mean absolute first difference; NaN if 0 or fewer than 2 points), `coverage(y, lo, hi) -> float`.

- [ ] **Step 1:** Write the failing tests:
  - `test_mase_scale`: `mase_scale(np.array([10,12,11,13])) == pytest.approx(5/3)`
  - `test_mase_constant_train_is_nan`: `np.isnan(mase_scale(np.array([5,5,5])))`
  - `test_coverage`: `coverage([1,2,3],[0,1,2],[0,3,4]) == pytest.approx(2/3)`
  - `test_smape_known`: `smape([100],[110]) == pytest.approx(200*10/210)`
- [ ] **Step 2:** Run `pytest tests/test_metrics.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement the functions in `src/gbci/metrics.py`.
- [ ] **Step 4:** Run `pytest tests/test_metrics.py -v`. Expected: PASS.
- [ ] **Step 5:** Commit `feat: forecast metrics`.

### Task 4: Calendar-aligned folds and backtest runner

**Files:**
- Create: `src/gbci/backtest.py`, `tests/test_backtest.py`, `tests/conftest.py` (synthetic fixture)

**Interfaces:**
- Consumes: the long series frame; config.
- Produces:
  - `Fold = NamedTuple("Fold", [("origin", int), ("train", pd.DataFrame), ("test", pd.DataFrame)])`
  - `make_folds(long_df, origins=ORIGINS, horizon=HORIZON, min_train=MIN_TRAIN) -> list[Fold]`
  - `run_backtest(long_df, forecasters: dict[str, Forecaster], origins, horizon, min_train) -> pd.DataFrame` (the backtest frame, columns `FC_COLS`)
  - `FC_COLS`, the `Forecaster` type alias, and `FORECAST_COLS = ["unique_id","ds","model","y_hat","lo80","hi80","lo95","hi95"]`
  - conftest fixture `synthetic_long`: 4 countries (`AAA` 1960–2023, `BBB` 1960–2018, `CCC` 1990–2023, `DDD` 1985–2022), `y = 5 − 0.015·(ds−1960) + N(0, 0.02)`, seed 42.

- [ ] **Step 1:** Write the failing tests:
  - `test_all_train_series_end_at_origin`: for every fold, `train.groupby("unique_id").ds.max()` equals `fold.origin` for every country.
  - `test_test_window`: for every fold, test `ds` ∈ (origin, origin+10], and each test country has exactly 10 rows.
  - `test_participation`: `BBB` (ends 2018) is in folds 2004, 2006 and 2008 only. `CCC` (starts 1990) is absent from 2004, 2006 and 2008 (fewer than 20 training years), and present in 2010 and 2012.
  - `test_run_backtest_shape`: with one dummy forecaster `last_value` (repeats the last y, NaN bounds), the output columns equal `FC_COLS`, `h` ∈ 1..10, `y` has no NaN, and the row count is the sum over folds of n_countries×10.
- [ ] **Step 2:** Run `pytest tests/test_backtest.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `make_folds` (train = rows with `ds <= origin`, test = rows in `(origin, origin+horizon]`, filtered to participants on both sides) and `run_backtest`. `run_backtest` calls each forecaster on `fold.train` with `horizon`, tags `origin`, computes `h`, and merges actual `y` from `fold.test`.
- [ ] **Step 4:** Run `pytest tests/test_backtest.py -v`. Expected: PASS.
- [ ] **Step 5:** Commit `feat: calendar-aligned rolling-origin backtest`.

### Task 5: Statistical models

**Files:**
- Create: `src/gbci/models/__init__.py`, `src/gbci/models/stats.py`, `tests/test_models_stats.py`

**Interfaces:**
- Consumes: Forecaster contract, `FORECAST_COLS`.
- Produces: `forecast_stats(train, h, levels=LEVELS) -> pd.DataFrame` (forecast frame with models `naive`, `drift`, `ets`, `arima`). Use `StatsForecast(models=[Naive(), RandomWalkWithDrift(), AutoETS(), AutoARIMA()], freq=1, n_jobs=1)` and rename Nixtla's `Model-lo-95` style columns to the contract. Also four single-model wrappers `forecast_naive`, `forecast_drift`, `forecast_ets`, `forecast_arima` (same signature, one model each) for the registry.
  - `forecast_linear(train, h, levels=LEVELS) -> pd.DataFrame` (model `linear`): per-country OLS of `y` on `ds` over the whole training window, with OLS prediction intervals (Student-t, n−2 df). This represents the author's 2024 linear-regression paper.

- [ ] **Step 1:** Write the failing tests, using `synthetic_long` truncated to `ds <= 2012`:
  - `test_stats_shape`: 4 models × 4 countries × h=10 rows; columns equal `FORECAST_COLS`.
  - `test_intervals_ordered`: `lo95 <= lo80 <= y_hat <= hi80 <= hi95` on every row.
  - `test_linear_exact_on_line`: on a noiseless series `y = 5 − 0.015·(ds−1960)`, the `linear` y_hat equals the line to 1e-9, and its intervals are ordered.
  - `test_drift_tracks_trend`: for `AAA`, the h=1 `drift` y_hat is within 0.05 of `5 − 0.015·(2013−1960)`.
- [ ] **Step 2:** Run `pytest tests/test_models_stats.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `src/gbci/models/stats.py` as specified in Interfaces.
- [ ] **Step 4:** Run `pytest tests/test_models_stats.py -v`. Expected: PASS.
- [ ] **Step 5:** Commit `feat: statistical baselines via statsforecast`.

### Task 6: Global LightGBM with global conformal intervals

**Files:**
- Create: `src/gbci/models/conformal.py`, `src/gbci/models/global_lgbm.py`, `tests/test_models_lgbm.py`

**Interfaces:**
- Consumes: Forecaster contract.
- Produces:
  - `extend_quantiles(q_cal: np.ndarray, h: int) -> np.ndarray`: length `h`. For step `k` ≤ len(q_cal) the value is `q_cal[k−1]`; beyond that, `q_cal[-1]·sqrt(k/len(q_cal))`.
  - `global_conformal(train, h, point_fn: Callable[[pd.DataFrame,int], pd.DataFrame], levels=LEVELS, h_cal=10, min_fit=15) -> dict[int, np.ndarray]`: holds out the last `min(h,h_cal)` years of each series with length ≥ `min_fit + h_cal`, fits `point_fn` on the rest, and pools |log error| across countries per step. Returns the level→quantile array, extended to `h`. Raises `ValueError` if fewer than 5 series qualify.
  - `forecast_lgbm(train, h, use_id: bool, levels=LEVELS, h_cal=10, min_fit=15) -> pd.DataFrame` (`h_cal` and `min_fit` are passed through to `global_conformal`): model `lgbm_id` or `lgbm_noid`. Uses `MLForecast(models={"lgbm": LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=10, random_state=42, verbose=-1)}, freq=1, lags=[1,2,3,4,5], target_transforms=[Differences([1])])` with a recursive strategy. When `use_id=True`, adds a categorical static feature `cid = unique_id`. Intervals: `y_hat ± q`.
  - Wrappers `forecast_lgbm_id`, `forecast_lgbm_noid` (Forecaster signature).

- [ ] **Step 1:** Write the failing tests:
  - `test_extend_quantiles`: `extend_quantiles(np.array([1.0,2.0]), 8)` equals `[1, 2, 2·√1.5, 2·√2, 2·√2.5, 2·√3, 2·√3.5, 2·√4]`.
  - `test_lgbm_shape_and_order`: on `synthetic_long` ≤2012, both variants give 4×10 rows with ordered bounds and no NaN.
  - `test_lgbm_deterministic`: two calls return identical frames.
  - `test_conformal_too_few_series`: a frame with 3 series raises `ValueError`.
- [ ] **Step 2:** Run `pytest tests/test_models_lgbm.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `conformal.py`, then `global_lgbm.py`.
- [ ] **Step 4:** Run `pytest tests/test_models_lgbm.py -v`. Expected: PASS.
- [ ] **Step 5:** Commit `feat: global LightGBM with pooled conformal intervals`.

### Task 7: SARIMA+LSTM hybrid adapter (cut if the week-3 gate fails)

**Files:**
- Create: `src/gbci/models/lstm_parts.py` (port `ResidualLSTM`, `train_lstm`, `make_residual_windows` from `../jbi-cancer-forecast/src/`), `src/gbci/models/hybrid.py`, `tests/test_models_hybrid.py`

**Interfaces:**
- Produces: `forecast_hybrid(train, h, lookback=5, hidden=32, epochs=50, patience=8, seed=42) -> pd.DataFrame` (model `hybrid`, NaN bounds). Per country: statsforecast `AutoARIMA` on log y with `fitted=True`, residual = y − fitted, and the ported LSTM trained on residual windows with a **chronological** last-20% validation split (replacing the old `random_split`). The forecast is the ARIMA mean plus the recursive residual forecast. CPU only. Raises `ValueError` if a series has fewer than `lookback + 10` points.

- [ ] **Step 1:** Write the failing tests:
  - `test_hybrid_shape`: 4×10 rows, all bounds NaN.
  - `test_hybrid_deterministic`: two calls are identical.
  - `test_hybrid_close_to_arima_on_clean_trend`: on `synthetic_long` ≤2012 (residuals are near white noise), the mean |hybrid − arima| < 0.05.
  - `test_hybrid_too_short_raises`.
- [ ] **Step 2:** Run `pytest tests/test_models_hybrid.py -v`. Expected: FAIL.
- [ ] **Step 3:** Port the parts and implement `forecast_hybrid` as specified in Interfaces.
- [ ] **Step 4:** Run `pytest tests/test_models_hybrid.py -v`. Expected: PASS.
- [ ] **Step 5:** Commit `feat: SARIMA+LSTM hybrid adapter`.

### Task 8: Ensemble and model registry

**Files:**
- Create: `src/gbci/models/ensemble.py`, `src/gbci/models/registry.py`, `tests/test_ensemble.py`

**Interfaces:**
- Produces:
  - `add_ensemble(fc: pd.DataFrame, members=ENSEMBLE_MEMBERS) -> pd.DataFrame`: appends rows with model `ensemble`, where `y_hat` and each bound are the equal-weight mean across members (log scale). It groups on every column except `model`, `y_hat` and the bounds, so it works on both forecast and backtest frames, and adds rows only for keys where all members are present.
  - `get_forecaster(name: str, profile: DatasetProfile = PROFILES["who"]) -> Forecaster` (the profile's conformal settings are passed to the LightGBM and MLP models) for names `linear, naive, drift, ets, arima, lgbm_id, lgbm_noid, hybrid, ensemble` (plus `mlp` if Task 11 ships). For `ensemble`, it runs the members and then calls `add_ensemble`. Unknown name → `KeyError`.

- [ ] **Step 1:** Write the failing tests:
  - `test_ensemble_mean`: two members with y_hat 1.0 and 3.0 at one key → ensemble y_hat 2.0, and the bounds are averaged too.
  - `test_ensemble_skips_incomplete_keys`: one member missing at key K → no ensemble row at K.
  - `test_registry_unknown`: `get_forecaster("foo")` raises `KeyError`.
- [ ] **Step 2:** Run `pytest tests/test_ensemble.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `ensemble.py` and `registry.py`.
- [ ] **Step 4:** Run `pytest tests/test_ensemble.py -v`. Expected: PASS.
- [ ] **Step 5:** Commit `feat: equal-weight ensemble and forecaster registry`.

### Task 9: Scoring, country-clustered DM test, selection

**Files:**
- Create: `src/gbci/evaluate.py`, `tests/test_evaluate.py`

**Interfaces:**
- Consumes: the backtest frame, `metrics`, the long series frame.
- Produces:
  - `mase_scales(long_df, origins) -> pd.DataFrame` with columns `unique_id, origin, scale`: the `mase_scale` of exp(y) for `ds <= origin`.
  - `score(bt: pd.DataFrame, scales: pd.DataFrame, models: list[str]) -> pd.DataFrame` with columns `model, h, mae, rmse, smape, mase, cov80, cov95, n`. Errors are on the rate scale. Scoring is restricted to the `(unique_id, origin)` keys where every listed model has all h rows. NaN MASE rows are dropped from the mean, and `cov*` is NaN for models without bounds.
  - `country_dm(bt, model_a, model_b, h, loss="squared") -> dict` with keys `mean_d, t, p_t, p_wilcoxon, n_countries`. Compute each country's mean loss differential over its origins (rate scale), then run a one-sample t-test and a Wilcoxon test of those means against 0. If all differentials are 0, return `p_t = p_wilcoxon = 1.0`. This replaces the old pooled `dm_test`; the paper calls it a "Diebold–Mariano-type test aggregated by country".
  - `select_model(scores, candidates=CANDIDATES, h=SELECTION_H, tol=SELECTION_TOL) -> tuple[str, str]`: (best, second) per the Global Constraints rule.
  - `write_selection(path: Path, best: str, second: str, scores_h10: pd.DataFrame) -> None` and `read_selection(path) -> tuple[str, str]` (JSON).

- [ ] **Step 1:** Write the failing tests:
  - `test_select_within_tol_prefers_calibration`: at h=10, A has mase 1.00/cov95 0.80, B 1.04/0.94, C 1.20/0.95 → `("B","A")`.
  - `test_select_outside_tol`: the same, but B has mase 1.06 → best `A`.
  - `test_select_ignores_hybrid`: `hybrid` with mase 0.5 is never returned.
  - `test_score_common_keys`: one model missing one (country, origin) key → that key is excluded for every model, and `n` drops accordingly.
  - `test_country_dm_detects_better`: model a's error is half of b's for every country → `mean_d < 0`, `p_t < 0.05`.
  - `test_country_dm_identical`: identical errors → `p_t == 1.0`.
- [ ] **Step 2:** Run `pytest tests/test_evaluate.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `evaluate.py`.
- [ ] **Step 4:** Run `pytest tests/test_evaluate.py -v`. Expected: PASS.
- [ ] **Step 5:** Commit `feat: scoring, country-level DM test, pre-registered selection`.

### Task 10: Projection and GBCI target assessment

**Files:**
- Create: `src/gbci/target.py`, `src/gbci/project.py`, `tests/test_target.py`, `tests/test_project.py`

**Interfaces:**
- Consumes: `get_forecaster`, `read_selection`, the long series frame.
- Produces:
  - `target_ratio(years: int, annual=ANNUAL_REDUCTION) -> float`
  - `prob_below(mean_log, lo95_log, hi95_log, threshold_log) -> float`: σ = (hi95−lo95)/(2·1.959964), returns Φ((threshold−mean)/σ). When σ = 0 it returns 1.0 if mean < threshold, else 0.0. Treating the forecast as Gaussian on the log scale is an approximation; say so in the paper's limitations.
  - `baseline_2020(long_df, forecaster) -> pd.Series` (index `unique_id`, log scale). For each country it trains on `ds <= min(last_year, 2019)` and takes the forecast at `ds == 2020`. This implements spec §5.4's "smoothed 2020 value" as the model's prediction for 2020 from pre-2020 data, so the main run and the COVID sensitivity share one definition.
  - `project(long_df, forecaster, end_year=2040) -> pd.DataFrame`: a forecast frame covering each country's last year+1 through `end_year` (call with `h = end_year − min(last_year)`, then filter).
  - `assess(long_df, model_name, end_year=2040, checkpoints=CHECKPOINTS) -> pd.DataFrame` with columns `unique_id, model, year, baseline_rate, target_rate, y_hat_rate, lo95_rate, hi95_rate, p_on_track`. The threshold is log(baseline) + (year−2020)·log(1−0.025).
  - `run_assessments(long_df, selection_path) -> dict[str, pd.DataFrame]` with keys `main` (best model), `second_best`, `covid` (best model on `ds <= 2019` data).

- [ ] **Step 1:** Write the failing tests:
  - `test_target_ratio`: `target_ratio(20) == pytest.approx(0.60269, abs=1e-5)`, `target_ratio(10) == pytest.approx(0.77633, abs=1e-5)`.
  - `test_prob_below_half`: mean == threshold → 0.5.
  - `test_prob_below_zero_sigma`: lo95 == hi95 → returns 1.0 or 0.0 by sign.
  - `test_baseline_uses_pre_2020_data`: a spy forecaster records, per call, each country's max train ds and `h`. For a country ending 2023 → max ds 2019, h ≥ 1. For a country ending 2018 → max ds 2018, 2020 is reached at step 2.
  - `test_baseline_for_country_ending_2018`: `assess` returns 2030 and 2040 rows for `BBB` from `synthetic_long`.
  - `test_assess_on_track_extremes`: with a stub forecaster declining 4%/yr in log with ±0.001 bounds → p_on_track > 0.99 at 2040; with a flat stub → p_on_track < 0.01.
- [ ] **Step 2:** Run `pytest tests/test_target.py tests/test_project.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `target.py` and `project.py`.
- [ ] **Step 4:** Run `pytest tests/test_target.py tests/test_project.py -v`. Expected: PASS.
- [ ] **Step 5:** Commit `feat: 2030/2040 projection and GBCI on-track probabilities`.

### Task 11: Global PyTorch MLP (time-boxed, optional; cut if the week-5 gate fails)

**Files:**
- Create: `src/gbci/models/global_mlp.py`, `tests/test_models_mlp.py`
- Modify: `src/gbci/models/registry.py` (add `mlp`), `src/gbci/config.py` (append `"mlp"` to `CANDIDATES` only when this task ships)

**Interfaces:**
- Produces: `forecast_mlp(train, h, window=5, hidden=32, epochs=200, seed=42) -> pd.DataFrame` (model `mlp`). It is a global MLP over all countries. Input: the last `window` first-differences of log y. Output: the next 10 differences (direct strategy); for h > 10, apply it repeatedly in chunks of 10. Intervals come from `global_conformal` (Task 6). CPU only.

- [ ] **Step 1:** Write the failing tests `test_mlp_shape_and_order` (4×10 rows, ordered bounds), `test_mlp_deterministic`, and `test_mlp_h_gt_10` (h=22 → 22 rows per country).
- [ ] **Step 2:** Run `pytest tests/test_models_mlp.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `forecast_mlp` and register it.
- [ ] **Step 4:** Run `pytest -q`. Expected: all PASS.
- [ ] **Step 5:** Commit `feat: global MLP baseline (time-boxed)`.

### Task 12: Pipeline CLI, tables, figures, README

**Files:**
- Create: `src/gbci/pipeline.py`, `src/gbci/report.py`, `tests/test_pipeline.py`
- Modify: `Makefile`, `README.md`

**Interfaces:**
- Consumes: everything above.
- Produces: `python -m gbci.pipeline {data,backtest,evaluate,project,report,all} [--dataset who|gbd|eurostat] [--refresh] [--out DIR] [--models a,b,...]`. Each stage uses `PROFILES[dataset]` for origins, horizon, min_train, the long-horizon settings, conformal settings and `exclude_models`. Selection uses `h = profile.horizon` (so for `who` and `gbd` it is still `SELECTION_H = 10`). `project` is skipped when `profile.project` is False. Outputs go under `OUTPUTS/<dataset>/`:
  - `data`: `clean_long.csv`, `exclusions.csv`, `groups.csv`
  - `backtest`: `backtest_h10.csv` (all models, `ensemble` added via `add_ensemble`), `backtest_h15.csv` (CANDIDATES only, countries ≥50 years, `LONG_ORIGINS`, horizon 15)
  - `evaluate`: `tables/T1_scores.csv` (h=1, 5, 10, CANDIDATES), `tables/T2_dm.csv` (each candidate vs best and vs `drift`, h=1, 5, 10), `tables/T4_hybrid.csv` (hybrid vs CANDIDATES on hybrid's keys, skipped if hybrid is cut), `tables/T5_long_h.csv`, `selection.json`
  - `project`: `tables/T3_assessment_main.csv`, `..._second_best.csv`, `..._covid.csv`. The stage refuses to run if `selection.json` is missing.
  - `report`: `figures/F1_trajectories.png` (sample countries), `F2_mase_by_h.png`, `F3_coverage.png`, `F4_prob_by_group.png` (dot plot of 2040 p_on_track by WHO/WB region, coloured by income), `F5_fan_charts.png` (6 countries, 80/95 bands), `F6_sensitivity.png` (main vs covid and main vs second-best p_on_track scatter). Matplotlib, 300 dpi.
  - Makefile targets `data backtest evaluate project report all test`, each calling the CLI.

- [ ] **Step 1:** Write the failing test `test_pipeline_smoke(tmp_path)`. Write `synthetic_long` (from Task 4's conftest) to a clean_long.csv in `tmp_path`, then run stages `backtest → evaluate → project → report` with `--out tmp_path --models naive,drift`. Assert that every file listed above exists, except T4 and the h15 table (which need hybrid and ≥50-year data).
- [ ] **Step 2:** Run `pytest tests/test_pipeline.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `pipeline.py` and `report.py`.
- [ ] **Step 4:** Run `pytest -q`. Expected: all PASS.
- [ ] **Step 5:** Run `make all` on the real snapshot. Record the wall-clock time and the selected (best, second) models in the commit message. Check by eye that `T1_scores.csv` has every candidate at h=1, 5, 10.
- [ ] **Step 6:** Write the README: research question, a one-paragraph result summary (numbers from T1/T3), `make all` reproduction steps, the repo map, and the data licence (OWID CC BY 4.0, WHO source).
- [ ] **Step 7:** Commit `feat: end-to-end pipeline, tables, figures, README`.

### Task 12b: Cross-dataset validation

**Files:**
- Create: `src/gbci/crossval.py`, `tests/test_crossval.py`
- Modify: `src/gbci/pipeline.py` (add stage `crossdataset`, run after all three datasets, outputs under `OUTPUTS/cross/`), `Makefile` (`all-datasets` target: `who`, `gbd`, `eurostat`, then `crossdataset`; if the GBD raw file is absent, print a warning and run who/eurostat only)

**Interfaces:**
- Consumes: each dataset's `tables/T1_scores.csv`, `selection.json` and `tables/T3_assessment_main.csv`.
- Produces:
  - `rank_table(scores_by_ds: dict[str, pd.DataFrame], candidates) -> pd.DataFrame` with columns `dataset, model, h, mase, rank`. Each dataset uses h = its profile horizon. Rank 1 is best, ties are averaged.
  - `rank_agreement(ranks: pd.DataFrame) -> pd.DataFrame` with columns `ds_a, ds_b, spearman_rho, n_models`, over models present in both.
  - `assessment_agreement(a: pd.DataFrame, b: pd.DataFrame, year=2040) -> dict` with keys `n_countries, pearson_r, kappa, frac_same_class`. The class is p_on_track ≥ 0.5, computed on shared `unique_id`.
  - Outputs: `cross/T6_ranks.csv`, `cross/T6b_rank_agreement.csv`, `cross/T7_who_vs_gbd.json`, `cross/F7_who_vs_gbd_p.png`.

- [ ] **Step 1:** Write the failing tests:
  - `test_rank_table_ties`: MASE values `[1.0, 1.0, 2.0]` → ranks `[1.5, 1.5, 3]`.
  - `test_rank_agreement_identical`: identical rankings → rho 1.0.
  - `test_assessment_agreement_perfect`: identical p columns → kappa 1.0, frac_same_class 1.0.
  - `test_assessment_agreement_disjoint`: no shared countries → `n_countries == 0`, other values NaN, no exception.
- [ ] **Step 2:** Run `pytest tests/test_crossval.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `crossval.py` and the stage.
- [ ] **Step 4:** Run `pytest -q`. Expected: all PASS.
- [ ] **Step 5:** Run `make all-datasets` and report T6b and T7 in the commit message.
- [ ] **Step 6:** Commit `feat: cross-dataset validation`.

### Task 13: Paper draft and submission (non-code, weeks 6–8)

**Files:**
- Create: `paper/manuscript.md` (or LaTeX, the author's choice), `paper/references.bib`, `paper/supplement.md`

- [ ] **Step 1 (week 6):** Write Methods (data, inclusion, models, backtest design, selection rule, GBCI assessment, sensitivity analyses) and Results (T1–T5, F1–F6), using only numbers from `outputs/`.
- [ ] **Step 2 (week 7):** Write Introduction (GBCI, gap per `docs/lit-check.md`, and one citation of the author's 2024 paper as the unvalidated linear-trend approach this study extends; reuse none of its text or figures), Discussion, and Limitations. Limitations must cover: no age-specific data; the Gaussian approximation for p_on_track; the fixed baseline without uncertainty; the √h interval extension beyond 10 years; and the 17–22-year extrapolation.
- [ ] **Step 3 (week 8):** Revise. The author picks PLOS ONE or BMC Cancer and formats for it. Post to medRxiv with the GitHub link, then submit to the journal.
- [ ] **Step 4:** Tag the repo `v1.0-preprint` at the exact commit used for the manuscript.
