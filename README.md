# gbci-forecast

Which countries are on track to meet the WHO Global Breast Cancer Initiative (GBCI)
target? This repository backtests a set of forecasting models on national female
breast-cancer mortality, picks one model with a rule fixed before any projection was
run, and uses it to estimate each country's probability of reaching the target.

## Research question

The GBCI asks countries to reduce age-standardised breast-cancer mortality by 2.5% per
year. Taking 2020 as the baseline, that means a rate at or below 0.975^10 = 77.6% of the
baseline in 2030 and 0.975^20 = 60.3% in 2040. For each country with a long enough
mortality series we ask:

1. Which forecasting method is most accurate for this kind of series, judged by a
   rolling-origin backtest rather than in-sample fit?
2. Using that method, what is the probability that the country's 2030 and 2040 rate
   falls below its GBCI target?

This extends the linear-trend approach of the author's earlier paper (Qiu, *Applied and
Computational Engineering* 47:207–212, 2024,
[doi:10.54254/2755-2721/47/20241357](https://doi.org/10.54254/2755-2721/47/20241357)).
That method is kept as the `linear` model so the backtest measures its error directly.

## Data

| Dataset | Source | Coverage | Use | Licence |
|---|---|---|---|---|
| `who` (main) | WHO Mortality Database 2026, via [Our World in Data](https://ourworldindata.org/grapher/breast-cancer-death-rate-in-women), female, age-standardised | 1950–2024 | backtest, selection, 2030/2040 assessment | CC BY 4.0 (OWID); snapshot in `data/raw/` |
| `gbd` | IHME Global Burden of Disease 2023, female, age-standardised death rate | 1990–2023 | validation, including countries WHO lacks | IHME terms of use; **not redistributed** (manual download below) |
| `eurostat` | Eurostat `hlth_cd_asdr2`, ICD-10 C50, female, standardised to the 2013 European population | 2011–2023 | short-horizon (h = 1–3) validation only | Eurostat reuse policy (free reuse with attribution); snapshot in `data/raw/` |

Country income groups and regions come from a dated World Bank country-list snapshot
(`data/raw/wb_countries_*.json`).

Inclusion (WHO): an ISO3 country code, at least 30 years in the longest contiguous run
ending at the country's last year (internal gaps of up to 2 years are log-linearly
interpolated), and a last year of 2018 or later. 62 countries qualify; the excluded ones
and the reason are listed in `outputs/who/exclusions.csv`.

**GBD manual download.** Go to <https://vizhub.healthdata.org/gbd-results/> (free IHME
login) and select: GBD Estimate = Cause of death or injury; Measure = Deaths;
Metric = Rate; Cause = Breast cancer; Location = All countries and territories;
Age = Age-standardized; Sex = Female; Year = 1990–2023. Download the CSV, rename it to
`gbd2023_breast_female_asr.csv` and place it in `data/raw/`. Without it,
`make data DATASET=gbd` stops with this message.

## Result summary (WHO data)

In the backtest (62 countries, origins 2004–2012, 280 country-origin pairs per model and
horizon), mean MASE at h = 10 years was 2.76 for ETS, 2.82 for the equal-weight ensemble
(drift, ETS, ARIMA, LightGBM with country ID) and 2.90 for ARIMA, against 4.15 for
random walk with drift and 7.98 for the per-country linear trend. Under the
pre-registered rule the ensemble was selected: it is within 5% of ETS's MASE and its 95%
intervals covered 98.2% of outcomes at h = 10, against 81.8% for ETS. ARIMA was second
(84.6% coverage). The linear trend's 95% intervals covered only 35.7% at h = 10. In a
supplementary 15-year backtest on the 37 countries with at least 50 years of data, the
ensemble's 95% coverage at h = 15 was 94.5% (MASE 5.34). Projecting with the ensemble,
5 of 62 countries have an on-track probability of at least 0.5 for 2030 (Armenia,
Switzerland, Georgia, Israel, Kazakhstan) and 2 for 2040 (Switzerland, Kazakhstan); the
median 2040 probability is 0.11. With ARIMA instead of the ensemble, 6 countries reach
0.5 in 2040; fitting only on data up to 2019, none do. The 2040 on/off-track call (at
0.5) is unchanged for 94% and 97% of countries in these two sensitivity analyses. The SARIMA+LSTM hybrid, reported
separately because it has no prediction intervals, had a lower h = 10 MASE (2.70) than
the ensemble on the same country-origin pairs (`T4_hybrid.csv`).

The Eurostat validation run currently fails in the LightGBM backtest: at the first
origin each series has 8 years, and after the conformal hold-out of 3 years the 5 that
remain are too few for LightGBM's lag features. This is pending a fix. GBD results need
the manual download above.

## Reproduce

Requires Python 3.11.

    python3.11 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.lock && pip install -e .
    make test
    make all DATASET=who          # about 1.5 minutes on a laptop CPU

`make all` runs the five stages in order; each can also be run on its own
(`make backtest DATASET=who`) or through the CLI:

    python -m gbci.pipeline {data,backtest,evaluate,project,report,all} \
        --dataset who|gbd|eurostat [--refresh] [--out DIR] [--models a,b,...]

The pipeline reads the committed snapshots; `--refresh` downloads new dated snapshots
from OWID, Eurostat and the World Bank. Outputs go to `outputs/<dataset>/`:

| Stage | Files |
|---|---|
| `data` | `clean_long.csv` (log rate), `exclusions.csv`, `groups.csv` |
| `backtest` | `backtest_h10.csv` (all models), `backtest_h15.csv` (long-horizon supplement) |
| `evaluate` | `tables/T1_scores.csv` (MAE, RMSE, sMAPE, MASE, 80/95% coverage at h = 1, 5, 10), `tables/T2_dm.csv` (country-level Diebold–Mariano-type tests against the selected model and drift), `tables/T4_hybrid.csv`, `tables/T5_long_h.csv`, `selection.json` |
| `project` | `tables/T3_assessment_{main,second_best,covid}.csv`, `projection_main.csv` |
| `report` | `figures/F1`–`F6` (trajectories, MASE by horizon, coverage, on-track probability by region, fan charts, sensitivity) |

## How the model is chosen

The rule was written into `src/gbci/evaluate.py` and `src/gbci/config.py` before any
2030/2040 projection was run, and is not tuned afterwards:

1. Run every candidate (`linear`, `naive`, `drift`, `ets`, `arima`, `lgbm_id`,
   `lgbm_noid`, `ensemble`, `mlp`) through the same rolling-origin backtest. A country
   enters a fold only if it has at least 20 training years ending at the origin and
   observed data for all 10 test years, so every model is scored on the same
   country-origin-horizon cells. Models are fitted on log rates; errors are computed on
   the rate scale.
2. Take the lowest mean MASE at h = 10.
3. Among the models within 5% of that MASE, pick the one whose 95% interval coverage is
   closest to 0.95.
4. The second-best model is chosen by the same rule after removing the best; it is used
   as a sensitivity analysis.

The `hybrid` model is never a candidate. Each country's on-track probability is the
selected model's predictive probability that the 2030 or 2040 rate is below
`baseline x 0.975^(year - 2020)`, treating the forecast as Gaussian on the log scale. The
2020 baseline is the model's own 2020 value from data up to 2019, not the noisy single
observed year.

## Repository map

    src/gbci/
      config.py        pre-registered constants and per-dataset profiles
      data.py          OWID download, cleaning, gap filling, World Bank groups
      sources.py       GBD and Eurostat loaders; load_long(dataset)
      backtest.py      calendar-aligned rolling-origin folds and runner
      metrics.py       MAE, RMSE, sMAPE, MASE scale, coverage
      models/          linear and statsforecast baselines, global LightGBM and MLP with
                       pooled conformal intervals, SARIMA+LSTM hybrid, ensemble, registry
      evaluate.py      scoring, country-level DM test, model selection
      project.py       2030/2040 projection and on-track assessments
      target.py        GBCI target ratio and on-track probability
      pipeline.py      command-line stages
      report.py        figures
    tests/             pytest suite (no-leakage, metrics, target, pipeline smoke test)
    data/raw/          dated data snapshots
    docs/              design spec, implementation plan, literature check

## Limitations

The 2020 baseline is treated as fixed, so its uncertainty is not propagated. On-track
probabilities use a Gaussian approximation on the log scale built from each model's
interval width. Inclusion requires 30 years of vital-registration data, so the WHO
results cover mostly high- and upper-middle-income countries.
