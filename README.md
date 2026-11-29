# gbci-forecast

Which countries are on track to meet the WHO Global Breast Cancer Initiative (GBCI)
target? This repository backtests a set of forecasting models on national female
breast-cancer mortality, picks one model with a rule fixed in advance in the repository
(commit 0ef95d5) before any projection was run, and uses it to estimate each country's
probability of reaching the target.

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
Here `linear` is a per-country linear trend in the log rate fitted on each country's full
available history up to the forecast origin; the exact fitting window used in the 2024
paper is not recorded in this repository, so `linear` is a reconstruction of that method,
not a re-run of it.

## Data

| Dataset | Source | Coverage | Use | Licence |
|---|---|---|---|---|
| `who` (main) | WHO Mortality Database 2026, via [Our World in Data](https://ourworldindata.org/grapher/breast-cancer-death-rate-in-women), female, age-standardised | 1950–2024 | backtest, selection, 2030/2040 assessment | CC BY 4.0 (OWID); snapshot in `data/raw/` |
| `gbd` | IHME Global Burden of Disease 2023, female, age-standardised death rate | 1980–2023 | validation, including countries WHO lacks | IHME terms of use; **not redistributed** (manual download below) |
| `eurostat` | Eurostat `hlth_cd_asdr2`, ICD-10 C50, female, standardised to the 2013 European population | 2011–2023 | short-horizon (h = 1–3) validation only | Eurostat reuse policy (free reuse with attribution); snapshot in `data/raw/` |

Country income groups and regions come from a dated World Bank country-list snapshot.
The exact snapshot files are pinned in `config.SNAPSHOTS`
(`owid_breast_2026-11-27.csv`, `wb_countries_2026-11-27.json`,
`eurostat_breast_2026-11-27.json`); the loaders read only those files. Every stage
writes `outputs/<dataset>/manifest.json` with the git commit, the sha256 of each snapshot
and the Python and package versions.

Inclusion (WHO): an ISO3 country code, at least 30 years in the longest contiguous run
ending at the country's last year (internal gaps of up to 2 years are log-linearly
interpolated), and a last year of 2018 or later. 62 countries qualify; the excluded ones
and the reason are listed in `outputs/who/exclusions.csv`. Gap filling imputes 66
country-years in 22 countries (`outputs/who/imputations.csv`, with the observed year each
interpolation reaches forward to). Imputed values are never scored as backtest truth, and
a country is left out of a backtest fold when one of its training years was interpolated
from a year after the origin. Without gap filling, 49 countries qualify (14 drop out;
Belize enters, because its gap-filled run contains a zero rate); this is the `nofill`
sensitivity analysis below.

Eurostat status flags: the snapshot has 5 values flagged provisional (`p`), all for
sub-national regions, so none is in the 33 country series used here; 19 country-level
values carry the flag "definition differs" (`d`). All values are used as if final.

**GBD manual download.** Go to <https://vizhub.healthdata.org/gbd-results/> (free IHME
login) and select: GBD Estimate = Cause of death or injury; Measure = Deaths;
Metric = Rate; Cause = Breast cancer; Location = All countries and territories;
Age = Age-standardized; Sex = Female; Year = 1980–2023. Download the CSV, rename it to
`gbd2023_breast_female_asr.csv` and place it in `data/raw/`. Without it,
`make data DATASET=gbd` stops with this message.

## Result summary

**WHO data.** In the backtest (62 countries, origins 2004–2012, 278 country-origin pairs
per model; 274 of them have an observed, non-imputed value at h = 10), mean MASE at
h = 10 years was 2.62 for ETS, 2.74 for the equal-weight ensemble (drift, ETS, ARIMA,
LightGBM with country ID), 2.83 for ARIMA, 3.14 for the random walk (naive), 3.17 for the
MLP, 3.28 and 3.39 for LightGBM without and with the country ID, 4.06 for random walk
with drift and 7.97 for the per-country linear trend (full table, all horizons:
`outputs/who/tables/T1_scores.csv`). Under the selection rule the ensemble was chosen: its
MASE is within 5% of ETS's (cut-off 2.754) and its 95% intervals covered 98.2% of
outcomes at h = 10, against 82.1% for ETS. ETS was second. ARIMA is outside the 5% window
by 0.072 (2.826 against 2.754). The linear trend's 95% intervals covered only 35.4% at
h = 10.

The ranking among the leading models is not statistically meaningful. On the
country-level DM-type test at h = 10 (squared error, `T2_dm.csv`; the t-test is primary),
none of ETS (p = 0.44), ARIMA (p = 0.23), naive (p = 0.82), the hybrid (p = 0.84),
LightGBM with ID (p = 0.12) or without (p = 0.97) or the MLP (p = 0.96) differs from the
ensemble, before or after Holm adjustment; only drift (p = 9.0e-5, Holm 0.0014) and the
linear trend (p = 1.2e-7) are clearly worse. The secondary Wilcoxon test is less
uniform: it rejects for naive, ARIMA, both LightGBMs and the MLP against the ensemble
(unadjusted p = 0.003–0.03), but not for ETS (p = 0.81) or the hybrid (p = 0.45). The
ensemble was chosen for its calibration, not for being more accurate.

The SARIMA+LSTM hybrid, reported separately because it has no prediction intervals and so
cannot be a candidate, had h = 10 MASE 2.63 on the same cells (`T4_hybrid.csv`), between
ETS and the ensemble. In a supplementary 15-year backtest on the 37 countries with at
least 50 years of data, the ensemble's 95% coverage at h = 15 was 94.4% (MASE 5.28,
`T5_long_h.csv`).

Projecting with the ensemble, 5 of 62 countries have an on-track probability of at least
0.5 for 2030 (Armenia, Switzerland, Georgia, Israel, Kazakhstan) and 2 for 2040
(Switzerland, Kazakhstan); the median 2040 probability is 0.11. These calls are fragile
(`T3b_sensitivity_agreement.csv`, F6; agreement is the share of countries with the same
call at p = 0.5, and Cohen's kappa corrects it for chance):

| Analysis | On track 2030 | On track 2040 | Same call 2030 / 2040 | Kappa 2030 / 2040 |
|---|---|---|---|---|
| main (ensemble) | 5 | 2 | – | – |
| second-best model (ETS) | 7 | 7 | 97% / 92% | 0.82 / 0.42 |
| fit on pre-2020 data only (`pre2020`) | 0 | 0 | 92% / 97% | 0.00 / 0.00 |
| 2020–21 interpolated between 2019 and 2022 (`covid_interp`) | 4 | 2 | 98% / 100% | 0.88 / 1.00 |
| no gap filling (`nofill`, 48 shared countries) | 3 | 2 | 100% / 100% | 1.00 / 1.00 |

The high agreement percentages mostly reflect the many countries that are off track under
every analysis. Fitting on pre-2020 data only flips every on-track call: none of the 5
(2030) or 2 (2040) countries stays on track, so kappa is 0. With ETS, Belgium and Denmark
join in 2030 and Armenia, Belgium, Denmark, Israel and Latvia in 2040. With 2020–21
interpolated, Georgia drops out in 2030 (its 2022 value is itself gap-filled, so this
analysis uses its data only up to 2019). Two of the five 2030 on-track countries, Armenia
and Georgia, exist in the analysis only because of gap filling: without it their
contiguous runs are shorter than 30 years. The other three, and both 2040 countries, keep
their calls.

**Eurostat data.** On 33 countries (2011–2023, origins 2018–2020, h = 1–3, no hybrid
or MLP), LightGBM was best by MASE at h = 3 (1.48, 95% coverage 0.98), ahead of the
ensemble (1.56), naive and drift (1.86), the linear trend (1.89), ETS (1.89) and ARIMA
(1.95). It is not significantly better than ARIMA or the ensemble on squared loss: both
have a slightly lower mean squared error (p = 0.92 and 0.67, t-test, `T2_dm.csv`). Its
two variants gave identical forecasts: with 165–231 training rows in total, LightGBM never
split on the country-ID feature, so `lgbm_id` and `lgbm_noid` are effectively one model
and fill both the best and second-best slots. The short Eurostat series use LightGBM lags
1–2 instead of 1–5 (a per-dataset setting in `config.py`).

**GBD data.** 201 countries and territories (IHME modelled estimates, 1980–2023; none
excluded and no gaps to fill; Cook Islands, Niue and Tokelau are dropped because they are
not World Bank economies). Origins 2009–2013 give 1,005 country-origin pairs. Mean MASE at
h = 10 was 8.14 for LightGBM with country ID, 8.18 for the ensemble, 8.21 for LightGBM
without ID, 8.43 for ETS, 8.91 for the MLP, 8.92 for drift, 9.30 for ARIMA, 10.55 for
naive and 12.48 for the linear trend; the hybrid scored 9.23 (`T4_hybrid.csv`). GBD MASE
is about three times WHO's because GBD series are smoothed model output: the in-sample
one-step naive error that scales MASE is small, so MASE should not be compared across
datasets in absolute terms. The three leading models are within 5% (cut-off 8.55), and
LightGBM without ID was selected for its 95% coverage (93.9%, against 97.2% with ID and
86.7% for the ensemble); LightGBM with ID was second. The per-country statistical models
undercover badly on GBD (95% coverage 55–75% for naive, drift, ETS and ARIMA). On the
country-level t-test at h = 10 (squared error) the selected model cannot be told apart
from LightGBM with ID (p = 0.93), the ensemble (p = 0.85) or ETS (p = 0.09, Holm 0.62);
ARIMA (Holm 0.011), the MLP (Holm 0.0002), the hybrid (Holm 0.024), naive and the linear
trend are worse.

Projecting with LightGBM without ID, 1 of 201 countries is on track for 2030 (Armenia,
p = 0.65) and none for 2040; the median probabilities are 0.001 and 0.005. With the
second-best model Armenia is also on track in 2040; fitting on pre-2020 data drops it in
2030; `covid_interp` and `nofill` change no call (`T3b_sensitivity_agreement.csv`).

A loader bug dropped five GBD locations (Somalia, Puerto Rico, Nauru, the US Virgin
Islands and Taiwan) whose GBD 2023 names differ from the World Bank list; it is fixed
and the numbers above include them. None of the five is among the 62 WHO countries.

**Changes from the earlier version of these results.** A review found two bugs, now
fixed: gap-filled values leaked future information into some backtest training windows
and were scored as if observed, and the conformal calibration fit of the global models
could see held-out calendar years of other countries. After the fixes, 2 country-origin
pairs leave the WHO backtest (Armenia 2004, Georgia 2008) and 24 imputed
country-origin test years are no longer scored. Every WHO MASE moved (ETS 2.76 to 2.62,
ensemble 2.82 to 2.74, ARIMA 2.90 to 2.83). The selected model is unchanged, but the
second-best changed from ARIMA to ETS: ARIMA had been inside the 5% window by only 0.0005
and is now outside it. The hybrid had the lowest h = 10 MASE before (2.70) and is now just
above ETS. The main projection does not depend on the backtest, so its probabilities,
on-track counts and countries are unchanged; the second-best sensitivity now uses ETS
(7 countries on track in 2030 and 7 in 2040, against 7 and 6 with ARIMA before). Eurostat results are unchanged (no gap-filled values,
and every series already qualified for calibration). The former `covid` analysis is now
called `pre2020`; `covid_interp` and `nofill` are new.

**Statistical tests.** `T2_dm.csv` compares every candidate (and the hybrid) with the
selected model and with drift at h = 1, 5, 10. Per country, the loss difference is
averaged over origins; the one-sample t-test on those country means (the DM-type test,
`p_t`) is primary, `p_t_holm` is `p_t` Holm-adjusted over all comparisons at the same
horizon and loss, and the Wilcoxon signed-rank p (`p_wilcoxon`) is a secondary robustness
check. Countries share calendar shocks (one origin's test window is the same years for
every country), so treating countries as independent may make these tests
anti-conservative.

### Cross-dataset validation

`python -m gbci.pipeline crossdataset` (or `make crossdataset`; `make all-datasets` runs every
dataset first) reads whichever datasets have outputs under `outputs/` and writes
`outputs/cross/`: `T6_ranks.csv` (candidate MASE ranks at each dataset's own horizon, ties
averaged), `T6b_rank_agreement.csv` (Spearman rho per dataset pair on shared models; NaN with
fewer than 3), and, when both WHO and GBD assessments exist, `T7b_same_model.csv` (post hoc, below) and `T7_who_vs_gbd.json` (Pearson r,
Cohen's kappa and share of identical on-track classes for 2040, p >= 0.5) and
`F7_who_vs_gbd_p.png`. It needs at least two datasets.

Model rankings agree weakly between WHO and GBD (Spearman rho = 0.25, 9 models), better
between GBD and Eurostat (0.65, 8 models), and not at all between WHO and Eurostat
(-0.23, 8 models; horizons 10 vs 3, and all Eurostat test windows fall in 2019–2023, the
COVID period). All three are underpowered.

On the 62 countries in both WHO and GBD, the 2040 on-track probabilities correlate weakly
(Pearson r = 0.19). 60 of 62 countries (97%) get the same call, but only because nearly
all are off track in both: Switzerland and Kazakhstan, on track with WHO data, are off
track with GBD, and GBD has no on-track country, so Cohen's kappa is 0. The two
assessments use different selected models (WHO: ensemble; GBD: LightGBM without ID), so
this comparison mixes the effect of the data source with that of the model.

**Same model on both datasets (post hoc, `T7b_same_model.csv`).** This analysis was added
after the results above were seen and is not part of the rule fixed in advance. Each
dataset's selected model is applied to both datasets, restricted to the 62 shared
countries (global models are trained on those 62 only), so within a row only the data
source differs:

| Model | r (2040 p) | On track WHO / GBD | Kappa | Median 2040 rate / baseline, WHO / GBD |
|---|---|---|---|---|
| ensemble (WHO's choice) | 0.44 | 2 / 1 | -0.02 | 0.87 / 0.91 |
| LightGBM without ID (GBD's choice) | 0.31 | 0 / 0 | 1.00 | 0.89 / 0.88 |

Two things follow. First, the flat GBD projections in the main GBD assessment come from
pooling: trained on all 201 GBD countries, LightGBM projects a median 2040 rate of 1.06
times baseline for these 62 countries, against 0.88 when trained on them alone. Rising
rates elsewhere pull the declining countries' projections toward flat. Second, the
on-track calls depend on the data source even with the model fixed: with the ensemble,
Switzerland and Kazakhstan are on track with WHO data and Armenia with GBD data, with no
country in common. The probabilities agree better with the model fixed (r = 0.44 against
0.19), but the individual calls are not robust.

### Pending

- Novelty check against the GBD 2023 breast-cancer analysis (Lancet Oncology, 2026): main
  text read (`docs/lit-check.md`, verdict novel); its appendices are still unread.

## Citation

Archived at Zenodo, doi:[10.5281/zenodo.24658676](https://doi.org/10.5281/zenodo.24658676)
(version v1.0-preprint; the DOI resolves once that version is published). See
`CITATION.cff`.

## Licence

The code is released under the MIT licence (`LICENSE`). The data snapshots in `data/raw/`
keep their own terms (see the Data table above); the GBD file is not redistributed.

## Reproduce

Requires Python 3.11.

    python3.11 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.lock && pip install -e .
    make test
    make all DATASET=who          # about 70 seconds on a laptop CPU (Apple M-series)

`make all` runs the five stages in order; each can also be run on its own
(`make backtest DATASET=who`) or through the CLI:

    python -m gbci.pipeline {data,backtest,evaluate,project,report,all} \
        --dataset who|gbd|eurostat [--refresh] [--out DIR] [--models a,b,...]

The pipeline reads the snapshots pinned in `config.SNAPSHOTS`. `--refresh` downloads new
dated snapshots from OWID, Eurostat and the World Bank next to them; it refuses to
overwrite an existing file, and the new files are used only after `config.SNAPSHOTS` is
edited to name them. CI runs the tests on Ubuntu with CPU-only torch; the hybrid and MLP
results may differ in the last digits across operating systems and CPUs. Outputs go to
`outputs/<dataset>/`:

| Stage | Files |
|---|---|
| `data` | `clean_long.csv` (log rate), `clean_long_nofill.csv` (same, without gap filling), `exclusions.csv`, `imputations.csv`, `groups.csv` |
| `backtest` | `backtest_h10.csv` (all models; `backtest_h3.csv` for eurostat), `backtest_h15.csv` (long-horizon supplement, who only) |
| `evaluate` | `tables/T1_scores.csv` (MAE, RMSE, sMAPE, MASE, 80/95% coverage at h = 1, 5, 10; eurostat h = 1, 2, 3), `tables/T2_dm.csv` (country-level Diebold–Mariano-type tests against the selected model and drift, with Holm-adjusted p), `tables/T4_hybrid.csv`, `tables/T5_long_h.csv`, `selection.json` |
| `project` | `tables/T3_assessment_{main,second_best,pre2020,covid_interp,nofill}.csv`, `tables/T3b_sensitivity_agreement.csv`, `projection_main.csv` |
| `report` | `figures/F1`–`F6` (trajectories, MASE by horizon, coverage, on-track probability by region, fan charts, sensitivity) |
| every stage | `manifest.json` (git commit, snapshot sha256, Python and package versions) |

In `T2_dm.csv`, `mean_loss_diff_model_minus_ref` is the mean over countries of
loss(`model`) − loss(`reference`) on the rate scale (squared or absolute error, column
`loss`). Negative mean_loss_diff_model_minus_ref (and t) means `model` is more accurate
than `reference`. Running a stage with `--models` but without `--out` overwrites the
official outputs (the CLI prints a warning).

## How the model is chosen

The rule was fixed in advance in the repository (commit 0ef95d5, `src/gbci/evaluate.py`
and `src/gbci/config.py`) before any projection was run, and is not tuned afterwards:

1. Run every candidate (`linear`, `naive`, `drift`, `ets`, `arima`, `lgbm_id`,
   `lgbm_noid`, `ensemble`, `mlp`) through the same rolling-origin backtest. A country
   enters a fold only if it has at least 20 training years ending at the origin and
   data for all 10 test years, and no training value interpolated from a year after the
   origin. Imputed test years are not scored. Every model is scored on the same
   country-origin-horizon cells. Models are fitted on log rates; errors are computed on
   the rate scale.
2. Take the lowest mean MASE at h = 10.
3. Among the models within 5% of that MASE, pick the one whose 95% interval coverage is
   closest to 0.95.
4. The second-best model is chosen by the same rule after removing the best; it is used
   as a sensitivity analysis.

The `hybrid` model is never a candidate. The rule is applied as written even when the
margin is small (see the ARIMA note above). Each country's on-track probability is the
selected model's predictive probability that the 2030 or 2040 rate is below
`baseline x 0.975^(year - 2020)`, treating the forecast as Gaussian on the log scale.
The 2020 baseline is the selected model's point forecast for 2020, fitted only on each
country's data up to and including 2019, for every country (whether or not 2020 is
observed). It is not the single observed 2020 value, which is noisier and may be
affected by COVID-19.

## Repository map

    src/gbci/
      config.py        constants fixed in advance, per-dataset profiles, pinned snapshots
      data.py          OWID download, cleaning, gap filling, World Bank groups
      sources.py       GBD and Eurostat loaders; load_long(dataset)
      backtest.py      calendar-aligned rolling-origin folds and runner
      metrics.py       MAE, RMSE, sMAPE, MASE scale, coverage
      models/          linear and statsforecast baselines, global LightGBM and MLP with
                       pooled conformal intervals, SARIMA+LSTM hybrid, ensemble, registry
      evaluate.py      scoring, country-level DM test, model selection
      project.py       2030/2040 projection, on-track assessments and sensitivity analyses
      manifest.py      run provenance (manifest.json)
      target.py        GBCI target ratio and on-track probability
      pipeline.py      command-line stages
      report.py        figures
    tests/             pytest suite (no-leakage, metrics, target, pipeline smoke test)
    data/raw/          dated data snapshots
    docs/              design spec, implementation plan, literature check

## Limitations

The 2020 baseline is treated as fixed, so its uncertainty is not propagated. On-track
probabilities use a Gaussian approximation on the log scale built from each model's
interval width. The LightGBM and MLP intervals use per-horizon split-conformal
quantiles pooled across countries; with few calibration windows these quantiles need not
increase monotonically with the horizon, which is why some fan-chart bands are jagged.
Inclusion requires 30 years of vital-registration data, so the WHO
results cover mostly high- and upper-middle-income countries. Gap-filled years are used
when fitting the projection models; the `nofill` analysis shows which calls depend on
them. The selected model's advantage is in calibration, not accuracy: at h = 10 it cannot
be told apart from ETS, ARIMA, naive or the hybrid.
