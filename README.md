# gbci-forecast

Which countries are on track to meet the WHO Global Breast Cancer Initiative (GBCI)
target? This repository backtests a set of forecasting models on national female
breast-cancer mortality, picks one model with a rule fixed in advance in the repository
(commit 89179f8) before any projection was run, and uses it to estimate each country's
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

### Proposed model `bayes`: confirmatory test results

`bayes` is a hierarchical Bayesian damped local linear trend model (NumPyro NUTS, 4 chains
x (1000 warmup + 2000 samples), seed 42, each country fitted on its last W = 20 years). It
was proposed after the pre-specified analysis below. It was tuned only on the WHO
development origins 2004 and 2006 and frozen at the git tag `bayes-frozen` before any test
run (`docs/bayes-dev-log.md`). The window W = 20 was chosen on the dev origins by the
pre-specified rule (lowest MASE; W = 30 was within 5%, and cov95 tied). The margin over
W = 30 was 0.4%, which is within Monte Carlo variation: across the W = 20 dev runs MASE
ranged from 1.858 to 1.945 (see `docs/bayes-dev-log.md`). The test sets are WHO origins
2008, 2010 and 2012, all GBD origins and all Eurostat origins. The pre-specified model
selection (`best` = ensemble, `second` = ETS in `outputs/who/selection.json`) is unchanged,
and every non-bayes backtest row, T1, T2 and `best`/`second` reproduce the pre-bayes run
exactly (`make check-reproduction`, tolerance 1e-9, 1e-6 for hybrid and MLP).

**Takeover rule (WHO test origins only, fixed before the test run).** `bayes` replaces
the ensemble as the main model only if all three hold on the same cells. Result
(`outputs/who/selection.json` → `takeover`; 163 country-origin cells at h = 10 and 156
retrospective samples):

| Criterion | bayes | ensemble | Rule | Pass |
|---|---|---|---|---|
| MASE, h = 10 | 1.848 | 2.479 | <= 1.05 x 2.479 = 2.603 | yes |
| 95% coverage, h = 10 | 0.945 (distance 0.005) | 0.975 (distance 0.025) | distance to 0.95 no larger | yes |
| Brier score, retrospective GBCI check | 0.1122 | 0.1140 | no higher | yes |

All three pass, so **`bayes` takes over as the main WHO model** (`main_model` = bayes).
The ensemble remains the pre-specified selection and is reported as the `preregistered`
sensitivity analysis. (Output file names keep the label `preregistered`; the paper calls these
choices pre-specified: they were committed to this repository before the results they govern
were computed, not registered on a public registry.) The MASE and coverage margins are large. The Brier margin is small
(0.0018), and its bootstrap intervals overlap almost completely (below). Neither model's
Brier score beats the trivial forecast that never predicts "on track": bayes's 0.1122 and
the ensemble's 0.1140 are both above that forecast's 17/156 = 0.109 (T9 below).

The decision is not robust to the choice of test origins (post hoc, for information only;
`tables/T1b_takeover_by_origin_subset.csv`). The rule was re-applied with each test origin
left out and with each origin alone. Only the first row is the decision:

| Origins | Cells | MASE bayes / ensemble | cov95 bayes / ensemble | Brier bayes / ensemble | All three pass |
|---|---|---|---|---|---|
| 2008, 2010, 2012 (decision) | 163 | 1.848 / 2.479 | 0.945 / 0.975 | 0.1122 / 0.1140 | yes |
| 2010, 2012 | 106 | 1.698 / 2.277 | 0.934 / 0.962 | 0.1230 / 0.1249 | **no** (coverage) |
| 2008, 2012 | 108 | 1.762 / 2.519 | 0.954 / 0.981 | 0.0984 / 0.1012 | yes |
| 2008, 2010 | 112 | 2.072 / 2.633 | 0.946 / 0.982 | 0.1151 / 0.1160 | yes |
| 2008 only | 57 | 2.126 / 2.855 | 0.965 / 1.000 | 0.0924 / 0.0941 | yes |
| 2010 only | 55 | 2.016 / 2.403 | 0.927 / 0.964 | 0.1383 / 0.1383 | **no** (coverage) |
| 2012 only | 51 | 1.355 / 2.142 | 0.941 / 0.961 | 0.1054 / 0.1094 | yes |

bayes has the lower MASE and the lower (or equal) Brier score in every subset. Without
origin 2008, bayes undercovers more (0.934) than the ensemble overcovers (0.962), so the
coverage criterion fails. Dropping the non-converged 2012 fit (below) leaves the decision
unchanged.

**Convergence warnings.** Several fits miss the frozen convergence target (every R-hat
<= 1.01, no divergent transitions). The worst is the WHO **test origin 2012**: max R-hat
3.21 at `sigma_slope[THA]`, 116 parameters flagged, 1 divergence and a minimum ESS of 2.
That fit is part of the takeover comparison. WHO origin 2008 has R-hat 1.016 at `tau_beta`
(2 parameters flagged); 2004, 2006 and 2010 are within target. The **main WHO projection
fit** (all data to 2024) has max R-hat 1.137 at `sigma_slope[GEO]`, 137 parameters flagged
and no divergences. The same fit is reused for the WHO side of T7b. The WHO sensitivity
fits have max R-hat 1.023 (`pre2020`), 1.021 (`covid_interp`) and 1.012 (`nofill`). Every
Eurostat origin misses the target, with max R-hat 1.04–1.06 and 1, 61 and 7 divergences at
2018, 2019 and 2020. GBD origins 2012 and 2013 have max R-hat 1.045 and 1.041 (at
`scale_obs`) and 2009 has 1.012; GBD has no divergences. The GBD projection fit has max
R-hat 1.053. Full diagnostics are in `outputs/<dataset>/bayes_diagnostics.csv`,
`bayes_diagnostics_project.csv` and `outputs/cross/bayes_diagnostics_cross.csv`. Results
from these fits are reported as computed. The model was not re-tuned after the test run.

**Per-country convergence flags.** Every bayes assessment table (`T3_assessment_main.csv`
for WHO, `T3_assessment_bayes.csv` for GBD, the WHO sensitivity tables and the T7b
tables) has two extra columns. `max_rhat` is the largest R-hat over the country's own
parameters (`beta`, `sigma_obs`, `sigma_level`, `sigma_slope`, `mu_last`) in the fit that
produced the row. `bayes_converged` means none of them exceeds 1.01. In the **main WHO fit
only 2 of 62 countries pass (Brazil, United States)**. The median country max R-hat is
1.034; 13 countries exceed 1.05 and 2 exceed 1.10. **None of the 6 (2030) or 4 (2040)
on-track countries passes**: their max R-hat ranges from 1.037 (Denmark) to 1.137
(Georgia), with Kazakhstan at 1.082. The WHO sensitivity fits do better: 58 of 62 countries
pass in `pre2020`, 34 of 62 in `covid_interp` and 48 of 49 in `nofill`. On GBD, 191 of 201
countries pass in the projection fit, including all three on-track countries (Armenia,
Azerbaijan, Kazakhstan). In the T7b fit restricted to the 62 shared countries, all 62
pass.

**Seed sensitivity of the main WHO projection** (`T3_bayes_seed_sensitivity.csv`, per
country; `T3_bayes_seed_sensitivity_counts.csv`). This check was **added after the
convergence results above were seen** (post hoc; it was not planned before the test run).
The main fit was refitted with seeds 1 and 2, all other settings frozen. Both refits also miss the target: max R-hat 1.063 (seed
1, 91 parameters flagged) and 1.207 (seed 2, 137 flagged), both at `sigma_slope[GEO]`.

| Seed | On track 2030 | On track 2040 | Countries converged | On track among converged (2030 / 2040) |
|---|---|---|---|---|
| 42 (main) | 6 | 4 | 2 of 62 | 0 / 0 |
| 1 | 5 | 3 | 5 of 62 | 0 / 0 |
| 2 | 5 | 3 | 1 of 62 | 0 / 0 |

One country (United States) converges under every seed, and it is off track. The on-track
probabilities themselves vary little between seeds. Kazakhstan's 2030 probability ranges
from 0.910 to 0.919, and no country that is on track under any seed varies by more than
0.021 (Georgia 2030). The count changes only
for countries at the threshold: Israel in 2030 (0.503 with seed 42; 0.490 and 0.488) and
Georgia in 2040 (0.517; 0.4998 and 0.497).

**Post-freeze sensitivity: long chains.** This analysis was **added after the freeze**. The
author decided on it after seeing the convergence results above, and it does not change the
main result or the takeover. `make longchain DATASET=who` refits the main WHO projection
with 4 chains x (4000 warmup + 8000 samples), seed 42, every other setting frozen. All
32,000 draws are used, with no thinning; the long fit took 570 s in the latest run, and peak memory was
6.2 GB (measured in an earlier run). The same stage refits the main fit with the frozen settings, and that refit
reproduces `T3_assessment_main.csv` exactly. Results are in `T3_bayes_longchain.csv`,
`T3_bayes_longchain_counts.csv` and `T3_bayes_derived_rhat.csv`, and the diagnostics are in
`bayes_diagnostics_project.csv` as `longchain`:

| | Main fit (frozen) | Long chains |
|---|---|---|
| Max parameter R-hat | 1.137 (`sigma_slope[GEO]`) | 1.045 (`sigma_slope[GEO]`) |
| Parameters with R-hat > 1.01 | 137 | 28 |
| Divergent transitions | 0 | 2 |
| Countries converged (per-country flag) | 2 of 62 | 45 of 62 |
| On track 2030 / 2040 | 6 / 4 | 5 / 4 |
| On track and converged 2030 / 2040 | 0 / 0 | 2 / 1 |
| Countries with a derived-quantity R-hat > 1.01 | 2 | 0 |

**The long chains still do not reach R-hat <= 1.01 everywhere, and they have 2 divergent
transitions.** 17 countries still fail the per-country flag: Armenia, Croatia, Cuba,
Georgia, Guatemala, Italy, Kazakhstan, Mauritius, Mexico, Moldova, North Macedonia, Poland,
Romania, Slovakia, Thailand, Ukraine and Uruguay. Their worst R-hat is 1.045 (Georgia),
and the median country max R-hat is 1.007. Three of the countries on track under the long
fit are among them: Kazakhstan (1.023), Georgia (1.045) and Armenia (1.012). The on-track
countries that converge are Switzerland and Denmark in 2030, and Denmark in 2040. One call
changes: Israel's 2030 probability falls from 0.503 to 0.494. The 2040 calls are unchanged,
and no probability moves by more than 0.014 (median 0.002).

The derived quantities are the 2020 baseline level μ[c, 2020], the predicted log rate at
2030 and 2040, and the log ratio of prediction to baseline that p_on_track thresholds.
Their split R-hat over the 4 chains is in `T3_bayes_derived_rhat.csv`. The informative one
is the baseline level μ[c, 2020]: in the main fit it has R-hat > 1.01 for 2 countries,
Georgia (1.024, ESS 145) and Croatia (1.012), and with the long chains for none (all
<= 1.0054, minimum ESS 1,535). The R-hat of the predicted 2030/2040 log rates and of the
log ratios (main fit: <= 1.0082 for every country, minimum ESS 852) is not good evidence of
convergence, because these quantities include independent predictive noise, which makes
the chains look alike. The on-track calls changed for 1 country with the long chains
(Israel 2030, p of about 0.5, above). The worst parameter R-hat values are in countries'
noise scales (`sigma_slope`, `sigma_level`) and the hierarchical scales.

**T1b: accuracy against the pre-specified models (WHO).** Test origins only
(`tables/T1b_scores_test.csv`: h = 10, the 163 cells of the takeover comparison). This
test-origins-only table was **added after the first official run**, so that the
confirmatory comparison does not mix in the dev origins; its numbers are those the
takeover rule had already compared:

| Model | MASE | 80% coverage | 95% coverage |
|---|---|---|---|
| bayes | 1.85 | 0.804 | 0.945 |
| ETS | 2.36 | 0.718 | 0.877 |
| ensemble | 2.48 | 0.883 | 0.975 |
| MLP | 2.70 | 0.945 | 0.994 |
| ARIMA | 2.77 | 0.761 | 0.865 |
| LightGBM without ID | 3.01 | 0.914 | 0.994 |
| naive | 3.04 | 0.761 | 0.865 |
| LightGBM with ID | 3.09 | 0.926 | 0.988 |
| drift | 3.79 | 0.748 | 0.933 |
| linear | 7.63 | 0.264 | 0.356 |

`tables/T1b_scores_with_bayes.csv` covers **all origins (dev + test)**, 2004–2012, so it
includes the two dev origins bayes was tuned on (274 cells at h = 10). There bayes has
MASE 1.86 and 95% coverage 0.964, against 2.62 / 0.821 for ETS and 2.74 / 0.982 for the
ensemble. The country-level DM-type test (`T2b_dm_bayes.csv`) also pools all origins
(dev + test). On it, bayes is more accurate than the ensemble at h = 10 (squared error
p = 0.013, absolute error p = 0.0014; Wilcoxon p = 0.001 and 0.003).

**T9: retrospective GBCI check (WHO).** Can each model's on-track probability, made at the
origin, predict whether the 3-year mean rate 10 years later fell by at least 2.5%/yr? On
the test origins there are 156 samples, of which 17 (11%) were on track
(`tables/T9_retro_scores.csv`, Brier score with a country-bootstrap 95% interval; p >= 0.5
counts as on track):

| Model | TP | FP | TN | FN | Sensitivity | Specificity | Brier (95% CI) |
|---|---|---|---|---|---|---|---|
| bayes | 2 | 9 | 130 | 15 | 0.12 | 0.94 | 0.112 (0.065–0.168) |
| ensemble | 0 | 0 | 139 | 17 | 0.00 | 1.00 | 0.114 (0.068–0.170) |
| ETS | 3 | 8 | 131 | 14 | 0.18 | 0.94 | 0.122 (0.070–0.188) |
| ARIMA | 1 | 5 | 134 | 16 | 0.06 | 0.96 | 0.117 (0.067–0.177) |
| linear | 0 | 0 | 139 | 17 | 0.00 | 1.00 | 0.109 (0.046–0.185) |

No model separates on-track from off-track countries well. The lowest test Brier score is
the linear trend's (0.109). That equals the score of always forecasting "not on track"
(17/156 = 0.109), and no model beats it. All intervals overlap. The dev origins give the
same picture: 107 samples, 8 on track, bayes 0.088 and ensemble 0.090, with no true
positives for either.

**Main WHO projection with bayes.** 6 of 62 countries have an on-track probability of at
least 0.5 for 2030: Kazakhstan 0.91, Georgia 0.64, Armenia 0.60, Switzerland 0.55, Denmark
0.52 and Israel 0.503. 4 do for 2040: Kazakhstan 0.81, Armenia 0.54, Denmark 0.53 and
Georgia 0.52. The median probabilities are 0.11 (2030) and 0.06 (2040). The bayes 2020
baseline is the posterior of the smoothed 2020 level, so its uncertainty is propagated.
This is a different baseline from the other models' (`T3_assessment_main.csv`,
`T3b_sensitivity_agreement.csv`):

| Analysis | On track 2030 | On track 2040 | Same call 2030 / 2040 | Kappa 2030 / 2040 |
|---|---|---|---|---|
| main (bayes) | 6 | 4 | – | – |
| pre-specified selection (ensemble) | 5 | 2 | 98% / 94% | 0.90 / 0.30 |
| pre-specified second-best (ETS) | 7 | 7 | 98% / 92% | 0.91 / 0.50 |
| bayes fit on pre-2020 data only (`pre2020`) | 1 | 1 | 92% / 95% | 0.27 / 0.38 |
| bayes, 2020–21 interpolated (`covid_interp`) | 4 | 3 | 97% / 98% | 0.78 / 0.85 |
| bayes, no gap filling (`nofill`, 48 shared countries) | 4 | 2 | 100% / 100% | 1.00 / 1.00 |

The calls remain fragile. Fitting on pre-2020 data leaves only Denmark on track, in both
years. The countries near p = 0.5 (Israel, Denmark, Georgia, Armenia) move in or out across
the analyses. Against the ensemble, bayes adds Denmark in 2030 and Armenia, Denmark and
Georgia in 2040, and drops Switzerland in 2040.

**T8: required annual decline against the recent trend (descriptive).**
`tables/T8_required_decline.csv` gives, per country, the annual decline needed from the
latest data year (3-year mean rate) to reach the main model's 2030 and 2040 targets. It
compares that with the OLS trend of the last 10 observed years. For WHO (62 countries), the
median requirement is a decline of 2.92% per year to 2030 and 2.69% per year to 2040. The
median recent trend is a decline of only 1.34% per year, and 15 countries' rates rose over
the last 10 years. The median shortfall against the 2040 requirement is 1.47 percentage
points per year. 9 countries' recent decline already matches or beats the 2040
requirement (Armenia, Belgium, Switzerland, Estonia, Georgia, Croatia, Israel, Kazakhstan,
Luxembourg). For only 2 of them (Croatia, Kazakhstan) does the whole 95% interval of the
recent trend lie beyond it. Georgia is already below its 2030 target. GBD (201 countries) is further off: the
median requirement is a decline of 4.03% per year to 2030 and 3.13% per year to 2040, the
median recent trend is a rise of 0.82% per year (133 countries rising), the median
shortfall to 2040 is 3.94 points per year, and 6 countries meet the 2040 requirement.

**bayes on GBD and Eurostat (external validation; the takeover is judged on WHO only).**
On GBD (1,005 country-origin pairs, origins 2009–2013), bayes has the lowest h = 10 MASE,
7.23 against 8.21 for the selected LightGBM without ID and 8.14 for LightGBM with ID.
Its 95% coverage is lower (0.913 against 0.939), and it is more accurate than LightGBM
without ID on the DM-type test (squared error p = 2.8e-7). Its retrospective Brier score is
worse: 0.036 (0.023–0.051) against 0.031 (0.017–0.047) for LightGBM without ID (32 of
1,005 samples on track; always forecasting "not on track" scores 0.032). With bayes, 3 GBD
countries are on track for 2030 (Armenia, Azerbaijan, Kazakhstan) and 1 for 2040 (Armenia),
against 1 and 0 for the main GBD model (`T3_assessment_bayes.csv`; kappa 0.50 / 0.00). On
Eurostat (h = 3), bayes has MASE 1.49 and 95% coverage 0.92, against 1.48 and 0.98 for
LightGBM.

**bayes vs bayes, WHO against GBD (post hoc, `outputs/cross/T7b_same_model.csv`).** The
same model is fitted on each source for the 62 shared countries. The 2040 on-track
probabilities correlate at r = 0.69, against 0.44 for the ensemble and 0.31 for LightGBM
without ID. The calls still disagree: 4 on track with WHO data (Kazakhstan, Armenia,
Denmark, Georgia) and none with GBD, so kappa is 0 (58 of 62 same call). The median 2040
rate as a share of baseline is 0.76 with WHO data and 0.84 with GBD data. The GBD-side fit
converges for all 62 countries. The WHO-side fit (the main projection fit) converges for
only 2, and none of the 4 WHO on-track countries is among them. The three-model table is
under "Cross-dataset validation" below.

### Pre-specified analysis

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

Projecting with the ensemble, the pre-specified selection, 5 of 62 countries have an
on-track probability of at least 0.5 for 2030 (Armenia, Switzerland, Georgia, Israel,
Kazakhstan) and 2 for 2040 (Switzerland, Kazakhstan); the median 2040 probability is 0.11.
Since the takeover, this is the `preregistered` sensitivity analysis
(`T3_assessment_preregistered.csv`, same counts). These calls are fragile. Agreement is the
share of countries with the same call at p = 0.5, and Cohen's kappa corrects it for
chance. The table below compares the ensemble's own sensitivity analyses with the
ensemble's main assessment (`T3b_preregistered_agreement.csv`, with
`T3_preregistered_{pre2020,covid_interp,nofill}.csv`; written by the project stage after
the takeover and identical to the pre-bayes run, checked by `make check-reproduction`). In
`T3b_sensitivity_agreement.csv` and F6 the comparisons are made against bayes (above).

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

T7 (`T7_who_vs_gbd.json`, F7) is the pre-specified comparison. It compares WHO's
pre-specified selection (the ensemble, `T3_assessment_preregistered.csv` since the
takeover) with GBD's main assessment, whatever the takeover; the models are recorded in
the file. On the 62 countries in both WHO and GBD, the 2040 on-track probabilities
correlate weakly (Pearson r = 0.19). 60 of 62 countries (97%) get the same call, but only
because nearly all are off track in both: Switzerland and Kazakhstan, on track with WHO
data, are off track with GBD, and GBD has no on-track country, so Cohen's kappa is 0. The
two assessments use different selected models (WHO: ensemble; GBD: LightGBM without ID),
so this comparison mixes the effect of the data source with that of the model.

**Same model on both datasets (post hoc, `T7b_same_model.csv`).** This analysis was added
after the results above were seen and is not part of the rule fixed in advance. Each
dataset's selected model is applied to both datasets, restricted to the 62 shared
countries (global models are trained on those 62 only), so within a row only the data
source differs:

| Model | r (2040 p) | On track WHO / GBD | Kappa | Median 2040 rate / baseline, WHO / GBD |
|---|---|---|---|---|
| ensemble (WHO's pre-specified choice) | 0.44 | 2 / 1 | -0.02 | 0.87 / 0.91 |
| LightGBM without ID (GBD's choice) | 0.31 | 0 / 0 | 1.00 | 0.89 / 0.88 |
| bayes (WHO's main model after the takeover) | 0.69 | 4 / 0 | 0.00 | 0.76 / 0.84 |

T7b fits the pre-specified choices of both datasets, then the new WHO main model (bayes),
and writes `T7b_assess_<model>_<dataset>.csv` for each. Files left over from earlier runs
are removed. The WHO-side bayes fit is the main projection fit, which misses the
convergence target (max R-hat 1.137; 2 of 62 countries pass the per-country flag). The
GBD-side fit on the 62 countries converges (max R-hat 1.007, no divergences; all 62
pass).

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
(version v1.0-preprint). The Zenodo record holds this repository at tag v1.0-preprint and,
as a second file, the `outputs/` folder of the run reported in the manuscript, without the
three files that contain GBD input values (IHME terms). See
`CITATION.cff`.

## Licence

The code is released under the MIT licence (`LICENSE`). The data snapshots in `data/raw/`
keep their own terms (see the Data table above); the GBD file is not redistributed.

## Reproduce

Requires Python 3.11. Clone the full repository **with its tags**: the pipeline checks that
the proposed model is frozen against the git tag `bayes-frozen` (see below).

    git clone https://github.com/maxwellqiu/gbci-forecast.git && cd gbci-forecast
    git fetch --tags
    python3.11 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.lock && pip install -e .
    make test
    make all-datasets                 # who, eurostat, gbd (if the IHME file is present), crossdataset
    make longchain DATASET=who        # post-freeze long-chain sensitivity (not part of `all`)
    make check-reproduction           # old models vs the pre-bayes archive (needs outputs_pre_bayes/)

Run times of the official run (commit 46a204d) on a laptop CPU (Apple M-series), from the
`wall_s` of each stage in `outputs/<dataset>/manifest.json` and `outputs/cross/manifest.json`
(fit times from the run log); `make all-datasets` plus `make longchain` took 1 h 53 min:

| Run | Wall time | Mostly |
|---|---|---|
| `make all DATASET=who` | 36 min | backtest 13 min (5 bayes fits, 743 s), project 23 min (7 bayes fits of about 3 min: main, `pre2020`, `covid_interp`, `nofill`, the duplicate projection fit, seeds 1 and 2) |
| `make all DATASET=eurostat` | 3 min | backtest with 3 bayes fits |
| `make all DATASET=gbd` | 55 min | backtest 48 min (5 bayes fits on 201 countries, 2,750 s), project 7 min |
| `make crossdataset` | 6 min | T7b bayes fits on WHO and GBD (62 countries each) |
| `make longchain DATASET=who` | 13 min | the frozen-settings refit (191 s) and the long fit (570 s); peak memory 6.2 GB in an earlier run |

The design target for the proposed model (spec section 6) was a WHO pipeline under 1 hour;
the WHO run meets it (36 min). Without bayes (`--models` without it) the WHO pipeline takes about
70 seconds.

`make all` runs the five stages in order; each can also be run on its own
(`make backtest DATASET=who`) or through the CLI:

    python -m gbci.pipeline {data,backtest,evaluate,project,report,all,crossdataset,longchain} \
        [--dataset who|gbd|eurostat] [--refresh] [--out DIR] [--models a,b,...] \
        [--bayes-origins dev|all]

`crossdataset` compares the datasets under `--out` (default `outputs/`). `longchain` refits
the main WHO bayes projection with longer chains and needs `main_model` = bayes in
`selection.json`. `--bayes-origins dev` (backtest stage only, `make bayes-dev`) fits only
bayes, on the WHO development origins 2004 and 2006, into `outputs/who/bayes_dev/`.

**Freeze check.** Fitting bayes on anything but the development origins requires the
frozen files `src/gbci/config.py` and `src/gbci/models/bayes.py` to be identical to their
content at the tag `bayes-frozen`. In a full git clone with the tag, git checks that HEAD
descends from the tag and that the two files equal the tag's and have no uncommitted
change. Without git or the tag (a Zenodo or GitHub ZIP archive, a shallow clone, a clone
without `git fetch --tags`), the pipeline instead compares the SHA-256 of the two files with
`src/gbci/frozen_hashes.json`, written from the tag's blobs
(`git show bayes-frozen:<path> | shasum -a 256`). Each stage that fits bayes records the
check in `manifest.json` (`stages.<stage>.bayes_freeze`: `method` git or sha256,
`tag_ancestor`, `override`, `frozen_files_clean`, `fast` and the `bayes_settings` in force).
Two environment variables exist for the test suite only and must never be set for real
results: `GBCI_ALLOW_UNFROZEN=1` skips the freeze check (recorded as `override: true`), and
`GBCI_BAYES_FAST=1` replaces the frozen sampler settings with one short chain (recorded as
`fast: true`, with a warning on stderr; per-country convergence flags are then NaN, since
R-hat needs at least two chains).

The pipeline reads the snapshots pinned in `config.SNAPSHOTS`. `--refresh` downloads new
dated snapshots from OWID, Eurostat and the World Bank next to them; it refuses to
overwrite an existing file, and the new files are used only after `config.SNAPSHOTS` is
edited to name them (which, since `config.py` is frozen, also stops bayes from running).
CI runs the tests on Ubuntu with CPU-only torch; the hybrid and MLP results may differ in
the last digits across operating systems and CPUs. Outputs go to `outputs/<dataset>/`:

| Stage | Files |
|---|---|
| `data` | `clean_long.csv` (log rate), `clean_long_nofill.csv` (same, without gap filling), `exclusions.csv`, `imputations.csv`, `groups.csv` |
| `backtest` | `backtest_h10.csv` (all models; `backtest_h3.csv` for eurostat), `backtest_h15.csv` (long-horizon supplement, who only), `retro_probs.csv` (h >= 10) |
| `evaluate` | `tables/scores_by_h.csv` (every horizon), `tables/T1_scores.csv` (MAE, RMSE, sMAPE, MASE, 80/95% coverage at h = 1, 5, 10; eurostat h = 1, 2, 3), `tables/T2_dm.csv` (country-level Diebold–Mariano-type tests against the selected model and drift, with Holm-adjusted p), `tables/T4_hybrid.csv`, `tables/T5_long_h.csv`, `selection.json`; for h >= 10, the retrospective GBCI check `tables/T9_retro_scores.csv`, `tables/T9b_retro_calibration.csv` (and `retro_probs.csv` is rewritten) |
| `project` | `tables/T3_assessment_{main,second_best,pre2020,covid_interp,nofill}.csv`, `tables/T3b_sensitivity_agreement.csv`, `tables/T8_required_decline.csv`, `projection_main.csv` |
| bayes (when in the model set) | backtest: `bayes_diagnostics.csv`; evaluate: `tables/T1b_scores_with_bayes.csv` (all origins, dev + test), `tables/T2b_dm_bayes.csv` (all origins), and for who `tables/T1b_scores_test.csv` (test origins, takeover cells), `tables/T1b_takeover_by_origin_subset.csv` and the `takeover` block in `selection.json`; project: `tables/T3_assessment_{bayes,preregistered}.csv` (bayes tables carry `max_rhat` and `bayes_converged` per country), after a takeover also the pre-specified model's `tables/T3_preregistered_{pre2020,covid_interp,nofill}.csv` and `tables/T3b_preregistered_agreement.csv`, `tables/T3_bayes_seed_sensitivity.csv` and `_counts.csv` (when bayes is the main model), `bayes_diagnostics_project.csv`; `make longchain DATASET=who` (post-freeze, not part of `all`): `tables/T3_bayes_longchain.csv`, `_counts.csv`, `tables/T3_bayes_derived_rhat.csv`, and rows `longchain` in `bayes_diagnostics_project.csv` |
| `report` | `figures/F1`–`F6` (trajectories, MASE by horizon, coverage, on-track probability by region, fan charts, sensitivity), `F8_required_vs_recent.png` (required against recent decline) and `F9_retro_calibration.png` (retrospective check calibration); figures whose inputs are missing are skipped |
| `crossdataset` | `outputs/cross/`: `T6_ranks.csv`, `T6b_rank_agreement.csv`, `T7_who_vs_gbd.json`, `F7_who_vs_gbd_p.png`, `T7b_same_model.csv`, `T7b_assess_<model>_<dataset>.csv`, `bayes_diagnostics_cross.csv` |
| every stage | `manifest.json` (git commit, snapshot sha256, Python and package versions; per stage the finish time, commit, `wall_s` and, when bayes was fitted, `bayes_freeze`; for `longchain` also its settings, fit times and `main_refit_identical`) |

Each stage first deletes the files it owns (`STAGE_OUTPUTS` in `src/gbci/pipeline.py`), so
re-running a stage with other models or options leaves no stale file behind; for example,
a re-run without bayes removes every bayes table. The one carry-over is the long-chain
output: the project stage keeps `T3_bayes_longchain*.csv`, `T3_bayes_derived_rhat.csv` and
the `longchain` diagnostics rows only while the main model is still bayes, and removes them
otherwise. They are the output of `make longchain`, which refits the main fit and records in
its manifest whether that refit reproduces `T3_assessment_main.csv` (`main_refit_identical`).

The project stage fits the main bayes model twice: once for the assessment
(`T3_assessment_main.csv`) and once for `projection_main.csv` (the F1 and F5 paths). Both
fits use the same data, seed 42 and frozen settings, and the chains run sequentially, so on
one machine the second fit repeats the first; its diagnostics are not saved separately.

In `T2_dm.csv`, `mean_loss_diff_model_minus_ref` is the mean over countries of
loss(`model`) − loss(`reference`) on the rate scale (squared or absolute error, column
`loss`). Negative mean_loss_diff_model_minus_ref (and t) means `model` is more accurate
than `reference`. Running a stage with `--models` but without `--out` overwrites the
official outputs (the CLI prints a warning).

## How the model is chosen

The rule was fixed in advance in the repository (commit 89179f8, `src/gbci/evaluate.py`
and `src/gbci/config.py`) before any projection was run, and is not tuned afterwards.
(On 30 November 2026, before the repository was made public, its history was rewritten
to remove local file paths from three documentation files; commit dates and code were
not changed, and the commit hashes cited here refer to the rewritten history. The comment
in `src/gbci/config.py`, which is frozen at the `bayes-frozen` tag and so cannot be
edited, still names commit 89179f8 by its earlier hash, 0ef95d5.) The rule:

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
margin is small (see the ARIMA note above). For the candidate models, each country's
on-track probability is the model's predictive probability that the 2030 or 2040 rate is
below `baseline x 0.975^(year - 2020)`, treating the forecast as Gaussian on the log scale.
Their 2020 baseline is the model's point forecast for 2020, fitted only on each country's
data up to and including 2019, for every country (whether or not 2020 is observed). It is
not the single observed 2020 value, which is noisier and may be affected by COVID-19.

The proposed model `bayes` was added later and is never a candidate: `best` and `second`
are computed exactly as above. It can replace `best` as the main model on WHO only, by the
takeover rule fixed before its test run (on the WHO test origins 2008, 2010 and 2012 at
h = 10, on the same cells: MASE at most 1.05 times the ensemble's, 95% coverage no further
from 0.95, and a Brier score no higher in the retrospective check). That rule passed, so
the main WHO model is `bayes` (`main_model` in `selection.json`). Its on-track probability
is computed from posterior draws rather than a Gaussian approximation: per draw, the 2020
baseline is the smoothed latent level μ[c, 2020] of the same fit, and the probability is
the share of draws whose 2030 or 2040 log rate is at or below the target. The
pre-specified selection (the ensemble) is kept as the `preregistered` sensitivity
analysis.

## Repository map

    src/gbci/
      config.py        constants fixed in advance, per-dataset profiles, pinned snapshots
      data.py          OWID download, cleaning, gap filling, World Bank groups
      sources.py       GBD and Eurostat loaders; load_long(dataset)
      backtest.py      calendar-aligned rolling-origin folds and runner
      metrics.py       MAE, RMSE, sMAPE, MASE scale, coverage
      models/          linear and statsforecast baselines, global LightGBM and MLP with
                       pooled conformal intervals, SARIMA+LSTM hybrid, ensemble, registry
      models/bayes.py  the proposed hierarchical Bayesian model (frozen at `bayes-frozen`)
      frozen_hashes.json  SHA-256 of the frozen files at the tag (freeze check without git)
      evaluate.py      scoring, country-level DM test, model selection, takeover rule
      retro.py         retrospective GBCI check (samples, probabilities, Brier, calibration)
      decline.py       required annual decline against the recent trend (T8)
      crossval.py      cross-dataset rank agreement and WHO-vs-GBD comparisons (T6, T7, T7b)
      project.py       2030/2040 projection, on-track assessments and sensitivity analyses
      manifest.py      run provenance (manifest.json)
      target.py        GBCI target ratio and on-track probability
      pipeline.py      command-line stages, freeze check, stage-owned output files
      report.py        figures
    scripts/check_reproduction.py  old models' results against the pre-bayes archive
    tests/             pytest suite (no-leakage, metrics, target, pipeline smoke test)
    data/raw/          dated data snapshots
    docs/              design specs, implementation plans, literature check,
                       bayes-dev-log.md and bayes-dev/ (development runs of the proposed model)
    paper/             manuscript (pandoc Markdown), references, citation style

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

`bayes` (the main WHO model since the takeover) computes on-track probabilities from
posterior draws and propagates the uncertainty of its 2020 baseline, so the Gaussian
approximation and the fixed baseline above apply only to the other models. Several bayes
fits miss the convergence target, including the WHO test origin 2012 (R-hat 3.21) and the
main WHO projection fit (R-hat 1.14). In that fit only 2 of 62 countries pass the
per-country convergence flag, and no on-track country does. A post-freeze refit with
longer chains raises that count to 45 but still misses the target; see the result
summary. The seed refits, the long-chain refit and the test-origins-only T1b table were
added after results were seen. `src/gbci/config.py` and `src/gbci/models/bayes.py` are
frozen at the git tag `bayes-frozen`. Any edit to them, committed or not, makes the
pipeline refuse to run bayes (checked with git, or with `src/gbci/frozen_hashes.json`
without git; see Reproduce).
