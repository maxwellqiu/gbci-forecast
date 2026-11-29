---
title: "Which countries are on track for the Global Breast Cancer Initiative target? A backtested comparison of forecasting models for national breast-cancer mortality"
author: "Wenyang Qiu"
status: "DRAFT, Task 13 steps 1-2. Abstract and final revision are step 3."
bibliography: references.bib
---

<!--
Drafting rules (plan Task 13):
- Every number below comes from outputs/ at the commit recorded in each manifest.json.
  The source table is given in brackets after each paragraph, e.g. [who/T1].
- [CHECK] marks a fact the author must confirm before submission.
- Do not reuse text or figures from Qiu 2024; it is cited once, in the Introduction.
- Citations use pandoc keys ([@key]) from references.bib; every DOI there was checked
  against Crossref on 2026-11-29.
-->

# Abstract

*To be written last (step 3).*

# Introduction

Breast cancer caused an estimated 764 000 deaths among women worldwide in 2023, and
the number of deaths is forecast to rise to about 1·37 million by 2050 as populations
grow and age [@gbd2023breast]. In 2021 WHO launched the Global Breast Cancer Initiative
(GBCI), which asks countries to reduce age-standardised breast-cancer mortality by 2·5%
per year, enough to avert an estimated 2·5 million deaths between 2020 and 2040
[@anderson2021]. A fixed annual rate gives each country a concrete path: from a 2020
baseline, the rate should fall to 77·6% of baseline by 2030 and to 60·3% by 2040.

Whether countries are on that path has so far been judged mostly from past trends.
Kim and colleagues used WHO Mortality Database series to show that breast-cancer
mortality fell in most of 46 very-high-HDI countries in the past decade, but that only a
few achieved reductions of 2·5% per year or more [@kim2025] [CHECK the counts against
the full text]. Girardi and colleagues estimated breast-cancer survival for 2017–21 in
194 countries as a GBCI baseline, with forward hold-out validation of the survival model
[@girardi2026]. Past trends describe where countries have been, not where they will be.
Judging a 2030 or 2040 target requires a forecast, and a forecast is only as useful as its
demonstrated accuracy and the honesty of its uncertainty.

Several studies have projected breast-cancer mortality forward. The GBD 2023 analysis
forecast mortality for 204 countries to 2050 and concluded that many countries will fall
short of the GBCI target without further intervention [@gbd2023breast]. Its forecasts come
from a single framework: the GBD 2021 forecasts, driven by socio-demographic development
and risk-factor exposures and rescaled to match 2023 estimates [@gbd2023cancer]. That
framework was validated with a 10-year hold-out, pooled across locations and reported
for broad cause groups [@vollset2024], and the target is assessed in a single sentence
without a country-level judgement. Torres-Román and colleagues projected mortality to 2030
for 17 Latin American countries [@torresroman2023], and Rauniyar and colleagues projected
42 low- and middle-income countries to 2050 with a recurrent neural network validated on
a random split of the data [@rauniyar2023]. An earlier analysis by the present author
fitted regression models to WHO breast-cancer death rates and extrapolated them beyond 2020
without out-of-sample evaluation [@qiu2024]. None of these studies compares forecasting
methods by their out-of-sample accuracy on country series, and none reports, country by
country, how likely the GBCI target is.

Forecasting research offers clear guidance here. Methods should be compared on data they
did not see, ideally over several forecast origins [@tashman2000]. Simple methods and
combinations of methods are hard to beat [@makridakis2020m4]. Models trained across many
series (global models) can outperform per-series models, but they pool behaviour across
series that may differ [@monteromanso2021]. Interval forecasts need the same scrutiny as
point forecasts, because a probability of meeting a target is only as reliable as the
predictive distribution behind it.

We therefore asked two questions. First, which forecasting method is most accurate and
best calibrated for national female breast-cancer mortality, judged by a calendar-aligned
rolling-origin backtest? We compared nine methods, from a linear trend to global machine
learning models, and selected one with a rule fixed before any projection was run.
Second, using that method, what is each country's probability of reaching the GBCI path
in 2030 and 2040? We tested how robust the answers are to the choice of model, to data
from 2020 onwards, to gap filling and to the data source, using GBD 2023 and Eurostat
series as validation datasets.

# Methods

## Data

**Main dataset (WHO).** We used national female age-standardised breast-cancer death rates
(per 100,000) from the WHO Mortality Database, as published by Our World in Data
(snapshot of 27 November 2026, 1950–2024). [CHECK: the standard population used for
these rates.] Countries were included if they had an ISO3 code, a contiguous run of at
least 30 years ending at their last observed year, and a last observed year of 2018 or
later. Internal gaps of up to two years were filled by log-linear interpolation before the
run length was measured. Of 117 candidate series, 62 countries qualified; 49 were too
short, 4 ended before 2018 and 2 contained a zero rate. Gap filling imputed 66
country-years in 22 countries. The 62 countries comprise 44 high-income, 17
upper-middle-income and 1 lower-middle-income country (World Bank classification,
snapshot of 27 November 2026); 36 are in Europe and Central Asia and 14 in Latin America
and the Caribbean. Series length ranged from 32 to 75 years (median 60). [who/exclusions,
who/imputations, who/groups]

**Validation datasets.** Two further datasets were analysed with the same pipeline to see
whether the model ranking and the target assessment depend on the data source.

- *GBD:* age-standardised female breast-cancer death rates from the Global Burden of
  Disease Study 2023 (IHME), 1980–2023. Location names were matched to World Bank ISO3
  codes; three territories that are not World Bank economies (Cook Islands, Niue,
  Tokelau) were dropped, leaving 201 countries and territories, all with complete
  44-year series. GBD estimates are modelled, not raw registration data, and cover
  countries without vital registration. [gbd/clean_long]
- *Eurostat:* age-standardised (2013 European Standard Population) female death rates
  for ICD-10 C50 from table `hlth_cd_asdr2`, 2011–2023, 33 countries after excluding 3
  with fewer than 12 years. Nineteen country-year values carry the flag "definition
  differs" and were used as published. These series are too short for a 2040 projection
  and were used only for short-horizon validation. [eurostat/exclusions]

All raw files are pinned by date and SHA-256 checksum, and every pipeline stage records
the code commit, checksums and package versions (`manifest.json`).

## Forecasting models

All models were fitted to the natural logarithm of the rate; forecasts and intervals were
transformed back to the rate scale for scoring. Nine candidates were compared:

1. *Linear trend (`linear`).* Per-country ordinary least squares of log rate on year, with
   Student-t prediction intervals. This reconstructs the method of the author's earlier
   projection (see Introduction); the fitting window of that analysis is not recorded,
   so the full available history is used.
2. *Random walk (`naive`)* and *random walk with drift (`drift`).*
3. *Exponential smoothing (`ets`)* and *ARIMA (`arima`)*, with automatic order selection
   per country (statsforecast AutoETS and AutoARIMA [@hyndman2002ets; @hyndman2008auto], annual data,
   no seasonality).
4. *Global gradient boosting (`lgbm_id`, `lgbm_noid`).* One LightGBM [@ke2017] model trained across
   all countries on lags 1–5 of the first-differenced log rate and forecasting
   recursively, with and without a categorical country identifier (200 trees, learning
   rate 0.05, 15 leaves, at least 10 observations per leaf).
5. *Global multilayer perceptron (`mlp`).* One network across all countries (two hidden
   layers of 32 ReLU units, Adam, 200 full-batch epochs) mapping the last 5 first
   differences to the next 10 (direct strategy), applied repeatedly for horizons beyond
   10 years.
6. *Ensemble (`ensemble`).* The equal-weight mean of the point forecasts and interval
   bounds of drift, ETS, ARIMA and LightGBM with country identifier.

Statistical models used their own parametric prediction intervals. For the two global
models, intervals came from pooled split-conformal prediction [@lei2018]: the last
min(h, 10) years of every series were held out, the model was refitted on the remaining
data, and the per-step absolute errors on the held-out years were pooled across countries
to give finite-sample 80% and 95% quantiles. Because every series loses the same number
of final years, no calendar year held out for one country is used to fit another.
Beyond 10 steps the 10-step quantile was scaled by √(k/10).

A SARIMA+LSTM hybrid (AutoARIMA plus a per-country LSTM forecasting the ARIMA residuals;
lookback 5, 32 hidden units, early stopping on a chronological 80/20 split) was also
backtested. It produces no prediction intervals, so it could not be scored on coverage
or used for the probability assessment, and it was never a selection candidate.

## Backtest design

Models were compared in a calendar-aligned rolling-origin backtest [@tashman2000]. For the WHO data the
forecast origins were 2004, 2006, 2008, 2010 and 2012, with horizons of 1–10 years. At each
origin a country entered the fold if it had at least 20 training years ending at the
origin and observations for all 10 test years, and none of its training values had been
interpolated from a year after the origin. Interpolated test years were not scored. All
models were scored on exactly the same country–origin–horizon cells. This gave 278
country–origin pairs, of which 274 had an observed value at h = 10. [who/T1]

A supplementary long-horizon backtest (origins 1998, 2001 and 2004; h = 15) used the 37
countries with at least 50 years of data (107 country–origin pairs), because the
projections extend further than the 10-year main backtest. [who/T5]

For GBD the origins were 2009–2013 (h = 1–10; 1,005 country–origin pairs). For Eurostat
they were 2018–2020 (h = 1–3; 99 pairs), with at least 8 training years, LightGBM lags
1–2 instead of 1–5, and no hybrid or MLP, because the series are too short.

## Accuracy measures and tests

On the rate scale we computed mean absolute error, root mean squared error, symmetric
mean absolute percentage error, the mean absolute scaled error (MASE [@hyndman2006mase]; absolute error
divided by the mean absolute first difference of the country's training series up to the
origin) and the empirical coverage of the 80% and 95% intervals.

Pairs of models were compared with a country-level Diebold–Mariano-type test
[@diebold1995; @harvey1997]. For each
country the loss difference (squared or absolute error) was averaged over origins, and a
one-sample t-test was applied to the country means. p values were Holm-adjusted [@holm1979] across all
comparisons at the same horizon and loss; a Wilcoxon signed-rank test on the same
differences was a secondary check. Countries share calendar years, so these tests treat
correlated units as independent and may be anti-conservative.

## Model selection rule

The rule was fixed in the code repository (commit 0ef95d5) before any projection was run:

1. Take the lowest mean MASE at h = 10 (h = 3 for Eurostat).
2. Among candidates within 5% of that MASE, select the one whose 95% interval coverage is
   closest to 0.95.
3. Repeat after removing the selected model to obtain the second-best model, used as a
   sensitivity analysis.

## GBCI target assessment

The GBCI target is a 2.5% annual reduction in age-standardised breast-cancer mortality. With
2020 as the baseline, a country is on track if its rate in year *t* is at or below
baseline × 0.975^(t − 2020): 77.6% of baseline in 2030 and 60.3% in 2040. The baseline is
the selected model's 2020 point forecast from each country's data up to 2019. We use it
instead of the observed 2020 value because a single year is noisy and may be affected by
COVID-19. The model was then fitted on all available data and each country was projected
from its last observed year to 2040 (up to 22 years ahead). The on-track probability is
the predictive probability that the 2030 or 2040 log rate lies below the log target,
assuming a Gaussian predictive distribution on the log scale with σ = (log upper −
log lower 95% bound)/(2 × 1.96). A country was called on track if this probability was at
least 0.5.

**Sensitivity analyses** (no re-selection): (a) the second-best model; (b) `pre2020`,
fitting and projecting from data up to 2019 only; (c) `covid_interp`, replacing 2020 and
2021 by log-linear interpolation between observed 2019 and 2022 values; (d) `nofill`,
reloading the data without gap filling (49 countries qualify). Agreement with the main
analysis is reported as the share of countries with the same call, Cohen's kappa
[@cohen1960] and the
Pearson correlation of probabilities.

## Cross-dataset validation

Model ranks by MASE (at each dataset's selection horizon; ties averaged) were compared
between datasets with Spearman's rho. For the 62 countries in both WHO and GBD, the 2040
on-track probabilities from each dataset's own selected model were compared with Pearson's
r, Cohen's kappa and the share of identical calls.

*Post hoc analysis.* After seeing the results, we added an analysis that was not part of
the pre-specified plan. The two datasets' selected models differ, so the WHO–GBD
comparison mixes data source and model. Each selected model was therefore applied to
both datasets, with both restricted to the 62 shared countries (the global models were
also trained on those 62 only), so that within a model only the data source differs.

## Software and reproducibility

Python 3.11 with pandas, statsforecast 2.1.1, mlforecast 1.1.0, LightGBM 4.7.0 and PyTorch
2.15.0; random seed 42. The full pipeline, tests and pinned data snapshots (except the GBD
file, which IHME terms do not allow us to redistribute) are available at
https://github.com/maxwellqiu/gbci-forecast and archived at Zenodo,
doi:10.5281/zenodo.24658676 [CHECK: DOI reserved, not yet published; make the repo public
and publish the v1.0-preprint archive before submission]. The WHO pipeline runs in about 70 seconds on a laptop CPU.

# Results

## Forecast accuracy (WHO)

Table 1 shows accuracy by horizon. At h = 10 ETS had the lowest MASE (2.62), followed by
the ensemble (2.74), ARIMA (2.83), the random walk (3.14), the MLP (3.17), LightGBM
without (3.28) and with (3.39) the country identifier, drift (4.06) and the linear trend
(7.97). The hybrid scored 2.63 on the same cells. The linear trend was the least accurate
model at every horizon, and its 95% intervals covered only 35.4% of outcomes at h = 10.
Interval coverage separated the leading models more clearly than accuracy did: at h = 10
the ensemble's 95% intervals covered 98.2% of outcomes, against 82.1% for ETS and 84.7%
for ARIMA. [who/T1, who/T4; Figures 2 and 3]

**Table 1.** MASE and 95% interval coverage, WHO backtest (62 countries; 274 cells at h = 10).

| Model | MASE h=1 | MASE h=5 | MASE h=10 | Cov95 h=1 | Cov95 h=5 | Cov95 h=10 |
|---|---|---|---|---|---|---|
| ETS | 0.91 | 1.65 | 2.62 | 0.94 | 0.90 | 0.82 |
| Ensemble | 0.91 | 1.64 | 2.74 | 0.98 | 0.99 | 0.98 |
| ARIMA | 0.95 | 1.66 | 2.83 | 0.94 | 0.92 | 0.85 |
| Random walk | 0.98 | 1.88 | 3.14 | 0.96 | 0.94 | 0.88 |
| MLP | 1.18 | 2.20 | 3.17 | 1.00 | 1.00 | 1.00 |
| LightGBM, no ID | 0.94 | 1.91 | 3.28 | 0.99 | 1.00 | 1.00 |
| LightGBM, ID | 0.94 | 1.96 | 3.39 | 0.98 | 1.00 | 0.99 |
| Drift | 1.01 | 2.12 | 4.06 | 0.95 | 0.93 | 0.90 |
| Linear trend | 4.43 | 5.91 | 7.97 | 0.63 | 0.48 | 0.35 |
| *Hybrid (not a candidate)* | | | 2.63 | – | – | – |

Under the selection rule, the 5% window at h = 10 (MASE ≤ 2.754) contained ETS and the
ensemble; ARIMA missed it by 0.072. The ensemble was selected for its coverage, and ETS
was second.

The differences among the leading models were not statistically significant (Table 2). On
squared error at h = 10, none of ETS, ARIMA, the random walk, either LightGBM, the MLP or
the hybrid differed from the ensemble (t-test p = 0.12–0.97, all Holm-adjusted p ≥ 0.82);
drift (Holm p = 0.0014) and the linear trend (Holm p = 2 × 10⁻⁶) were worse. The secondary
Wilcoxon test rejected equality for the random walk, ARIMA, both LightGBMs and the MLP
(p = 0.003–0.03), but not for ETS (p = 0.81) or the hybrid (p = 0.45). The ensemble was
therefore chosen for calibration, not for accuracy. [who/T2]

**Table 2.** Country-level DM-type test against the ensemble, WHO, h = 10, squared error
(62 countries). Negative mean difference: the model is more accurate than the ensemble.

| Model | Mean loss difference | p (t-test) | p (Holm) | p (Wilcoxon) |
|---|---|---|---|---|
| ETS | −0.63 | 0.44 | 1 | 0.81 |
| Random walk | −0.48 | 0.82 | 1 | 0.032 |
| MLP | −0.14 | 0.96 | 1 | 0.0027 |
| LightGBM, no ID | 0.07 | 0.97 | 1 | 0.017 |
| Hybrid | 0.22 | 0.84 | 1 | 0.45 |
| LightGBM, ID | 1.2 | 0.12 | 0.82 | 0.020 |
| ARIMA | 1.6 | 0.23 | 1 | 0.018 |
| Drift | 8.1 | 9.0 × 10⁻⁵ | 0.0014 | 1.7 × 10⁻⁸ |
| Linear trend | 32 | 1.2 × 10⁻⁷ | 2.0 × 10⁻⁶ | 4.1 × 10⁻¹⁰ |

In the 15-year supplementary backtest (37 countries, 107 pairs), the ensemble's 95%
coverage at h = 15 was 94.4% (MASE 5.28). ETS had a similar MASE (5.25) but its coverage
fell to 59.8%. LightGBM (98.1–99.1%) and the MLP (99.1%) stayed conservative. [who/T5]

## Which countries are on track (WHO)

Projected with the ensemble, 5 of the 62 countries had an on-track probability of at
least 0.5 for 2030 (Kazakhstan 0.87, Switzerland 0.76, Georgia 0.59, Israel 0.59, Armenia
0.54) and 2 for 2040 (Kazakhstan 0.79, Switzerland 0.60). The median probability was 0.17
for 2030 and 0.11 for 2040. The median projected 2030 rate was 0.91 times the 2020
baseline (interquartile range 0.85–1.00), against a target of 0.776. Median 2040
probabilities were 0.14 in high-income and 0.04 in upper-middle-income countries.
[who/T3_assessment_main, who/groups; Figures 4 and 5]

**Table 3.** Number of countries on track and agreement with the main analysis, WHO.

| Analysis | On track 2030 | On track 2040 | Same call 2030 / 2040 | Kappa 2030 / 2040 |
|---|---|---|---|---|
| Main (ensemble) | 5 | 2 | – | – |
| Second-best model (ETS) | 7 | 7 | 97% / 92% | 0.82 / 0.42 |
| Data up to 2019 only | 0 | 0 | 92% / 97% | 0.00 / 0.00 |
| 2020–21 interpolated | 4 | 2 | 98% / 100% | 0.88 / 1.00 |
| No gap filling (48 shared countries) | 3 | 2 | 100% / 100% | 1.00 / 1.00 |

The on-track calls were fragile (Table 3, Figure 6). The high agreement percentages mostly
reflect the many countries that are off track in every analysis. With data up to 2019
only, no country was on track in either year, so every on-track call in the main analysis
depends on data from 2020 onwards. With ETS, Belgium and Denmark joined in 2030, and
Armenia, Belgium, Denmark, Israel and Latvia in 2040. Interpolating 2020–21 removed only
Georgia in 2030. Armenia and Georgia enter the analysis only because of gap filling;
without it their contiguous runs are shorter than 30 years. [who/T3b]

## Validation on GBD and Eurostat

**GBD.** On 201 countries and territories the three leading models were within 1% of each
other at h = 10: LightGBM with identifier (MASE 8.14), the ensemble (8.18) and LightGBM
without identifier (8.21). These were followed by ETS (8.43), the MLP (8.91), drift
(8.92), ARIMA (9.30), the random walk (10.55) and the linear trend (12.48); the hybrid
scored 9.23. MASE values are about three times those on WHO data because the GBD series
are smoothed model estimates, so the naive one-step error that scales MASE is small;
absolute MASE values should not be compared across datasets. LightGBM without identifier
was selected (95% coverage 93.9%, against 97.2% with identifier and 86.7% for the
ensemble). The per-country statistical models undercovered badly (95% coverage 55–75%).
The selected model could not be distinguished from LightGBM with identifier (p = 0.93),
the ensemble (p = 0.85) or ETS (p = 0.09, Holm 0.62). [gbd/T1, gbd/T2, gbd/T4]

With this model only Armenia was on track for 2030 (p = 0.65), and no country for 2040;
the median probabilities were 0.001 and 0.005. [gbd/T3_assessment_main, gbd/T3b]

**Eurostat.** On 33 countries at h = 3, LightGBM had the lowest MASE (1.48, 95% coverage
0.98), ahead of the ensemble (1.56), the random walk and drift (1.86), the linear trend
(1.89), ETS (1.89) and ARIMA (1.95). The two LightGBM variants gave identical forecasts:
with so few training rows the trees never split on the country identifier. [eurostat/T1]

**Agreement between datasets.** Model rankings agreed weakly between WHO and GBD
(Spearman ρ = 0.25, 9 models) and between GBD and Eurostat (ρ = 0.65, 8 models), and not
at all between WHO and Eurostat (ρ = −0.23, 8 models; all Eurostat test windows fall in
2019–2023). With 8–9 models these correlations are imprecise. [cross/T6, cross/T6b]

For the 62 countries in both WHO and GBD, the 2040 on-track probabilities from each
dataset's selected model correlated weakly (r = 0.19). Sixty of the 62 countries received
the same call. However, Switzerland and Kazakhstan, the two WHO on-track countries, were
off track with GBD, and GBD had no on-track country, so kappa was 0. [cross/T7; Figure 7]

**Post hoc, same model on both datasets.** Holding the model fixed raised the correlation
but did not reconcile the calls (Table 4). With the ensemble, Switzerland and Kazakhstan
were on track with WHO data and Armenia with GBD data, with no country in common
(kappa −0.02). With LightGBM trained on the 62 shared countries, the median projected
2040 rate was 0.89 (WHO) and 0.88 (GBD) times baseline. When LightGBM was trained on all
201 GBD countries, as in the main GBD analysis, its median projection for the same 62
countries was 1.06 times baseline. Pooling with countries whose rates are rising
therefore flattened the projections of countries whose rates are falling.
[cross/T7b_same_model, gbd/T3_assessment_main]

**Table 4.** WHO versus GBD 2040 assessment with the model held fixed (post hoc; 62 shared
countries).

| Model | r | On track WHO / GBD | Kappa | Median 2040 rate / baseline, WHO / GBD |
|---|---|---|---|---|
| Ensemble | 0.44 | 2 / 1 | −0.02 | 0.87 / 0.91 |
| LightGBM, no ID | 0.31 | 0 / 0 | 1.00 | 0.89 / 0.88 |

# Discussion

## Principal findings

In a rolling-origin backtest on 62 countries, a linear trend in the log rate, the method
behind several earlier projections including our own, was the least accurate of nine
methods at every horizon, and its 95% intervals covered only about a third of outcomes ten
years ahead. The leading methods (ETS, the equal-weight ensemble, ARIMA and the
SARIMA+LSTM hybrid) could not be separated on accuracy. What separated them was the
calibration of their intervals: ETS and ARIMA intervals were too narrow at ten years,
while the ensemble's covered 98% of outcomes at ten years and 94% at fifteen. Because the
on-track probability is computed from the predictive distribution, calibration is the
property that matters for this purpose, and the pre-specified rule selected the ensemble
for it.

With the ensemble, few countries are on the GBCI path: 5 of 62 for 2030 and 2 for 2040.
The median country has a probability of about one in nine of reaching the 2040 target, and
its projected 2030 rate is about 91% of its 2020 baseline against a target of 77·6%. This
aggregate conclusion held in every sensitivity analysis and in the GBD validation.
The identity of the on-track countries did not. The calls changed with the second-best
model, disappeared when data from 2020 onwards were excluded, depended on gap filling for
two countries, and differed between WHO and GBD data even when the model was held fixed.

## Comparison with other studies

Our conclusion that most countries are off track agrees with the GBD 2023 analysis
[@gbd2023breast] and with the trend analysis of Kim and colleagues [@kim2025]. It differs
in what it can support. GBD reports a single forecast per country from one framework,
whose validation is pooled across locations and cause groups [@vollset2024]; we compare
methods country by country and attach a calibrated probability to each country's call.
Our results also show why the two sources can disagree on individual countries even with
the same model: the WHO series are registration data, while GBD series are smoothed model
estimates, on which per-country statistical models produced intervals that were much too
narrow.

## Pooling and the choice of model

On GBD data the selected model was a LightGBM trained across all 201 countries. Trained on
the full set, it projected the 62 WHO countries to roughly flat rates; trained on those 62
alone, it projected declines similar to the ensemble's. Global models learn a shared
pattern of change, so their projections for countries with falling rates are pulled
towards the average pattern of the pool, which in GBD includes many countries with rising
rates. This is a known trade-off between local and global forecasting
[@monteromanso2021], but its consequence here is substantive: the same method can call a
country on or off track depending on which other countries it was trained with. Studies
that use pooled models for GBCI monitoring should report the pool.

## Implications for GBCI monitoring

Three practical points follow. First, linear extrapolation of the log rate should not be
used to judge progress towards the target: in our backtest it was both the least accurate
and the most overconfident method. Second, a target assessment should report
probabilities with calibrated uncertainty rather than a single projected rate, and
country lists should be presented with their sensitivity to model and data choices.
Third, the years from 2020 onwards carry much of the signal for the countries that appear
on track; their status should be re-assessed as further post-pandemic data are released.

## Future work

Age-specific forecasts would separate the effects of screening, treatment and cohort
changes and allow the baseline to be modelled with its uncertainty. A hierarchical model
that shares information across similar countries, rather than across all countries, could
keep the benefits of pooling while limiting the pull towards an unrepresentative average.
Extending the WHO analysis to countries with shorter registration series, as the GBCI
target applies to all countries, would require methods that combine registration data
with modelled estimates.

# Limitations

This study has several limitations. First, we modelled all-age age-standardised rates.
Without age-specific data we cannot separate period effects from cohort effects or from
changes in the age structure inside the standardised rate. Second, on-track probabilities
assume a Gaussian predictive distribution on the log scale whose width is taken from the
95% interval. This is an approximation: for the ensemble, the bounds are averages of its
members' bounds, not quantiles of a combined distribution. Third, the 2020 baseline is a
model prediction treated as fixed; its uncertainty is not propagated, so the probabilities
are somewhat too confident. Fourth, the projections extend up to 22 years ahead, beyond the
10-year main backtest and the 15-year supplementary one. For the global models, intervals
beyond ten steps were extended by a √h rule that the backtest does not test. Fifth,
inclusion required 30 years of registration data, so the WHO results describe 62 mostly
high-income and upper-middle-income countries; the low-income countries where GBD
estimates the highest mortality are represented only in the GBD validation. Sixth, the
Diebold–Mariano-type tests treat countries as independent, although countries share
calendar years; the reported p values may therefore be too small. Seventh, gap filling
created two of the five 2030 on-track countries, and every on-track call depended on
data from 2020 onwards, a period affected by COVID-19. Finally, the same-model comparison
of WHO and GBD (Table 4) was added after the results were seen and should be read as
exploratory.

# Figures

- Figure 1. Observed trajectories, sample countries (`outputs/who/figures/F1_trajectories.png`).
- Figure 2. MASE by horizon, WHO backtest (`outputs/who/figures/F2_mase_by_h.png`).
- Figure 3. Interval coverage by horizon (`outputs/who/figures/F3_coverage.png`).
- Figure 4. 2040 on-track probability by region and income group (`outputs/who/figures/F4_prob_by_group.png`).
- Figure 5. Fan charts, six countries, 80% and 95% bands (`outputs/who/figures/F5_fan_charts.png`).
- Figure 6. Sensitivity of on-track probabilities (`outputs/who/figures/F6_sensitivity.png`).
- Figure 7. WHO versus GBD 2040 on-track probability (`outputs/cross/F7_who_vs_gbd_p.png`).

# References

<!-- generated by pandoc --citeproc from references.bib -->
