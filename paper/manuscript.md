---
title: "Probabilistic forecasts of national progress towards the WHO Global Breast Cancer Initiative mortality target: a hierarchical Bayesian model with backtested validation"
short-title: "Forecasting progress towards the GBCI mortality target"
author: "Wenyang Qiu"
status: "DRAFT for PLOS ONE. Pre-specified analysis plus the proposed Bayesian model (takeover passed on WHO)."
bibliography: references.bib
csl: plos.csl
---

<!--
Drafting rules:
- Every number below comes from outputs/ at the commit recorded in each manifest.json.
  The source table is given in brackets after each paragraph, e.g. [who/T1]. Settings of the
  proposed model come from src/gbci/config.py and src/gbci/models/bayes.py at the git tag
  bayes-frozen; development-run numbers come from docs/bayes-dev-log.md.
- [CHECK] marks a fact the author must confirm before submission. Remove the bracketed
  source notes and this comment before submission.
- Do not reuse text or figures from Qiu 2024; it is cited once, in the Introduction.
- Citations use pandoc keys ([@key]) from references.bib, rendered in PLOS (Vancouver) style
  by plos.csl; every DOI there was checked against Crossref (arXiv: DataCite).
- Title chosen by the author on 2026-11-30; the short title (PLOS running head) is under 70 characters.
- Figure numbers follow the order of first citation (PLOS rule), not the pipeline file names;
  each caption has the source file in a comment.
-->

Wenyang Qiu^1^\*

^1^ Smith School of Business, Queen's University, Kingston, ON, Canada

\* Corresponding author: maxwell.qiu@queensu.ca

ORCID: https://orcid.org/0009-0002-5654-5862

# Abstract

Progress towards the WHO Global Breast Cancer Initiative (GBCI) target, a 2.5% annual
reduction in age-standardised breast-cancer mortality from 2020, is usually judged from
past trends. We compared forecasting methods for national female breast-cancer
mortality in a rolling-origin backtest on 62 countries with long WHO Mortality Database
series and estimated each country's probability of being on track in 2030 and 2040. A
selection rule fixed in advance chose an equal-weight ensemble for its interval
calibration; it was not more accurate than exponential smoothing or ARIMA. After this
analysis we proposed a hierarchical Bayesian damped local linear trend model, tuned it on
two development origins only, and fixed a rule under which it would replace the ensemble.
On the three test origins it had a lower 10-year mean absolute scaled error (1.85 against
2.48), 95% interval coverage closer to nominal (0.945 against 0.975) and a slightly lower
Brier score in a retrospective check of the target (0.112 against 0.114), so it became the
main model. The decision did not hold without the 2008 origin, one test fit did not
converge, and no model's Brier score beat a constant "not on track" forecast (0.109). With
the proposed model, 6 of 62 countries had a probability of at least 0.5 of being on track
in 2030 and 4 in 2040 (median probabilities 0.11 and 0.06). The main fit missed the
convergence target; a refit with longer chains changed one call. The calls also
changed with the model, with the exclusion of data from 2020 onwards and with the data
source (GBD 2023). The median country needs a 2.7% annual decline from its latest year
to reach the 2040 target, against a median recent decline of 1.3%. Most countries are
off track; which ones are on track cannot be determined reliably from these data.

# Introduction

Breast cancer caused an estimated 764,000 deaths among women worldwide in 2023, and the
number of deaths is forecast to rise to about 1.37 million by 2050 as populations grow and
age [@gbd2023breast]. In 2021 WHO launched the Global Breast Cancer Initiative (GBCI),
which asks countries to reduce age-standardised breast-cancer mortality by 2.5% per year,
enough to avert an estimated 2.5 million deaths between 2020 and 2040 [@anderson2021]. A
fixed annual rate gives each country a concrete path: from a 2020 baseline, the rate
should fall to 77.6% of baseline by 2030 and to 60.3% by 2040.

Whether countries are on that path has so far been judged mostly from past trends.
Kim and colleagues analysed 10-year breast-cancer mortality trends in 46 countries from
the WHO mortality database: mortality fell in 29 countries with a very high Human
Development Index, and seven (for example, Belgium and Denmark) were meeting the GBCI
goal of a decrease of at least 2.5% per year [@kim2025]. Girardi and colleagues estimated breast-cancer survival for 2017–21 in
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

The study had two stages. In the first, pre-specified stage we asked which forecasting
method is most accurate and best calibrated for national female breast-cancer mortality,
judged by a calendar-aligned rolling-origin backtest. We compared nine methods, from a
linear trend to global machine learning models, and selected one with a rule fixed before
any projection was run. Using that method we estimated each country's probability of
reaching the GBCI path in 2030 and 2040, and we tested how robust the answers are to the
choice of model, to data from 2020 onwards, to gap filling and to the data source, using
GBD 2023 and Eurostat series as validation datasets.

The first stage showed two weaknesses of the available methods for this purpose. The
on-track probabilities rested on a Gaussian approximation built from interval widths, with
the 2020 baseline treated as known; and a global model trained on many countries pulled
the projections of countries with falling rates towards those with rising rates. In the
second stage, after the pre-specified analysis was complete, we therefore proposed a
hierarchical Bayesian trend model designed for the target assessment. It was tuned on two
early forecast origins only, frozen, and then compared with the pre-specified selection on
later origins under a rule, fixed before that comparison, that decided whether it would
replace the pre-specified selection as the main model. We also added a retrospective
check, applied to every model, of whether on-track probabilities made in the past matched
what happened ten years later.

# Materials and methods

## Data

**Main dataset (WHO).** We used national female age-standardised breast-cancer death rates
(per 100,000) from the WHO Mortality Database, as published by Our World in Data
(snapshot of 27 November 2026, 1950–2024). The WHO Mortality Database age-standardises
these rates to the WHO World Standard Population for 2000–2025 [@ahmad2001]; WHO has
announced a revised 2026 standard population for future calculations [@who2026stdpop].
Countries were included if they had an ISO3 code, a contiguous run of at
least 30 years ending at their last observed year, and a last observed year of 2018 or
later. Internal gaps of up to two years were filled by log-linear interpolation before the
run length was measured. Of 117 candidate series, 62 countries qualified; 49 were too
short, 4 ended before 2018 and 2 contained a zero rate. Gap filling imputed 66
country-years in 22 countries. The 62 countries comprise 44 high-income, 17
upper-middle-income and 1 lower-middle-income country (World Bank classification,
snapshot of 27 November 2026); 36 are in Europe and Central Asia and 14 in Latin America
and the Caribbean. Series length ranged from 32 to 75 years (median 60) (Fig 1).
[who/exclusions, who/imputations, who/groups]

**Fig 1. Observed female breast-cancer mortality in sample WHO countries.** Age-standardised
death rate per 100,000, with the main model's median projection.
<!-- outputs/who/figures/F1_trajectories.png -->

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

**Ethics statement.** The study used only publicly available, aggregated national
statistics with no individual-level data, so ethics approval and consent were not required.

## Pre-specified forecasting models

All models were fitted to the natural logarithm of the rate; forecasts and intervals were
transformed back to the rate scale for scoring. Nine candidates were compared:

1. *Linear trend (`linear`).* Per-country ordinary least squares of log rate on year, with
   Student-t prediction intervals. This reconstructs the method of the author's earlier
   projection (see Introduction); the fitting window of that analysis is not recorded,
   so the full available history is used.
2. *Random walk (`naive`)* and *random walk with drift (`drift`).*
3. *Exponential smoothing (`ets`)* and *ARIMA (`arima`)*, with automatic order selection
   per country (statsforecast AutoETS and AutoARIMA [@hyndman2002ets; @hyndman2008auto],
   annual data, no seasonality).
4. *Global gradient boosting (`lgbm_id`, `lgbm_noid`).* One LightGBM [@ke2017] model
   trained across all countries on lags 1–5 of the first-differenced log rate and
   forecasting recursively, with and without a categorical country identifier (200 trees,
   learning rate 0.05, 15 leaves, at least 10 observations per leaf).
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

Models were compared in a calendar-aligned rolling-origin backtest [@tashman2000]. For the
WHO data the forecast origins were 2004, 2006, 2008, 2010 and 2012, with horizons of 1–10
years. At each origin a country entered the fold if it had at least 20 training years
ending at the origin and observations for all 10 test years, and none of its training
values had been interpolated from a year after the origin. Interpolated test years were
not scored. All models were scored on exactly the same country–origin–horizon cells. This
gave 278 country–origin pairs, of which 274 had an observed value at h = 10. [who/T1]

A supplementary long-horizon backtest (origins 1998, 2001 and 2004; h = 15) used the 37
countries with at least 50 years of data (107 country–origin pairs), because the
projections extend further than the 10-year main backtest. [who/T5]

For GBD the origins were 2009–2013 (h = 1–10; 1,005 country–origin pairs). For Eurostat
they were 2018–2020 (h = 1–3; 99 pairs), with at least 8 training years, LightGBM lags
1–2 instead of 1–5, and no hybrid or MLP, because the series are too short.

## Accuracy measures and tests

On the rate scale we computed mean absolute error, root mean squared error, symmetric
mean absolute percentage error, the mean absolute scaled error (MASE [@hyndman2006mase];
absolute error divided by the mean absolute first difference of the country's training
series up to the origin) and the empirical coverage of the 80% and 95% intervals.

Pairs of models were compared with a country-level Diebold–Mariano-type test
[@diebold1995; @harvey1997]. For each country the loss difference (squared or absolute
error) was averaged over origins, and a one-sample t-test was applied to the country
means. p values were Holm-adjusted [@holm1979] across all comparisons at the same horizon
and loss; a Wilcoxon signed-rank test on the same differences was a secondary check.
Countries share calendar years, so these tests treat correlated units as independent and
may be anti-conservative.

## Model selection rule

The rule was fixed in the code repository (commit 89179f8) before any projection was run.
We use "pre-specified" for decisions recorded in this way: the analysis plan, this rule and
the takeover rule for the proposed model were committed to version control before the
results they govern were computed, and the full commit history is public with the
repository. The plan was not registered on a public registry. The rule:

1. Take the lowest mean MASE at h = 10 (h = 3 for Eurostat).
2. Among candidates within 5% of that MASE, select the one whose 95% interval coverage is
   closest to 0.95.
3. Repeat after removing the selected model to obtain the second-best model, used as a
   sensitivity analysis.

## Proposed model

The proposed model (`bayes`) was added after the pre-specified analysis above had been
completed and its results seen. It is not a selection candidate, it is not part of the
ensemble, and the pre-specified selection was left unchanged. Its purpose is to address
the two weaknesses described in the Introduction: it shares information between countries
only partially, through long-run slopes pooled within regions (and regions towards a global
mean) and through noise-scale distributions common to all countries, and it gives on-track probabilities directly from posterior draws,
including the uncertainty of the 2020 baseline.

**Structure.** For country *c* and year *t*, with log rate $y_{c,t}$, the model is a damped
local linear trend [@gardner1985; @durbin2012]:

$$y_{c,t} = \mu_{c,t} + \varepsilon_{c,t}, \qquad \varepsilon_{c,t} \sim N(0, \sigma^2_{\mathrm{obs},c}),$$

$$\mu_{c,t} = \mu_{c,t-1} + \delta_{c,t-1} + \eta_{c,t}, \qquad \eta_{c,t} \sim N(0, \sigma^2_{\mathrm{level},c}),$$

$$\delta_{c,t} = \beta_c + \phi\,(\delta_{c,t-1} - \beta_c) + \zeta_{c,t}, \qquad \zeta_{c,t} \sim N(0, \sigma^2_{\mathrm{slope},c}).$$

The slope $\delta$ is damped towards the country's own long-run slope $\beta_c$, not towards
zero; damping towards zero would flatten every long-range projection and bias the
assessment towards "not on track". The long-run slopes are partially pooled within World
Bank regions, and regions towards a global mean: $\beta_c \sim N(m_{r(c)}, \tau_\beta^2)$,
$m_r \sim N(m_{\mathrm{global}}, \tau_{\mathrm{region}}^2)$. The logarithms of the three
noise scales of each country are drawn from normal distributions whose location and scale
are shared by all countries. The damping factor $\phi \in (0, 1)$ is common to all
countries. Imputed (gap-filled) years are treated as missing values, not as observations.
All countries are fitted jointly.

**Priors.** The priors are weakly informative on the log-rate scale:
$m_{\mathrm{global}} \sim N(-0.01, 0.02^2)$; $\tau_{\mathrm{region}}, \tau_\beta \sim$
half-normal with scale 0.01; $\phi \sim \mathrm{Beta}(8, 2)$; for the log noise scales,
locations $N(\log 0.04, 0.7^2)$ (observation), $N(\log 0.01, 0.7^2)$ (level) and
$N(\log 0.002, 0.7^2)$ (slope), and scales half-normal with scale 0.5 (observation, level)
and 0.25 (slope). The initial state at each country's first observed year has
$\mu \sim N(y_{\mathrm{first}}, 0.1^2)$ and $\delta \sim N(b_0, 0.03^2)$, where $b_0$ is the
least-squares slope of the first five observed values. Country and region effects and the
log noise scales are non-centred.

**Inference.** Given the static parameters the model is linear and Gaussian, so the latent
states were integrated out with a Kalman filter [@durbin2012], and the static parameters
were sampled with the No-U-Turn Sampler [@hoffman2014] in NumPyro [@phan2019]: 4 chains of
1,000 warm-up and 2,000 retained iterations, target acceptance probability 0.95, maximum
tree depth 10, diagonal mass matrix, seed 42, double precision. Latent paths were then drawn
for each posterior draw by forward filtering, backward sampling [@carter1994;
@fruhwirth1994]. Forecasts were simulated forward from each draw's last state, adding
observation noise; the point forecast is the median of the draws and the intervals are
their quantiles. Each country was fitted on its most recent W = 20 years only (the other
models use the full history).

**Convergence target.** A fit met the target if the split R-hat of every parameter, as
computed by NumPyro, was at most 1.01 [@vehtari2021] and there were no divergent
transitions. In addition, a country was flagged as converged if none of its own parameters
($\beta_c$, the three noise scales and its last latent level) had an R-hat above 1.01.
Fits that missed the target were reported as computed; the model was not re-tuned after
the test run.

**Development, freeze and test.** Development used only the WHO origins 2004 and 2006. On
these origins we chose W from {20, 30, all years} by the selection rule above (lowest MASE
at h = 10; within 5%, 95% coverage closest to 0.95) and adjusted only prior scales, the
prior on $\phi$, the parametrisation, run length and sampler settings until both development fits met the
convergence target. The structure was not changed. The only prior that changed from its
initial value was the scale of the slope-noise hyperprior (from 0.5 to 0.25). Every
development run is recorded in S1 File. The code, the settings and the takeover rule below
were then committed and tagged `bayes-frozen` (commit 1e390e5) before any fit on a test
origin, a GBD series or a Eurostat series. The test sets were the WHO origins 2008, 2010
and 2012, all GBD origins and all Eurostat origins.

**Takeover rule.** On the WHO test origins, the proposed model would replace the ensemble
as the main model only if all three of the following held, on exactly the same cells for
both models: (1) mean MASE at h = 10 no higher than 1.05 times the ensemble's; (2) 95%
interval coverage at h = 10 no further from 0.95 than the ensemble's; (3) a Brier score in
the retrospective check (below) no higher than the ensemble's. The takeover was judged on
WHO only. On GBD the pre-specified selection remained the main model, and the proposed
model was reported as an external validation.

## GBCI target assessment

The GBCI target is a 2.5% annual reduction in age-standardised breast-cancer mortality.
With 2020 as the baseline, a country is on track if its rate in year *t* is at or below
baseline × 0.975^(t − 2020): 77.6% of baseline in 2030 and 60.3% in 2040. A country was
called on track if its probability of being on track was at least 0.5.

*Pre-specified models.* The baseline is the model's 2020 point forecast from each
country's data up to 2019. We use it instead of the observed 2020 value because a single
year is noisy and may be affected by COVID-19. The model was then fitted on all available
data and each country was projected from its last observed year to 2040 (up to 22 years
ahead). The on-track probability is the predictive probability that the 2030 or 2040 log
rate lies below the log target, assuming a Gaussian predictive distribution on the log
scale with σ = (log upper − log lower 95% bound)/(2 × 1.96).

*Proposed model.* The model was fitted once on all available data. The baseline is the
smoothed 2020 level $\mu_{c,2020}$, taken draw by draw, and the on-track probability is the
share of draws in which the predicted 2030 or 2040 log rate minus the baseline is at or
below (t − 2020) × log 0.975. Baseline and projection come from the same draws, so the
uncertainty of the baseline is carried into the probability. For countries whose data end
in 2018 or 2019, $\mu_{c,2020}$ is itself a forecast. This baseline differs from that of the
other models: for countries with data for 2020–21 it is informed by those years.

**Sensitivity analyses** (no re-selection): (a) the pre-specified selection (the
ensemble); (b) the pre-specified second-best model; (c) `pre2020`, fitting and projecting
from data up to 2019 only (for the proposed model the baseline is then that fit's forecast
of the 2020 level); (d) `covid_interp`, replacing 2020 and 2021 by log-linear interpolation
between observed 2019 and 2022 values; (e) `nofill`, reloading the data without gap filling
(49 countries qualify). Analyses (c)–(e) used the main model; they were also run with the
pre-specified selection, exactly as in the pre-specified analysis, and compared with its
own main assessment. Agreement with the main
analysis is reported as the share of countries with the same call, Cohen's kappa
[@cohen1960] and the Pearson correlation of probabilities. The main fit of the proposed
model was also repeated with seeds 1 and 2, all other settings frozen; this seed check was
added after the convergence results of the test run were seen.

*Post-freeze analysis.* After seeing that the main fit missed the convergence target, the
author decided to refit it with longer chains (4 chains of 4,000 warm-up and 8,000
retained iterations, every other setting frozen). This refit was not planned before the
test run and does not change the main result or the takeover. For it and for the main fit
we also computed the split R-hat of the baseline level $\mu_{c,2020}$ for each country.

## Retrospective GBCI check

To test whether on-track probabilities are themselves reliable, we applied a version of
the target to the WHO backtest. For each country–origin pair *o*, the baseline *B* was the
mean observed log rate over *o* − 2, *o* − 1 and *o*, and the outcome *A* was the mean over
*o* + 8, *o* + 9 and *o* + 10. The pair was on track if *A* ≤ *B* + 10 log 0.975. All six
years had to be observed, not imputed. The label depends only on the data, so every model
faces the same labels; and *B* is known at the origin. Unlike the main assessment, the
baseline is observed rather than forecast, so that the label does not depend on a model.

Each model's probability of the event was computed from data up to the origin. For the
proposed model it came from the draws of *A*. For the other models we used the Gaussian
approximation of the main assessment, with mean the average of the h = 8, 9 and 10 point
forecasts and σ taken from the h = 10 95% interval (slightly wider than the uncertainty of
a three-year mean, and therefore conservative). The primary measure was the Brier score
[@brier1950], with a 95% interval from a bootstrap over countries (2,000 resamples). We
also report the confusion matrix at p ≥ 0.5, sensitivity and specificity, and a
calibration plot (bins 0–0.1, 0.1–0.2, 0.2–0.3, 0.3–0.5 and 0.5–1). Development and test
origins were reported separately; the takeover used the test origins only. GBD (origins
2009–2013) was checked the same way; Eurostat was not, because its horizon is 3 years.

## Required annual decline

As a descriptive analysis, for each country with last observed year *L* we computed the
current level as the mean observed rate over *L* − 2 to *L* (imputed years excluded), the
target as the main model's 2020 baseline (posterior median for the proposed model) times
0.975^(t − 2020) for t = 2030 and 2040, and the required annual change as
(target/current)^(1/(t − L)) − 1. The recent annual change was the least-squares slope of
the log rate over the last 10 observed years, with a 95% confidence interval, expressed as
a percentage. This was done for WHO (main model) and GBD (main GBD model).

## Cross-dataset validation

Model ranks by MASE (at each dataset's selection horizon; ties averaged) were compared
between datasets with Spearman's rho. For the 62 countries in both WHO and GBD, the 2040
on-track probabilities from each dataset's pre-specified selected model were compared
with Pearson's r, Cohen's kappa and the share of identical calls. This comparison was
specified before the proposed model and was not changed by the takeover.

*Post hoc analysis.* After seeing the results, we added an analysis that was not part of
the pre-specified plan. The two datasets' selected models differ, so the WHO–GBD
comparison mixes data source and model. Each selected model, and later the proposed model,
was therefore applied to both datasets, with both restricted to the 62 shared countries
(the global models were also trained on those 62 only), so that within a model only the
data source differs.

## Software and reproducibility

Python 3.11 with pandas, statsforecast 2.1.1, mlforecast 1.1.0, LightGBM 4.7.0, PyTorch
2.15.0, NumPyro 0.22.0 and JAX 0.10.2; random seed 42. The full pipeline, tests and pinned
data snapshots (except the GBD file, which IHME terms do not allow us to redistribute) are
available at https://github.com/maxwellqiu/gbci-forecast and archived at Zenodo,
doi:10.5281/zenodo.24658676. Without the proposed model the
WHO pipeline runs in about 70 seconds on a laptop CPU; one fit of the proposed model to all
WHO data took about 190 seconds. The pipeline refuses to run the proposed model if its
frozen files differ from the `bayes-frozen` tag, and every non-Bayesian backtest result and
the pre-specified selection were checked to reproduce the run made before the proposed
model was added. Without git metadata (for example, in the archived release) the frozen
files are checked against SHA-256 hashes recorded from the tag. [who/manifest]

## Use of AI tools

The author used Claude (Anthropic), a generative AI assistant, to help write and review the
analysis code and tests and to draft and edit parts of the manuscript text. The author
designed the study, specified the analysis and model-selection rules, checked the code,
tests and outputs, verified every reported number against the archived outputs, and takes
full responsibility for the content of the article.

# Results

## Forecast accuracy of the pre-specified models (WHO)

Table 1 shows accuracy by horizon. At h = 10 ETS had the lowest MASE (2.62), followed by
the ensemble (2.74), ARIMA (2.83), the random walk (3.14), the MLP (3.17), LightGBM
without (3.28) and with (3.39) the country identifier, drift (4.06) and the linear trend
(7.97). The hybrid scored 2.63 on the same cells. The linear trend was the least accurate
model at every horizon, and its 95% intervals covered only 35.4% of outcomes at h = 10.
Interval coverage separated the leading models more clearly than accuracy did: at h = 10
the ensemble's 95% intervals covered 98.2% of outcomes, against 82.1% for ETS and 84.7%
for ARIMA (Figs 2 and 3). [who/T1, who/T4]

**Table 1. MASE and 95% interval coverage of the pre-specified models, WHO backtest, all
origins (62 countries; 274 cells at h = 10).**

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

**Fig 2. MASE by forecast horizon, WHO backtest, pre-specified models.**
<!-- outputs/who/figures/F2_mase_by_h.png -->

**Fig 3. Empirical coverage of the 80% and 95% intervals by horizon, WHO backtest.** The
dotted line marks nominal coverage.
<!-- outputs/who/figures/F3_coverage.png -->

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

**Table 2. Country-level DM-type test against the ensemble, WHO, h = 10, squared error
(62 countries).** Negative mean difference: the model is more accurate than the ensemble.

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

## The proposed model on the WHO test origins

On the development origins the window W = 20 had the lowest MASE at h = 10 (1.8883); W = 30
was within 5% (1.8961) with the same 95% coverage, and the full history was not (2.7258).
The margin over W = 30 (0.4%) is smaller than the Monte Carlo variation between
development runs: across the W = 20 runs, which differed in sampler settings and seeds,
MASE ranged from 1.858 to 1.945. The rule was applied as written. On the development
origins W = 30 had a lower retrospective Brier score than W = 20 (0.0724 against 0.0881);
the window rule does not use the Brier score, and it played no part in the choice
(S1 File).

On the three test origins (163 cells at h = 10), the proposed model had the lowest MASE of
all models (1.85), against 2.36 for ETS and 2.48 for the ensemble, and 95% coverage of
0.945, against 0.877 and 0.975 (Table 3). Over all five origins, which include the two it
was tuned on, its MASE was 1.86 and its 95% coverage 0.964; on the country-level test over
all origins it was more accurate than the ensemble at h = 10 (squared error p = 0.013,
absolute error p = 0.0014; Wilcoxon p = 0.0010 and 0.0030).
[who/T1b_scores_test, who/T1b_scores_with_bayes, who/T2b_dm_bayes]

**Table 3. Accuracy at h = 10 on the WHO test origins 2008, 2010 and 2012 (163 cells, the
cells of the takeover comparison).** This test-origins-only table was added after the
first official run, so that the comparison does not mix in the development origins; it
reports the cells the takeover rule had already compared.

| Model | MASE | 80% coverage | 95% coverage |
|---|---|---|---|
| Proposed (`bayes`) | 1.85 | 0.804 | 0.945 |
| ETS | 2.36 | 0.718 | 0.877 |
| Ensemble | 2.48 | 0.883 | 0.975 |
| MLP | 2.70 | 0.945 | 0.994 |
| ARIMA | 2.77 | 0.761 | 0.865 |
| LightGBM, no ID | 3.01 | 0.914 | 0.994 |
| Random walk | 3.04 | 0.761 | 0.865 |
| LightGBM, ID | 3.09 | 0.926 | 0.988 |
| Drift | 3.79 | 0.748 | 0.933 |
| Linear trend | 7.63 | 0.264 | 0.356 |

**Takeover decision.** All three criteria were met (Table 4, first row): MASE 1.848 against
the ensemble's 2.479 (limit 1.05 × 2.479); 95% coverage 0.945 (distance 0.005 from 0.95)
against 0.975 (distance 0.025); and a retrospective Brier score of 0.1122 against 0.1140
(156 samples). The proposed model therefore became the main WHO model. The ensemble
remains the pre-specified selection and is reported as a sensitivity analysis. The MASE
and coverage margins were large; the Brier margin was 0.0018, with almost completely
overlapping bootstrap intervals (next section). [who/selection.json]

The decision was not robust to the choice of test origins (Table 4, post hoc). Without the
2008 origin, and with the 2010 origin alone, the proposed model undercovered (0.934 and
0.927) by more than the ensemble overcovered (0.962 and 0.964), so the coverage criterion
failed. It had the lower MASE and a lower or equal Brier score in every subset. Leaving out
2012, the origin whose fit did not converge (see Convergence), did not change the decision.
[who/T1b_takeover_by_origin_subset]

**Table 4. Takeover criteria on the WHO test origins.** Only the first row is the decision;
the other rows were computed post hoc.

| Origins | Cells | MASE proposed / ensemble | 95% coverage proposed / ensemble | Brier proposed / ensemble | All three met |
|---|---|---|---|---|---|
| 2008, 2010, 2012 (decision) | 163 | 1.848 / 2.479 | 0.945 / 0.975 | 0.1122 / 0.1140 | yes |
| 2010, 2012 | 106 | 1.698 / 2.277 | 0.934 / 0.962 | 0.1230 / 0.1249 | no (coverage) |
| 2008, 2012 | 108 | 1.762 / 2.519 | 0.954 / 0.981 | 0.0984 / 0.1012 | yes |
| 2008, 2010 | 112 | 2.072 / 2.633 | 0.946 / 0.982 | 0.1151 / 0.1160 | yes |
| 2008 only | 57 | 2.126 / 2.855 | 0.965 / 1.000 | 0.0924 / 0.0941 | yes |
| 2010 only | 55 | 2.016 / 2.403 | 0.927 / 0.964 | 0.1383 / 0.1383 | no (coverage) |
| 2012 only | 51 | 1.355 / 2.142 | 0.941 / 0.961 | 0.1054 / 0.1094 | yes |

## Retrospective GBCI check (WHO)

Few countries met the target in the past. On the test origins 17 of 156 country–origin
samples (11%) were on track ten years later; on the development origins 8 of 107. No model
separated on-track from off-track samples well (Table 5, Fig 4). The ensemble never
predicted "on track" on the test origins; the proposed model did so 11 times, 2 of them
correctly. The lowest test Brier score was the linear trend's (0.109), which is the score
of always forecasting "not on track" (17/156 = 0.109), and no model scored lower than that
constant forecast. All bootstrap intervals overlapped. In the highest calibration bin
(p > 0.5) the proposed model's mean probability was 0.597 and 2 of its 11 samples were on
track. On the development origins the Brier scores were 0.088 for the proposed model and
0.090 for the ensemble, with no true positives for either. All splits and calibration bins
are in S1 Table. [who/T9, who/T9b]

**Table 5. Retrospective GBCI check, WHO test origins (156 samples, 17 on track).** A
sample is called on track if p ≥ 0.5. Brier interval: country bootstrap.

| Model | TP | FP | TN | FN | Sensitivity | Specificity | Brier (95% CI) |
|---|---|---|---|---|---|---|---|
| Proposed (`bayes`) | 2 | 9 | 130 | 15 | 0.12 | 0.94 | 0.112 (0.065–0.168) |
| Ensemble | 0 | 0 | 139 | 17 | 0.00 | 1.00 | 0.114 (0.068–0.170) |
| ETS | 3 | 8 | 131 | 14 | 0.18 | 0.94 | 0.122 (0.070–0.188) |
| ARIMA | 1 | 5 | 134 | 16 | 0.06 | 0.96 | 0.117 (0.067–0.177) |
| Random walk | 0 | 1 | 138 | 17 | 0.00 | 0.99 | 0.123 (0.070–0.181) |
| Drift | 0 | 2 | 137 | 17 | 0.00 | 0.99 | 0.124 (0.068–0.187) |
| LightGBM, ID | 1 | 0 | 139 | 16 | 0.06 | 1.00 | 0.141 (0.107–0.183) |
| LightGBM, no ID | 0 | 0 | 139 | 17 | 0.00 | 1.00 | 0.135 (0.104–0.172) |
| MLP | 0 | 0 | 139 | 17 | 0.00 | 1.00 | 0.130 (0.100–0.166) |
| Linear trend | 0 | 0 | 139 | 17 | 0.00 | 1.00 | 0.109 (0.046–0.185) |

**Fig 4. Calibration of retrospective on-track probabilities, WHO backtest.** Mean
predicted probability against the observed share of samples on track, by probability bin,
for development, test and all origins. Point area is proportional to the number of
samples; the dotted line marks perfect calibration.
<!-- outputs/who/figures/F9_retro_calibration.png -->

## Convergence of the proposed model

Several fits missed the convergence target (Table 6). The worst was the test origin 2012,
which did not converge (maximum R-hat 3.21 at Thailand's slope-noise scale, 116 parameters
above 1.01, minimum effective sample size 2, one divergent transition); its forecasts are
part of the takeover comparison. The main WHO projection fit had a maximum R-hat of 1.137
(Georgia's slope-noise scale), 137 parameters above 1.01 and no divergences. By the
per-country flag, only 2 of 62 countries converged in this fit (Brazil and the United
States); the median country maximum R-hat was 1.034, and none of the countries on track
(next section) converged. The development fits and the test fit at 2010 met the target.
Every Eurostat fit missed it, with 1, 61 and 7 divergent transitions at the origins 2018,
2019 and 2020. Diagnostics for every parameter are in S2 Table.
[who, gbd, eurostat and cross bayes_diagnostics; who/T3_assessment_main]

**Table 6. Convergence of the fits of the proposed model.** Target: every R-hat ≤ 1.01 and
no divergent transitions. Countries converged: none of the country's own parameters has
R-hat > 1.01 (projection fits only).

| Fit | Max R-hat (parameter) | Parameters with R-hat > 1.01 | Min ESS | Divergent transitions | Countries converged |
|---|---|---|---|---|---|
| WHO, origin 2004 (dev) | 1.006 (σ_level, LUX) | 0 | 691 | 0 | – |
| WHO, origin 2006 (dev) | 1.008 (τ_β) | 0 | 364 | 0 | – |
| WHO, origin 2008 (test) | 1.016 (τ_β) | 2 | 544 | 0 | – |
| WHO, origin 2010 (test) | 1.008 (σ_level, GEO) | 0 | 726 | 0 | – |
| WHO, origin 2012 (test) | 3.21 (σ_slope, THA) | 116 | 2 | 1 | – |
| WHO, main projection (seed 42) | 1.137 (σ_slope, GEO) | 137 | 22 | 0 | 2 of 62 |
| WHO, main projection, seed 1 | 1.063 (σ_slope, GEO) | 91 | 52 | 0 | 5 of 62 |
| WHO, main projection, seed 2 | 1.207 (σ_slope, GEO) | 137 | 7 | 0 | 1 of 62 |
| WHO, long chains (post-freeze) | 1.045 (σ_slope, GEO) | 28 | 117 | 2 | 45 of 62 |
| WHO, `pre2020` | 1.023 (σ_level, LCA) | 6 | 174 | 0 | 58 of 62 |
| WHO, `covid_interp` | 1.021 (σ_slope, THA) | 35 | 208 | 0 | 34 of 62 |
| WHO, `nofill` | 1.012 (σ_level, ISL) | 1 | 226 | 0 | 48 of 49 |
| GBD, origins 2009–2013 | 1.009–1.045 | 0–15 | 54 | 0 | – |
| GBD, projection | 1.053 (σ_level, LBN) | 18 | 123 | 0 | 191 of 201 |
| GBD, 62 shared countries (post hoc) | 1.007 (σ_slope, KAZ) | 0 | 330 | 0 | 62 of 62 |
| Eurostat, origins 2018–2020 | 1.041–1.061 | 10–13 | 61 | 1, 61, 7 | – |

## Which countries are on track (WHO)

With the proposed model, 6 of the 62 countries had an on-track probability of at least
0.5 for 2030 (Kazakhstan 0.91, Georgia 0.64, Armenia 0.60, Switzerland 0.55, Denmark 0.52,
Israel 0.503) and 4 for 2040 (Kazakhstan 0.81, Armenia 0.54, Denmark 0.53, Georgia 0.52).
The median probability was 0.11 for 2030 and 0.06 for 2040. The median projected rate was
0.87 times the 2020 baseline in 2030 (interquartile range 0.83–0.99), against a target of
0.776, and 0.76 in 2040 (0.70–0.97), against 0.603. Median 2040 probabilities were 0.06 in
high-income and 0.01 in upper-middle-income countries (Figs 5 and 6). With the
pre-specified ensemble, 5 countries were on track for 2030 (Kazakhstan 0.87, Switzerland
0.76, Georgia 0.59, Israel 0.59, Armenia 0.54) and 2 for 2040 (Kazakhstan 0.79,
Switzerland 0.60), with median probabilities of 0.17 and 0.11. Its median projected 2030 rate
was 0.91 times its 2020 baseline (interquartile range 0.85–1.00), and its median 2040
probabilities were 0.14 in high-income and 0.04 in upper-middle-income countries. The
probabilities for every country are in S3 Table.
[who/T3_assessment_main, who/T3_assessment_preregistered, who/groups]

**Fig 5. Probability of being on track for the 2040 target by region, WHO, main model.**
<!-- outputs/who/figures/F4_prob_by_group.png -->

**Fig 6. Fan charts for six countries, main model, with 80% and 95% bands and the 2040
on-track probability.**
<!-- outputs/who/figures/F5_fan_charts.png -->

**Table 7. Number of countries on track and agreement with the main analysis, WHO.**

| Analysis | On track 2030 | On track 2040 | Same call 2030 / 2040 | Kappa 2030 / 2040 |
|---|---|---|---|---|
| Main (proposed model) | 6 | 4 | – | – |
| Pre-specified selection (ensemble) | 5 | 2 | 98% / 94% | 0.90 / 0.30 |
| Pre-specified second-best (ETS) | 7 | 7 | 98% / 92% | 0.91 / 0.50 |
| Data up to 2019 only | 1 | 1 | 92% / 95% | 0.27 / 0.38 |
| 2020–21 interpolated | 4 | 3 | 97% / 98% | 0.78 / 0.85 |
| No gap filling (48 shared countries) | 4 | 2 | 100% / 100% | 1.00 / 1.00 |

The on-track calls were fragile (Table 7, Fig 7). The high agreement percentages mostly
reflect the many countries that are off track in every analysis. With data up to 2019 only,
Denmark alone was on track, in both years, so the other calls depend on data from 2020
onwards. Interpolating 2020–21 removed Georgia and Israel in 2030 and Georgia in 2040.
Armenia and Georgia enter the analysis only because of gap filling; without it their
contiguous runs are shorter than 30 years. Against the ensemble, the proposed model added
Denmark in 2030 and Armenia, Denmark and Georgia in 2040, and dropped Switzerland in 2040.
The country-level results of every sensitivity analysis are in S4 Table.
[who/T3b, who/T3_assessment_pre2020]

**Fig 7. Sensitivity of the 2040 on-track probabilities.** Main model against the
pre-specified second-best model, data up to 2019, 2020–21 interpolated and no gap
filling. Grey lines mark the 0.5 threshold.
<!-- outputs/who/figures/F6_sensitivity.png -->

**Sensitivity of the pre-specified selection.** The same sensitivity analyses applied to
the pre-specified ensemble, compared with the ensemble's own main assessment, gave the
results of the pre-specified analysis (Table 8). With data up to 2019 only, no country was
on track in either year, so every on-track call of the ensemble depends on data from 2020
onwards. With ETS, Belgium and Denmark joined in 2030, and Armenia, Belgium, Denmark, Israel
and Latvia in 2040. Interpolating 2020–21 removed only Georgia in 2030. Without gap
filling, Armenia and Georgia leave the analysis. These tables are identical to those of the
run made before the proposed model was added.
[who/T3b_preregistered_agreement, who/T3_preregistered_pre2020,
who/T3_preregistered_covid_interp, who/T3_preregistered_nofill]

**Table 8. Number of countries on track and agreement with the ensemble's main assessment,
WHO, pre-specified selection.**

| Analysis | On track 2030 | On track 2040 | Same call 2030 / 2040 | Kappa 2030 / 2040 |
|---|---|---|---|---|
| Pre-specified selection (ensemble) | 5 | 2 | – | – |
| Second-best model (ETS) | 7 | 7 | 97% / 92% | 0.82 / 0.42 |
| Data up to 2019 only | 0 | 0 | 92% / 97% | 0.00 / 0.00 |
| 2020–21 interpolated | 4 | 2 | 98% / 100% | 0.88 / 1.00 |
| No gap filling (48 shared countries) | 3 | 2 | 100% / 100% | 1.00 / 1.00 |

**Seeds and longer chains.** Refitting with seeds 1 and 2 gave 5 countries on track for 2030
and 3 for 2040; both refits also missed the convergence target (Table 6). The probabilities
varied little between seeds: for countries on track under any seed, by at most 0.021
(Georgia 2030). The counts changed only for countries at the threshold, Israel in 2030
(0.503, 0.490, 0.488) and Georgia in 2040 (0.517, 0.4998, 0.497). In the post-freeze refit
with longer chains, 45 of 62 countries converged by the per-country flag, but 28
parameters still had R-hat above 1.01 and there were 2 divergent transitions. The baseline
level $\mu_{c,2020}$ had R-hat above 1.01 for 2 countries in the main fit (Georgia 1.024,
Croatia 1.012) and for none with the longer chains (all ≤ 1.0054). One on-track call
changed: Israel 2030, from 0.503 to 0.494. No probability moved by more than 0.014 (median
0.002). Of the countries on track with the longer chains, Switzerland and Denmark (2030)
and Denmark (2040) converged; Kazakhstan, Georgia and Armenia did not. Country-level results
are in S5 Table.
[who/T3_bayes_seed_sensitivity, who/T3_bayes_longchain, who/T3_bayes_derived_rhat]

**Table 9. On-track counts and convergence of the main WHO fit across seeds and run
lengths.** The seed refits (seeds 1 and 2) and the long-chain refit were both added after
the convergence results were seen.

| Fit | On track 2030 / 2040 | Countries converged | On track and converged, 2030 / 2040 |
|---|---|---|---|
| Seed 42 (main) | 6 / 4 | 2 of 62 | 0 / 0 |
| Seed 1 | 5 / 3 | 5 of 62 | 0 / 0 |
| Seed 2 | 5 / 3 | 1 of 62 | 0 / 0 |
| Long chains, seed 42 (post-freeze) | 5 / 4 | 45 of 62 | 2 / 1 |

## Required annual decline

From their latest data year, the median WHO country needs its rate to fall by 2.92% per
year to reach the 2030 target and by 2.69% per year to reach the 2040 target (Fig 8). The
median recent trend was a decline of 1.34% per year, and 15 countries' rates rose over
their last 10 observed years. The median shortfall against the 2040 requirement was 1.47
percentage points per year. In 9 countries (Armenia, Belgium, Croatia, Estonia, Georgia,
Israel, Kazakhstan, Luxembourg, Switzerland) the recent decline matched or exceeded the
2040 requirement; for 2 of them (Croatia, Kazakhstan) the whole 95% interval of the recent
trend did. Georgia's current rate was already below its 2030 target. GBD data were further
off: a median requirement of 4.03% per year to 2030 and 3.13% per year to 2040, a median
recent rise of 0.82% per year (133 of 201 countries rising), a median shortfall of 3.94
points per year to 2040, and 6 countries meeting the 2040 requirement. Values for every
country are in S6 Table. [who/T8, gbd/T8]

**Fig 8. Recent annual change against the change required for the 2040 target, WHO.**
Dots: least-squares annual change over the last 10 observed years, with 95% confidence
interval. Crosses: annual change required from the latest data year to reach the main
model's 2040 target. Countries grouped by region.
<!-- outputs/who/figures/F8_required_vs_recent.png -->

## Validation on GBD and Eurostat

**GBD.** On 201 countries and territories the three leading pre-specified models were
within 1% of each other at h = 10: LightGBM with identifier (MASE 8.14), the ensemble
(8.18) and LightGBM without identifier (8.21). These were followed by ETS (8.43), the MLP
(8.91), drift (8.92), ARIMA (9.30), the random walk (10.55) and the linear trend (12.48);
the hybrid scored 9.23. MASE values are about three times those on WHO data because the
GBD series are smoothed model estimates, so the naive one-step error that scales MASE is
small; absolute MASE values should not be compared across datasets. LightGBM without
identifier was selected (95% coverage 93.9%, against 97.2% with identifier and 86.7% for
the ensemble). The per-country statistical models undercovered badly (95% coverage
55–75%). The selected model could not be distinguished from LightGBM with identifier
(p = 0.93), the ensemble (p = 0.85) or ETS (p = 0.09, Holm 0.62). With this model only
Armenia was on track for 2030 (p = 0.65), and no country for 2040; the median
probabilities were 0.001 and 0.005. [gbd/T1, gbd/T2, gbd/T4, gbd/T3_assessment_main, gbd/T3b]

The proposed model, run on GBD as an external validation, had the lowest MASE at h = 10
(7.23), with 95% coverage of 0.913, and was more accurate than the selected LightGBM on the
country-level test (squared error p = 2.8 × 10⁻⁷). Its retrospective Brier score was worse:
0.036 (0.023–0.051) against 0.031 (0.017–0.047) for the selected LightGBM, with 32 of
1,005 samples on track (a constant "not on track" forecast scores 32/1,005 = 0.032). With
the proposed model 3 GBD countries were on track for 2030 (Armenia, Azerbaijan,
Kazakhstan) and 1 for 2040 (Armenia), against 1 and 0 with the main GBD model (kappa 0.50
and 0.00). The GBD projection fit missed the convergence target (maximum R-hat 1.053), but
191 of 201 countries, including all three on-track countries, converged by the
per-country flag. [gbd/T1b, gbd/T2b, gbd/T9, gbd/T3_assessment_bayes, gbd/T3b]

**Eurostat.** On 33 countries at h = 3, LightGBM had the lowest MASE (1.48, 95% coverage
0.98), ahead of the ensemble (1.56), the random walk and drift (1.86), the linear trend
(1.89), ETS (1.89) and ARIMA (1.95). The two LightGBM variants gave identical forecasts:
with so few training rows the trees never split on the country identifier. The proposed
model had a MASE of 1.49 and 95% coverage of 0.92 (80% coverage 0.68). [eurostat/T1,
eurostat/T1b]

**Agreement between datasets.** Model rankings agreed weakly between WHO and GBD
(Spearman ρ = 0.25, 9 models) and between GBD and Eurostat (ρ = 0.65, 8 models), and not
at all between WHO and Eurostat (ρ = −0.23, 8 models; all Eurostat test windows fall in
2019–2023). With 8–9 models these correlations are imprecise. [cross/T6, cross/T6b]

For the 62 countries in both WHO and GBD, the 2040 on-track probabilities from each
dataset's pre-specified selected model (WHO: ensemble; GBD: LightGBM without identifier)
correlated weakly (r = 0.19). Sixty of the 62 countries received the same call. However,
Switzerland and Kazakhstan, the two WHO on-track countries, were off track with GBD, and
GBD had no on-track country, so kappa was 0 (Fig 9). [cross/T7]

**Fig 9. WHO against GBD 2040 on-track probability for the 62 shared countries, each
dataset's pre-specified selected model.**
<!-- outputs/cross/F7_who_vs_gbd_p.png -->

**Post hoc, same model on both datasets.** Holding the model fixed raised the correlation
but did not reconcile the calls (Table 10). With the ensemble, Switzerland and Kazakhstan
were on track with WHO data and Armenia with GBD data, with no country in common
(kappa −0.02). With the proposed model the correlation was highest (r = 0.69), but 4
countries were on track with WHO data (Kazakhstan, Armenia, Denmark, Georgia) and none
with GBD data, so kappa was 0. The GBD-side fit of the proposed model converged for all
62 countries; the WHO-side fit is the main projection fit, in which none of the 4 on-track
countries converged. With LightGBM trained on the 62 shared countries, the median
projected 2040 rate was 0.89 (WHO) and 0.88 (GBD) times baseline. When LightGBM was
trained on all 201 GBD countries, as in the main GBD analysis, its median projection for
the same 62 countries was 1.06 times baseline. Pooling with countries whose rates are
rising therefore flattened the projections of countries whose rates are falling.
[cross/T7b_same_model, gbd/T3_assessment_main]

**Table 10. WHO against GBD 2040 assessment with the model held fixed (post hoc; 62 shared
countries).**

| Model | r | On track WHO / GBD | Kappa | Median 2040 rate / baseline, WHO / GBD |
|---|---|---|---|---|
| Ensemble | 0.44 | 2 / 1 | −0.02 | 0.87 / 0.91 |
| LightGBM, no ID | 0.31 | 0 / 0 | 1.00 | 0.89 / 0.88 |
| Proposed (`bayes`) | 0.69 | 4 / 0 | 0.00 | 0.76 / 0.84 |

# Discussion

## Principal findings

In a rolling-origin backtest on 62 countries, a linear trend in the log rate, the method
behind several earlier projections including our own, was the least accurate of nine
pre-specified methods at every horizon, and its 95% intervals covered only about a third
of outcomes ten years ahead. The leading pre-specified methods (ETS, the equal-weight
ensemble, ARIMA and the SARIMA+LSTM hybrid) could not be separated on accuracy; the
ensemble was selected for the calibration of its intervals.

The hierarchical Bayesian model proposed after that analysis had a lower MASE than every
pre-specified model on the held-out WHO origins, with 95% coverage close to nominal, and
it met the pre-specified takeover rule. The takeover rests on narrow ground. The Brier
margin was 0.0018 with overlapping intervals, the coverage criterion failed when the 2008
origin was left out or when 2010 was used alone, and the fit at the 2012 origin did not
converge. Its MASE was lower than the ensemble's in every subset of the test origins and
the lowest of all models on GBD; on Eurostat it was second to LightGBM. These are
differences in mean MASE over three WHO test origins. The only significance test against
the ensemble pools the development and test origins, and there is no test against ETS.

The retrospective check showed a limit that applies to every model. Over ten years, no
model's probabilities predicted which countries would meet a 2.5% annual decline better
than a constant forecast that no country would. On the test origins only 11% of
country–origin samples met it. The proposed model, ETS and ARIMA each gave a probability
above 0.5 to 6–11 test samples, of which 17–27% met the target. The models' point forecasts
of the rate differed in accuracy; their probabilities of crossing the target line were not
informative on this sample.

With the proposed model, few countries are on the GBCI path: 6 of 62 for 2030 and 4 for
2040. The median country has a probability of about 0.06 of reaching the 2040 target, and its projected 2030 rate is about 87% of its 2020 baseline against a target of
77.6%. The median annual decline required from the latest data year is about twice the
median decline of the last decade. This aggregate conclusion held in every sensitivity
analysis and in the GBD validation. The identity of the on-track countries did not. The
calls changed with the model, almost disappeared when data from 2020 onwards were
excluded (with the pre-specified ensemble, they disappeared entirely), depended on gap filling for two countries, and differed between WHO and GBD
data even when the model was held fixed. Except for Kazakhstan, every on-track
probability was within 0.15 of the 0.5 threshold, and none of the on-track countries met
the per-country convergence flag in the main fit.

## Comparison with other studies

Our conclusion that most countries are off track agrees with the GBD 2023 analysis
[@gbd2023breast] and with the trend analysis of Kim and colleagues [@kim2025]. It differs
in what it can support. GBD reports a single forecast per country from one framework,
whose validation is pooled across locations and cause groups [@vollset2024]; we compare
methods country by country, attach a probability to each country's call, and test those
probabilities retrospectively. Our results also show why the two sources can disagree on
individual countries even with the same model: the WHO series are registration data,
while GBD series are smoothed model estimates, on which per-country statistical models
produced intervals that were much too narrow.

## Pooling and the choice of model

On GBD data the pre-specified selection was a LightGBM trained across all 201 countries.
Trained on the full set, it projected the 62 WHO countries to roughly flat rates; trained
on those 62 alone, it projected declines similar to the ensemble's. Global models learn a
shared pattern of change, so their projections for countries with falling rates are
pulled towards the average pattern of the pool, which in GBD includes many countries with
rising rates. This is a known trade-off between local and global forecasting
[@monteromanso2021], but its consequence here is substantive: the same method can call a
country on or off track depending on which other countries it was trained with. The
proposed model shares information only through the regional distribution of long-run
slopes and the distributions of noise scales, and it gave the highest WHO–GBD correlation
of the three models compared. It still did not produce the same calls on the two
sources. Studies that use pooled models for GBCI monitoring should report the pool.

## What the convergence failures mean for the conclusions

Several fits of the proposed model missed the convergence target, and in the main WHO fit
none of the on-track countries met the per-country flag (Table 6). A reader should
therefore ask which conclusions depend on a well-explored posterior. We separate three.

The aggregate conclusion, that most countries are off track, does not depend on the
proposed model. The pre-specified ensemble gave 5 countries on track for 2030 and 2 for
2040, ETS gave 7 and 7, and the required-decline comparison uses the model only through the
2020 baseline (Table 8, Fig 8). The baseline level $\mu_{c,2020}$ had R-hat above 1.01 for 2
countries in the main fit (at most 1.024) and for none with longer chains.

The per-country probabilities do depend on the proposed model, and here the question is
whether Monte Carlo error is large enough to change them. The parameters that mixed worst
were the noise scales of a few countries, mainly the slope-noise scale of Georgia and
Thailand; in a short series, level noise and slope noise can partly substitute for each
other, so these scales are weakly identified. They set the width of the forecast
distribution and so affect the probabilities. We measured that effect directly rather than
inferring it from R-hat. Across three seeds, no on-track probability moved by more than
0.021, and with chains four times longer no probability moved by more than 0.014 (median
0.002). These changes are smaller than the distance from the 0.5 threshold for every
on-track country except Israel (2030) and Georgia (2040), whose calls changed between runs
and should be read as undetermined. The longer chains brought 45 of 62 countries to the
per-country flag, including Switzerland and Denmark, but Kazakhstan, Georgia and Armenia
still did not meet it. Agreement between runs does not prove that the sampler explored the
whole posterior: chains that share a mode would also agree. It does show that the reported
probabilities are not an artefact of a particular run.

The takeover decision is the most exposed. The fit at the 2012 test origin did not
converge (effective sample size 2), and its point forecasts entered the comparison.
Leaving that origin out did not change the decision, but leaving out 2008 did (Table 4),
so the choice of main model rests on narrow ground for reasons that include, but are not
limited to, convergence. For this reason we report the pre-specified ensemble alongside
the proposed model throughout, and the conclusions above that matter for GBCI monitoring
hold with either.

## Implications for GBCI monitoring

Four practical points follow. First, linear extrapolation of the log rate should not be
used to judge progress towards the target: in our backtest it was both the least accurate
and the most overconfident method. Second, a target assessment should report
probabilities with calibrated uncertainty rather than a single projected rate, and
country lists should be presented with their sensitivity to model and data choices.
Third, probabilities of meeting the target should themselves be checked against past
outcomes; in our data, none of the models' probabilities passed that check. Fourth, the
years from 2020 onwards carry much of the signal for the countries that appear on track;
their status should be re-assessed as further post-pandemic data are released. The
required-decline comparison may be the more useful summary for policy: it depends on the
model only through the 2020 baseline and shows directly how far each country's recent
trend is from the path.

## Limitations

This study has several limitations. First, we modelled all-age age-standardised rates.
Without age-specific data we cannot separate period effects from cohort effects or from
changes in the age structure inside the standardised rate. The rates also depend on the
standard population: WHO has announced a revised standard for 2026–2050 [@who2026stdpop],
and rates on that standard are not comparable with ours, although the target is a relative
decline within each country rather than a level.

Second, the proposed model was proposed after the pre-specified analysis, and its design
was informed by that analysis. When it was designed, the pre-specified backtest results
of the other models, including those on the later test origins, were already known. The
model itself was tuned only on the 2004 and 2006 origins and was not fitted to a test
origin before the freeze, and the takeover rule was fixed before the test run. The test
comparison is therefore out of sample for the proposed model, but it is not a fully blind
comparison with the ensemble.

Third, the takeover is fragile. It depends on which test origins are included, its Brier
margin is small relative to the bootstrap interval, and the window W = 20 was chosen over
W = 30 by a margin within Monte Carlo variation. On GBD the proposed model had a worse
retrospective Brier score than the GBD selection, and on Eurostat it was slightly less
accurate than LightGBM and undercovered (80% coverage 0.68).

Fourth, several fits of the proposed model missed the convergence target. The test fit at
origin 2012 did not converge (R-hat 3.21, effective sample size 2), and its forecasts are
part of the takeover comparison. In the main WHO fit only 2 of 62 countries met the
per-country flag, and none of the on-track countries did. The baseline level
$\mu_{c,2020}$ had R-hat above 1.01 for 2 countries in that fit and for none with longer
chains, and the longer chains changed one on-track call (Israel 2030, with a probability
of about 0.5). The longer chains still left 28 parameters above 1.01 and 2 divergent
transitions, and they were run after the convergence results were seen (see the
Discussion section on convergence). Every Eurostat fit
had divergent transitions. Convergence diagnostics of predicted rates are not informative
here, because the predictions include independent observation noise that makes chains
look alike, so we did not use them as evidence of convergence.

Fifth, the Gaussian approximation and the fixed baseline now apply only to the
pre-specified models, including the ensemble sensitivity analysis and the main GBD model.
For these, the on-track probabilities assume a Gaussian predictive distribution on the log
scale whose width is taken from the 95% interval (for the ensemble, the bounds are
averages of its members' bounds, not quantiles of a combined distribution), and the 2020
baseline is a model prediction treated as fixed, so the probabilities are somewhat too
confident. The proposed model avoids both approximations but relies on its own
assumptions: Gaussian noise on the log scale, a common damping factor and a 20-year
window. Its baseline is also defined differently from that of the other models, and for
countries with data for 2020–21 it is informed by those years.

Sixth, the projections extend up to 22 years ahead, beyond the 10-year main backtest and
the 15-year supplementary one; the supplementary backtest did not include the proposed
model. For the global models, intervals beyond ten steps were extended by a √h rule that
the backtest does not test.

Seventh, inclusion required 30 years of registration data, so the WHO results describe 62
mostly high-income and upper-middle-income countries; the low-income countries where GBD
estimates the highest mortality are represented only in the GBD validation.

Eighth, the Diebold–Mariano-type tests treat countries as independent, although countries
share calendar years; the reported p values may therefore be too small. The test of the
proposed model against the ensemble pools the development and test origins.

Ninth, gap filling created two of the six 2030 on-track countries, and every on-track
call except Denmark's depended on data from 2020 onwards, a period affected by COVID-19;
with the pre-specified ensemble, every on-track call did.

Finally, several analyses were added after results were seen and should be read as
exploratory: the same-model comparison of WHO and GBD (Table 10), the takeover by origin
subset (Table 4, all rows but the first), the seed refits and the long-chain refit
(Table 9), the baseline-level R-hat, and the test-origins-only accuracy table (Table 3),
which was added after the first official run.

## Future work

Age-specific forecasts would separate the effects of screening, treatment and cohort
changes. The proposed model could be extended with covariates, such as screening coverage
or human development, and with a joint model of registration data and modelled estimates,
which would allow the WHO analysis to include countries with shorter registration series.
The worst R-hat values were in the noise-scale parameters of a few countries (Thailand and
Georgia), so a reparametrisation or more informative priors on
those scales, tested on new data, may be needed before the model is used for monitoring.
Finally, the retrospective check should be repeated as more years of data accumulate; with
so few countries meeting the target in the past, it has little power to distinguish
models.

# Conclusions

Most of the 62 countries with long WHO registration series are not on track for the GBCI
target: the median annual decline they need from now is about twice the median decline of
the past decade. A hierarchical Bayesian trend model proposed for
this assessment had a lower 10-year MASE than every pre-specified method on the WHO test
origins and on GBD (not on Eurostat) and met a pre-specified rule to become the main model, but the decision depended
on the test origins and some fits did not converge. No model forecast reliably which
countries would meet the target, and the list of on-track countries changed with the
model, the data period and the data source. Country-level GBCI assessments should
therefore report probabilities with their sensitivity analyses and should not rest on a
single list of countries.

# Data availability statement

The code, tests and the data snapshots used (WHO Mortality Database rates as published by
Our World in Data, the World Bank country classification and Eurostat table
`hlth_cd_asdr2`) are available at https://github.com/maxwellqiu/gbci-forecast and archived
at Zenodo, doi:10.5281/zenodo.24658676. The same Zenodo record holds the analysis outputs
of the run reported here (all tables, figures and diagnostics), except three files that
contain the GBD input series. The WHO/Our World in Data and Eurostat data are publicly
available. The GBD 2023 estimates are available from the IHME GBD Results Tool
(https://vizhub.healthdata.org/gbd-results/) under IHME terms of use, which do not allow
redistribution; the repository documents the exact query, and other researchers can obtain
the data in the same way as the author.

# Funding

The author received no specific funding for this work.

# Competing interests

The author has declared that no competing interests exist.

# Author contributions

**Wenyang Qiu:** Conceptualization, Data curation, Formal analysis, Investigation,
Methodology, Software, Validation, Visualization, Writing – original draft, Writing – review
& editing.

# Supporting information

**S1 File. Development log of the proposed model.** Every development run on the WHO
origins 2004 and 2006, with settings, scores and convergence diagnostics, and the frozen
settings. (`docs/bayes-dev-log.md`)

**S1 Table. Retrospective GBCI check, all models, splits and calibration bins.**
(`outputs/{who,gbd}/tables/T9_retro_scores.csv`, `T9b_retro_calibration.csv`)

**S2 Table. Convergence diagnostics of every fit of the proposed model.** R-hat, effective
sample size and divergent transitions per parameter. (`outputs/*/bayes_diagnostics*.csv`)

**S3 Table. On-track probabilities by country, WHO, main model.** Baseline, target,
projected rate with 95% interval, probability and per-country convergence flag for 2030
and 2040. (`outputs/who/tables/T3_assessment_main.csv`)

**S4 Table. On-track probabilities by country, WHO, sensitivity analyses.** Pre-specified
selection, second-best model, data up to 2019, 2020–21 interpolated and no gap filling, with
the main model and with the pre-specified selection.
(`outputs/who/tables/T3_assessment_*.csv`, `T3_preregistered_*.csv`,
`T3b_sensitivity_agreement.csv`, `T3b_preregistered_agreement.csv`)

**S5 Table. Seed and long-chain sensitivity of the main WHO fit, by country.** Including the
split R-hat of the derived quantities. (`outputs/who/tables/T3_bayes_seed_sensitivity*.csv`,
`T3_bayes_longchain*.csv`, `T3_bayes_derived_rhat.csv`)

**S6 Table. Required annual decline by country, WHO and GBD.**
(`outputs/{who,gbd}/tables/T8_required_decline.csv`)

# References

<!-- generated by pandoc --citeproc from references.bib with plos.csl -->
