---
title: "Required versus recent declines in breast cancer mortality: forecasting progress toward the WHO Global Breast Cancer Initiative target in 62 countries with a hierarchical Bayesian model"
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
- Title chosen by the author on 2026-11-30 and revised at revision 1 (plan Q26, 2026-12-22);
  the short title (PLOS running head) is under 70 characters.
- Revision 1: numbers from revision-stage analyses come from outputs/rev1/ (branch
  revision-1); source notes use the prefix rev1/. Plan: docs/superpowers/plans/
  2026-12-20-plos-revision-1.md.
- Figure numbers follow the order of first citation (PLOS rule), not the pipeline file names;
  each caption has the source file in a comment.
-->

Wenyang Qiu^1^\*

^1^ Smith School of Business, Queen's University, Kingston, ON, Canada

\* Corresponding author: maxwell.qiu@queensu.ca

ORCID: https://orcid.org/0009-0002-5654-5862

# Abstract

The WHO Global Breast Cancer Initiative (GBCI) asks countries to reduce age-standardised
breast-cancer mortality by 2.5% a year from 2020. Progress is usually judged from past
trends, without evidence that the method forecasts well. We studied female
breast-cancer death rates in 62 countries with long WHO Mortality Database series. Nine
established forecasting methods were compared in a rolling-origin backtest under a
selection rule fixed in advance; a hierarchical Bayesian trend model, proposed afterwards,
was developed on two early forecast origins and tested on three later ones. Accuracy was
defined as the mean absolute scaled error (MASE) of the 10-year-ahead forecast, with the
coverage of 95% prediction intervals. From its latest data year the median country needs
a 2.7% annual decline to reach the 2040 target, against a median 1.3% a year
over the last decade; rates rose in 15 countries. The Bayesian model was the most accurate
(10-year MASE 1.84, 95% CI 1.46–2.26, against 2.36 for exponential
smoothing and 2.48 for an equal-weight ensemble), with 95% interval coverage of 0.945. Its
advantage over the ensemble was not statistically significant, and part of it came from
its 20-year fitting window. With this model 5 of 62 countries were on track for 2030 and 4
for 2040, but between 1 and 7 in sensitivity analyses. No model's past on-track
probabilities predicted outcomes better than the base rate. The on-track
countries changed with the model, the data period and the data source; the three most
likely had the least secure data, and the projection fit did not fully converge. Most countries are off the GBCI path, but which countries are on track cannot be
determined reliably from these data. GBCI monitoring should lead with each country's
required against recent decline and report on-track probabilities with their
sensitivity and data quality.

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
goal of a decrease of at least 2.5% per year [@kim2025]. Girardi and colleagues estimated
breast-cancer survival for 2017–21 in 194 countries as a GBCI baseline, with forward
hold-out validation of the survival model [@girardi2026]. A past trend describes where a
country has been. Whether it will meet a 2030 or 2040 target is a statement about the
future, and it needs a forecast whose accuracy is known.

Several studies have projected breast-cancer mortality forward, and each leaves either the
accuracy of its projections or the meaning of its country-level results open. The GBD 2023
analysis forecast mortality for 204 countries to 2050 and concluded that many countries
will fall short of the GBCI target without further intervention [@gbd2023breast]. Its
forecasts come from a single framework, the GBD 2021 forecasts, which are driven by
socio-demographic development and risk-factor exposures and were rescaled to match the 2023
estimates [@gbd2023cancer]. That framework was validated with a 10-year hold-out pooled
across locations and reported for broad cause groups, not for breast cancer or for single
countries [@vollset2024], and the target is assessed in one sentence without a
country-level judgement. Torres-Román and colleagues projected mortality to 2030 for 17
Latin American countries [@torresroman2023]. Rauniyar and colleagues projected 42 low- and
middle-income countries to 2050 with a recurrent neural network validated on a random
80/20 split of the data [@rauniyar2023]; a random split lets the model learn from years
later than those it is tested on, so it does not measure how well the future is
forecast. An earlier analysis by the present author fitted regression models to WHO
breast-cancer death rates and extrapolated them beyond 2020 without out-of-sample
evaluation [@qiu2024]. These studies share three limitations. None compares forecasting
methods by their accuracy on country data the methods did not see, so the choice of
method is not supported by evidence of accuracy. None checks whether its uncertainty
intervals contain later outcomes at the stated rate, so the intervals cannot be read as
probabilities. And none states, country by country, how likely the target is to be met,
which is what a body monitoring the GBCI needs to know.

Forecasting research shows how that evidence can be obtained. In a backtest, a method is
fitted to the data available up to a past year, the forecast origin, and its forecasts for
the following years, up to a chosen horizon, are compared with what was later observed.
Repeating this from several origins (a rolling-origin backtest) gives an estimate of
accuracy that does not rest on a single period [@tashman2000]. In such comparisons simple
methods and combinations of methods are hard to beat [@makridakis2020m4]. Models trained
on many series at once (global models) can outperform models fitted to each series
separately, but they pool behaviour across series that may differ [@monteromanso2021].
Interval forecasts need the same scrutiny as point forecasts: a 95% interval is calibrated
if it contains about 95% of later outcomes [@gneiting2007calibration], and a probability of
meeting a target is only as reliable as the predictive distribution behind it. The
rationale of this study is that judging progress towards the GBCI target is a forecasting
problem, so the method used for it should be chosen by its demonstrated accuracy, and its
probabilities should be checked against outcomes.

The objective was to determine which forecasting method most accurately predicts national
female breast-cancer mortality ten years ahead, and to use it to estimate each country's
probability of being on the GBCI path in 2030 and 2040. We define the accuracy of a model
as the mean absolute scaled error (MASE) of its 10-year-ahead forecast of a country's
age-standardised death rate, together with the coverage of its 95% prediction interval.
The primary outcome was the 10-year MASE on forecast origins held out from model
development. The secondary outcomes were each country's on-track probability; the annual
decline each country needs from its latest data year, compared with its recent decline;
and the retrospective skill of on-track probabilities, that is, whether probabilities
made in the past matched what happened ten years later. We studied 62 countries with long
WHO Mortality Database series and used GBD 2023 and Eurostat data for validation. The study
had two stages, described in Methods and Fig 1: a comparison of nine established methods
under rules fixed before any result was seen, followed by a hierarchical Bayesian model
proposed after that comparison and tested on later forecast origins.

# Materials and methods

## Study design

The study had two stages and a set of analyses added during peer review (Fig 1).

*Stage 1 (pre-specified, blind).* The analysis plan, the nine candidate methods, the
backtest design and the model selection rule were committed to the public code repository
(commit 89179f8) before any forecast was scored or any projection was run. The method chosen
by the rule was then used for the target assessment. We use "pre-specified" only for these
decisions.

*Stage 2 (pre-committed, not blind).* After stage 1 was complete, and with its results on
all forecast origins known, we proposed a hierarchical Bayesian model to address two
weaknesses that stage 1 had shown (see Proposed model). It was developed on the two
earliest forecast origins only. Its code, its settings and a takeover rule, which decided
whether it would replace the stage-1 selection as the main model, were then committed and
frozen before it was fitted to any later origin. The takeover rule was fixed before the
proposed model was tested, but after the competing models' results on the test origins had
been seen, so its thresholds could have been chosen with those results in mind. We
therefore call stage 2 "pre-committed but not blind".

*Revision-stage analyses.* Analyses requested by reviewers were added after both stages and
are marked "(revision-stage analysis)" where they appear. They used the frozen code and
rules unchanged and are reported in addition to, not instead of, the original results.

Neither plan was registered on a public registry; the full commit history is public with
the repository.

**Fig 1. Study flow.** Data, forecast origins, decision rules and outputs of stage 1
(pre-specified, blind), stage 2 (pre-committed, not blind) and the revision-stage analyses.
AI note: figure drawn by code written with AI assistance (see Use of AI tools).
<!-- outputs/rev1/figures/F0_flow.png -->

## Data

**Main dataset (WHO).** We used national female age-standardised breast-cancer death rates
(per 100,000) from the WHO Mortality Database, as published by Our World in Data
(snapshot of 27 November 2026, 1950–2024). The WHO Mortality Database age-standardises
these rates to the WHO World Standard Population for 2000–2025 [@ahmad2001]; WHO has
announced a revised 2026 standard population for future calculations [@who2026stdpop].
The file contains 117 national series, that is, series with a
three-letter ISO3 country code; regional and income-group aggregates were not used. These
117 were the candidate series. A country was included if its series had a contiguous run
of at least 30 years ending at its last observed year, the last observed year was 2018 or
later, and the run contained no zero rate. Internal gaps of up to two years were filled by
log-linear interpolation before the run length was measured. Of the 117 candidate series,
62 qualified; 49 were too short, 4 ended before 2018 and 2 contained a zero rate. Gap
filling imputed 66 country-years in 22 countries. Without gap filling 49 countries qualify.
All 49 are among the 62 except Belize: without filling, its last run (1993–2022) is 30
years long and contains no zero; filling the one-year gap at 1992 joins it to earlier years
that include zero rates, so the filled series was excluded. Analyses without gap filling
therefore share 48 countries with the main analysis. [who/exclusions, rev1 C11A check] The 62 countries comprise 44 high-income, 17
upper-middle-income and 1 lower-middle-income country (World Bank classification,
snapshot of 27 November 2026); 36 are in Europe and Central Asia and 14 in Latin America
and the Caribbean. Series length ranged from 32 to 75 years (median 60) (Fig 2).
[who/exclusions, who/imputations, who/groups]

**Fig 2. Observed female breast-cancer mortality in sample WHO countries.** Age-standardised
death rate per 100,000, with the main model's median projection. AI note: figure drawn by
code written with AI assistance (see Use of AI tools).
<!-- outputs/rev1/who_main/figures/F1_trajectories.png -->

**Data quality (revision-stage analysis).** For each of the 62 countries we recorded three
indicators published by WHO for the Global Health Estimates 2023 [@who2026ghemethods]: the
quality rating of its cause-of-death registration data (high, medium or low, based on
average usability since 2013); the range over years of usability, that is, the
completeness of death registration multiplied by the share of deaths not assigned to
ill-defined or unusable causes; and whether WHO used the country's registration data for
its own cause-of-death estimates. Data quality was not used as an inclusion criterion, so that the
sample is the one on which the backtest was run; it is reported alongside the results.
[rev1/data_quality]

**Validation datasets.** The WHO data were the main dataset: model selection, the takeover
decision and the main target assessment used them alone. Two further datasets were analysed
with the same pipeline, as validation, to see whether the ranking of models and the target
assessment depend on the source of the data. They differ from the WHO data in what they
measure and in coverage:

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
transformed back to the rate scale for scoring. The nine candidates span the main families
of methods used for annual mortality series, from the simplest extrapolation to global
machine learning models:

1. *Linear trend (`linear`).* Per-country ordinary least squares of log rate on year, with
   Student-t prediction intervals [@hyndman2021fpp3]. This reconstructs the method of the
   author's earlier projection [@qiu2024]; the fitting window of that analysis is not
   recorded, so the full available history is used.
2. *Random walk (`naive`)* and *random walk with drift (`drift`)* [@hyndman2021fpp3]. The
   random walk forecasts the last observed value; with drift, the average annual change
   over the whole series is added.
3. *Exponential smoothing (`ets`)* and *ARIMA (`arima`)*, with automatic model and order
   selection per country (statsforecast AutoETS and AutoARIMA [@hyndman2002ets;
   @hyndman2008auto], annual data, no seasonality).
4. *Global gradient boosting (`lgbm_id`, `lgbm_noid`).* One LightGBM [@ke2017] model
   trained across all countries [@monteromanso2021] on lags 1–5 of the first-differenced
   log rate and forecasting recursively, with and without a categorical country identifier
   (200 trees, learning rate 0.05, 15 leaves, at least 10 observations per leaf).
5. *Global multilayer perceptron (`mlp`).* One network across all countries (two hidden
   layers of 32 ReLU units, trained with Adam [@kingma2014] for 200 full-batch epochs)
   mapping the last 5 first differences to the next 10 (direct strategy), applied
   repeatedly for horizons beyond 10 years.
6. *Ensemble (`ensemble`).* The equal-weight mean of the point forecasts and of the
   interval bounds of drift, ETS, ARIMA and LightGBM with country identifier
   [@clemen1989]. Averaging the bounds of four intervals does not give the quantiles of a
   combined predictive distribution [@lichtendahl2013]; the ensemble's intervals are
   therefore not a distribution in the strict sense, which matters for the selection rule
   below.

Statistical models (1–3) used their own parametric prediction intervals. The two global
models (4, 5) have no parametric intervals, so their intervals came from split-conformal
prediction [@lei2018], which turns past forecast errors into intervals. For each horizon
h, the last min(h, 10) years of every series were held out, the model was refitted on the
remaining years, and its absolute errors on the held-out years were pooled across
countries; the finite-sample 80% and 95% quantiles of these errors gave the interval
half-widths. Because every series loses the same final years, no year held out for one
country is used to fit another. Beyond 10 steps the 10-step half-width was scaled by
√(k/10).

A hybrid of ARIMA and a neural network [@zhang2003hybrid] was also backtested: AutoARIMA
plus a per-country long short-term memory network [@hochreiter1997] forecasting the ARIMA
residuals (lookback 5, 32 hidden units, early stopping on a chronological 80/20 split). It
produces no prediction intervals, so it could not be scored on coverage or used for the
probability assessment, and it was never a selection candidate.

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

The primary outcome was the MASE at h = 10 [@hyndman2006mase]: the absolute error of the
10-year-ahead forecast of the rate, divided by the mean absolute first difference of the
country's training series up to the origin, averaged over country–origin pairs. A MASE of
2 means that the 10-year error was twice the typical one-year change in the country's past
data. Scaling by each country's own variability lets countries with high and low rates be
averaged. We also computed the mean absolute error (MAE), the root mean squared error
(RMSE) and the symmetric mean absolute percentage error on the rate scale, and the
empirical coverage of the 80% and 95% intervals, that is, the share of later observations
that fell inside them. (Revision-stage analysis:) For MASE and RMSE at every horizon, 95%
intervals came from a bootstrap over countries (2,000 resamples), in which each resampled
country contributes all its forecast origins.

Pairs of models were compared with a country-level Diebold–Mariano-type test
[@diebold1995; @harvey1997]. For each country the loss difference (squared or absolute
error) was averaged over origins, and a one-sample t-test was applied to the country
means. p values were Holm-adjusted [@holm1979] across all comparisons at the same horizon
and loss; a Wilcoxon signed-rank test on the same differences was a secondary check.
Countries share calendar years, so these tests treat correlated units as independent and
may be anti-conservative. (Revision-stage analysis:) The proposed model was also compared
with ETS and the ensemble, and with their 20-year-window versions (see Proposed model), on
the three test origins only, at h = 10, with both losses. Holm adjustment was applied
within each loss across six comparisons: these four for the revision-stage refits, and the
comparisons with ETS and the ensemble for the original fits.

## Model selection rule

The purpose of the selection rule was to choose one method for the target assessment
before any projection was run, so that the choice could not be influenced by which
countries a method would call on track. The rule gives priority to accuracy and uses
calibration to decide between methods whose accuracy cannot be told apart. It was applied
at h = 10 (h = 3 for Eurostat, whose series are short). First, the method with the lowest
mean MASE was found. Every method whose MASE was within 5% of that lowest value was then
treated as equally accurate, and among these the one whose 95% interval coverage was
closest to the nominal 0.95 was selected. The 5% margin was fixed in advance as a judgement
and was not tuned. Removing the selected method
and applying the rule again gave the second-best method, used as a sensitivity analysis.

The calibration step treats each method's 95% interval as if it came from a predictive
distribution. For the ensemble this is only approximately true: its bounds are averages of
its members' bounds, whose own 95% coverage at h = 10 ranged from 0.82 (ETS) to 0.99
(LightGBM with identifier). The ensemble's coverage close to 0.95 is therefore partly the
result of averaging one wide conformal interval with three narrower parametric ones, and
not by itself evidence that the ensemble has a calibrated predictive distribution. Since
both the selection rule and the takeover rule below compare coverage, this limits how
much weight the ensemble's coverage can bear. [who/T1]

## Proposed model

The proposed model (`bayes`) was added in stage 2. It was designed for the target
assessment, in response to two weaknesses of the stage-1 methods. Both affect the accuracy
of an on-track probability rather than of a point forecast.

First, the stage-1 methods do not give a predictive distribution for the change from the
2020 baseline to 2030 or 2040. Their on-track probabilities were therefore computed from a
Gaussian distribution whose width was read off the 95% interval, with the 2020 baseline
treated as known (see GBCI target assessment). Ignoring the uncertainty of the baseline
makes the probabilities too confident, the more so the noisier a country's recent data,
and for the ensemble the interval being read off is not that of a distribution (above).

Second, the global models learn one pattern of change from all countries in the pool. A post
hoc analysis of the stage-1 results showed that LightGBM trained on all 201 GBD countries projected the 62 WHO countries to
roughly flat rates, whereas trained on those 62 alone it projected declines (Results,
Validation on GBD and Eurostat). A model whose projection for a country depends on which other countries are in
the pool can pull the probability for a country with falling rates towards that of
countries with rising rates.

The proposed model addresses both. It gives the on-track probability directly from
posterior draws of the baseline and of the projected rate, so the baseline's uncertainty
is carried into the probability and no Gaussian approximation is needed. And it shares
information between countries only partially, through long-run slopes pooled within
regions (and regions towards a global mean) and through noise-scale distributions common
to all countries, so that a country's own data dominate its trend when they are
informative. It is not a selection candidate, it is not part of the ensemble, and the
stage-1 selection was left unchanged.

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

**Priors.** The priors are weakly informative on the log-rate scale
[@gelman2006prior]: they exclude implausible values but are wide compared with the annual
changes seen in national mortality series, so the data dominate the posterior. The global
long-run slope has $m_{\mathrm{global}} \sim N(-0.01, 0.02^2)$, centred on a 1% annual
decline with 95% of its mass between about a 5% decline and a 3% rise per year.
$\tau_{\mathrm{region}}$ and $\tau_\beta$ are half-normal with scale 0.01, so regions and
countries can differ from the level above by about 2 percentage points per year. The
damping factor has $\phi \sim \mathrm{Beta}(8, 2)$ (mean 0.8), which favours slope
deviations that persist for several years but decay, as in damped-trend models of annual
data [@gardner1985]. The log noise scales have locations $N(\log 0.04, 0.7^2)$
(observation), $N(\log 0.01, 0.7^2)$ (level) and $N(\log 0.002, 0.7^2)$ (slope), that is,
typical annual variation of 4%, 1% and 0.2% on the log scale, each uncertain by a factor of
about 4 either way, and between-country scales half-normal with scale 0.5 (observation,
level) and 0.25 (slope). The initial state at each country's first observed year has
$\mu \sim N(y_{\mathrm{first}}, 0.1^2)$ and $\delta \sim N(b_0, 0.03^2)$, where $b_0$ is the
least-squares slope of the first five observed values. Country and region effects and the
log noise scales are non-centred, which usually helps sampling in hierarchical models with
weakly identified scales [@papaspiliopoulos2007]. Together these priors encode the
assumptions of the model: each country follows its own damped trend, its long-run slope
is drawn towards its region's, and countries differ in how noisy their data are within a
common range. The priors were set before any test origin was fitted; the only one changed
during development was the scale of the slope-noise hyperprior (from 0.5 to 0.25).

**Inference.** Given the static parameters the model is linear and Gaussian, so the latent
states were integrated out with a Kalman filter [@durbin2012], and the static parameters
were sampled with the No-U-Turn Sampler [@hoffman2014] in NumPyro [@phan2019]: 4 chains of
1,000 warm-up and 2,000 retained iterations, target acceptance probability 0.95, maximum
tree depth 10, diagonal mass matrix, seed 42, double precision. Latent paths were then drawn
for each posterior draw by forward filtering, backward sampling [@carter1994;
@fruhwirth1994]. Forecasts were simulated forward from each draw's last state, adding
observation noise; the point forecast is the median of the draws and the intervals are
their quantiles. Each country was fitted on its most recent W = 20 years only (the other
models use the full history); W was chosen during development (below).

**Convergence.** Posterior draws are usable only if the sampler has explored the
posterior. Running several chains from different starting points and comparing them
checks this: R-hat compares the variation between chains with that within them (values
close to 1 mean the chains agree), the effective sample size (ESS) is the number of
independent draws the correlated chain is worth, and divergent transitions mark regions the
sampler could not explore [@vehtari2021]. In stage 2 a fit met the convergence target if
the split R-hat of every parameter, as computed by NumPyro, was at most 1.01 and there were
no divergent transitions. A country was flagged as converged if none of its own parameters
($\beta_c$, the three noise scales and its last latent level) had an R-hat above 1.01. Fits
that missed the target were reported as computed; the model was not re-tuned after the
test run.

*(Revision-stage analysis.)* Every fit of the WHO backtest and the main WHO projection was
refitted under a stricter criterion and a fixed escalation of sampler settings, both
written down before any refit was run. The criterion was a rank-normalised split R-hat of
at most 1.01 and a bulk and tail ESS of at least 400 for every parameter [@vehtari2021],
computed with ArviZ [@kumar2019arviz], and no divergent transitions. Each fit was run at up
to three levels, stopping at the first that met the criterion: (1) 4 chains of 4,000
warm-up and 8,000 retained iterations, all other settings as frozen; (2) as level 1, with
the per-country log level-noise and slope-noise scales sampled centred instead of
non-centred, for whichever of the two failed at level 1 [@papaspiliopoulos2007]; (3) as
level 2, with a dense mass matrix, target acceptance probability 0.99 and maximum tree
depth 12. These settings change how the posterior is sampled, not the model or its
posterior. A fit that failed at level 3 was reported as not converged, with no further
tuning. The backtest metrics and the takeover rule were recomputed from the refitted
backtest fits, without changing the rule.

**Development, freeze and test.** These steps kept the evaluation of the proposed model
out of sample: everything that was tuned was tuned on data the test did not use.
Development used only the WHO origins 2004 and 2006. On these origins the window W was
chosen from {20, 30, all years} by the stage-1 selection rule (lowest MASE at h = 10;
within 5%, 95% coverage closest to 0.95), and only prior scales, the prior on $\phi$, the
parametrisation, the run length and the sampler settings were adjusted, until both
development fits met the convergence target. The structure of the model was not changed.
Every development run is recorded in S1 File. The code, the settings and the takeover rule
below were then committed and tagged `bayes-frozen` (commit 1e390e5) before any fit on a
test origin, a GBD series or a Eurostat series. The test sets were the WHO origins 2008,
2010 and 2012, all GBD origins and all Eurostat origins.

**Takeover rule.** The takeover rule fixed in advance what evidence would make the proposed
model the main model in place of the stage-1 selection (the ensemble), so that this choice
could not be made after seeing which countries each model called on track. On the WHO test
origins, and on exactly the same cells for both models, all three of the following had to
hold: (1) a mean MASE at h = 10 no higher than 1.05 times the ensemble's, that is, accuracy
no worse within the margin used by the selection rule; (2) 95% interval coverage at h = 10
no further from 0.95 than the ensemble's, that is, calibration no worse; (3) a Brier score
in the retrospective check (below) no higher than the ensemble's, that is, on-track
probabilities no worse. The takeover was judged on WHO only. On GBD the stage-1 selection
remained the main model, and the proposed model was reported as an external validation.

**Window comparators (revision-stage analysis).** The proposed model uses the last 20 years
of each series, the other models the full history, so part of its advantage could come
from the window rather than from the model. Drift, ETS and ARIMA were therefore refitted on
each country's last 20 years at every origin (`drift_w20`, `ets_w20`, `arima_w20`), and an
ensemble of these three and LightGBM with identifier was formed (`ensemble_w20`). LightGBM
kept the full history, because its conformal intervals need at least 25 years per country.
A reading rule was fixed before these comparators were run: if `ets_w20` or `ensemble_w20`
had a test MASE at h = 10 no higher than the proposed model's, its advantage would be
attributed mainly to the window length.

**Window W = 30 (revision-stage analysis).** On the development origins W = 30 was within
the selection rule's 5% margin of W = 20. The whole stage-2 assessment (backtest fits,
takeover rule, window comparators and main projection, with the same escalation of sampler
settings) was therefore repeated with W = 30, as a sensitivity analysis. The main analysis
remained W = 20 whatever its result.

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

*Proposed model.* The model was fitted once on all available data. In this revised version
the main projection is the level-1 refit of the revision-stage convergence analysis
(4 chains of 4,000 warm-up and 8,000 retained iterations); the original frozen fit is
reported as a sensitivity analysis. The baseline is the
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
(49 countries qualify, 48 of them shared with the main analysis; see Data). Analyses (c)–(e) used the main model; they were also run with the
pre-specified selection, exactly as in the pre-specified analysis, and compared with its
own main assessment. Agreement with the main
analysis is reported as the share of countries with the same call, Cohen's kappa
[@cohen1960] and the Pearson correlation of probabilities. The main fit of the proposed
model was also repeated with seeds 1 and 2, all other settings frozen; this seed check was
added after the convergence results of the test run were seen.

*Post-freeze analysis.* After seeing that the frozen main fit missed the convergence
target, the author refitted it with longer chains (4 chains of 4,000 warm-up and 8,000
retained iterations, every other setting frozen). This refit was not planned before the
test run. For it and for the frozen fit we also computed the split R-hat of the baseline
level $\mu_{c,2020}$ for each country. At revision these run lengths became level 1 of the
escalation above, and the level-1 fit became the main projection.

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
calibration plot (bins 0–0.1, 0.1–0.2, 0.2–0.3, 0.3–0.5 and 0.5–1).

*(Revision-stage analysis.)* With only about one sample in ten on track, a forecast that no
country is on track already has a low Brier score, so a Brier score close to that constant
forecast's does not by itself show that a model's probabilities carry no information. We
therefore added three measures that separate the ability to rank countries from
calibration. The area under the ROC curve (AUC) is the probability that a randomly chosen
sample that was on track received a higher probability than one that was not; 0.5 means no
ability to rank [@hanley1982]. Its 95% interval came from a bootstrap over countries (2,000
resamples). The Brier score was decomposed into reliability (how far the probabilities are
from the observed frequencies; lower is better), resolution (how much the observed
frequencies vary between probability levels; higher is better) and uncertainty (the part
due to the base rate alone) [@murphy1973], with five equal-width probability bins. Among
the samples called on track (p ≥ 0.5), the share that were on track (positive predictive
value) was compared with the base rate by a one-sided Fisher exact test. Development and test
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
2.15.0, NumPyro 0.22.0, JAX 0.10.2 and (revision-stage diagnostics) ArviZ 0.23.4; random
seed 42. The full pipeline, tests and pinned data snapshots (except the GBD file, which IHME
terms do not allow us to redistribute) are available at
https://github.com/maxwellqiu/gbci-forecast and archived at Zenodo,
doi:10.5281/zenodo.24658675 (all versions; the version for this revision is tagged
`v1.1-revision`). The revision-stage analyses are in the package `gbci.rev1`; they import
the frozen model files unchanged (their hashes are checked) and change only the sampler
settings and the parametrisation switch that the frozen code already contains. Without the proposed model the
WHO pipeline runs in about 70 seconds on a laptop CPU; one fit of the proposed model to all
WHO data took about 190 seconds. The pipeline refuses to run the proposed model if its
frozen files differ from the `bayes-frozen` tag, and every non-Bayesian backtest result and
the pre-specified selection were checked to reproduce the run made before the proposed
model was added. Without git metadata (for example, in the archived release) the frozen
files are checked against SHA-256 hashes recorded from the tag. [who/manifest]

## Use of AI tools

*Tool.* Claude Opus 5.5 (Anthropic), a large language model, used through Claude Code, a
command-line assistant that can read, write and run code in the author's local project
folder, between November and December 2026, including the revision. No other generative AI
tool was used, and no image-generating AI was used.

*How it was used.* (1) Code: the assistant wrote and revised most of the analysis code
(data cleaning, models, backtest, evaluation, figures and the revision-stage analyses) and
its unit tests, from specifications given by the author, and ran the pipeline on the
author's computer. (2) Text: it drafted and edited parts of the manuscript, the response to
reviewers and the supporting information. (3) Literature and data: it searched for and
summarised related studies, checked reference metadata, and extracted the data-quality
indicators of the 62 countries from the WHO methods report [@who2026ghemethods]. (4) Study
decisions: it proposed options for analysis and wording; the author decided between them,
and every rule that governs a result (inclusion criteria, selection rule, takeover rule,
convergence criterion, reading rules for the revision-stage analyses) was recorded in the
version-controlled repository before the result was computed.

*How its outputs were checked.* Every code change was run against an automated test suite
(279 tests at revision) that checks the models, the metrics and the decision rules on
synthetic data with known answers. The files defining the proposed model are protected by
SHA-256 hashes, and the pipeline refuses to run if they differ from the frozen version;
non-Bayesian results were checked to reproduce the run made before the proposed model was
added. Every number in the text was checked against the archived output file named in the
author's working draft. Every reference was checked against Crossref or DataCite and read
by the author for the statement it supports. The data-quality table was checked against
the WHO report row by row (45 rows by automated text matching, 17 by hand).

*Parts of the work affected.* Analysis code, tests, figures (produced by that code),
manuscript text, the response to reviewers and the data-quality table. Not affected: the
source data, which come unchanged from the public sources cited. The author takes full
responsibility for the design, the analysis, the interpretation and the content of the
article. The figure and table legends carry a short note referring to this section.
[CHECK: author to confirm the description of the division of work]

# Results

## Which model was most accurate

The proposed Bayesian model gave the most accurate 10-year-ahead forecasts on the WHO test
origins, the primary outcome. Its MASE at h = 10 was 1.84 (95% interval 1.46–2.26),
against 2.36 (1.89–2.90) for ETS, the most accurate pre-specified method on these origins,
and 2.48 (1.88–3.13) for the ensemble, and its 95% intervals covered 94.5% of outcomes
(details in The proposed model on the WHO test origins, below). Its advantage over ETS was statistically supported for absolute error after Holm
adjustment (p = 0.019); its advantage over the ensemble was not (p = 0.067), and with
squared error neither was. These figures come from the revision-stage refits,
all of which met the convergence criterion; the original fits gave a MASE of 1.85. The
leading pre-specified methods could not be separated from one another on accuracy (next
section).

## Forecast accuracy of the pre-specified models (WHO)

Table 1 shows accuracy by horizon. At h = 10 ETS had the lowest MASE (2.62), followed by
the ensemble (2.74), ARIMA (2.83), the random walk (3.14), the MLP (3.17), LightGBM
without (3.28) and with (3.39) the country identifier, drift (4.06) and the linear trend
(7.97). The hybrid scored 2.63 on the same cells. The linear trend was the least accurate
model at every horizon, and its 95% intervals covered only 35.4% of outcomes at h = 10.
Interval coverage separated the leading models more clearly than accuracy did: at h = 10
the ensemble's 95% intervals covered 98.2% of outcomes, against 82.1% for ETS and 84.7%
for ARIMA (Figs 3 and 4). The bootstrap intervals of the leading methods' MASE overlapped
widely (ETS 2.10–3.19, ensemble 2.17–3.37, ARIMA 2.23–3.45). Every error measure at every
horizon, with 95% intervals, is in S7 Table (revision-stage analysis). [who/T1, who/T4,
rev1/accuracy_all]

**Table 1. Accuracy and 95% interval coverage of the pre-specified models, WHO backtest,
all origins (62 countries; 274 cells at h = 10).**

| Model | MASE h=1 | MASE h=5 | MASE h=10 (95% CI) | RMSE h=10 (95% CI) | Cov95 h=1 | Cov95 h=5 | Cov95 h=10 |
|---|---|---|---|---|---|---|---|
| ETS | 0.91 | 1.65 | 2.62 (2.10–3.19) | 3.21 (2.38–4.02) | 0.94 | 0.90 | 0.82 |
| Ensemble | 0.91 | 1.64 | 2.74 (2.17–3.37) | 3.29 (2.34–4.21) | 0.98 | 0.99 | 0.98 |
| ARIMA | 0.95 | 1.66 | 2.83 (2.23–3.45) | 3.57 (2.61–4.58) | 0.94 | 0.92 | 0.85 |
| Random walk | 0.98 | 1.88 | 3.14 (2.57–3.76) | 3.26 (2.58–3.95) | 0.96 | 0.94 | 0.88 |
| MLP | 1.18 | 2.20 | 3.17 (2.63–3.75) | 3.41 (2.89–3.93) | 1.00 | 1.00 | 1.00 |
| LightGBM, no ID | 0.94 | 1.91 | 3.28 (2.69–3.91) | 3.38 (2.80–3.96) | 0.99 | 1.00 | 1.00 |
| LightGBM, ID | 0.94 | 1.96 | 3.39 (2.67–4.14) | 3.49 (2.65–4.29) | 0.98 | 1.00 | 0.99 |
| Drift | 1.01 | 2.12 | 4.06 (3.24–4.94) | 4.29 (3.27–5.28) | 0.95 | 0.93 | 0.90 |
| Linear trend | 4.43 | 5.91 | 7.97 (6.23–9.74) | 6.73 (5.66–7.74) | 0.63 | 0.48 | 0.35 |
| *Hybrid (not a candidate)* | | | 2.63 | | – | – | – |

MASE, mean absolute scaled error (forecast error divided by the country's mean one-year
change before the origin); RMSE, root mean squared error, deaths per 100,000; Cov95, share
of outcomes inside the 95% prediction interval; CI, bootstrap interval over countries
(revision-stage analysis); ETS, exponential smoothing; ARIMA, autoregressive integrated
moving average; MLP, multilayer perceptron; ID, country identifier. All horizons and
measures: S7 Table. AI note: values computed by code written with AI assistance (see Use
of AI tools).

**Fig 3. MASE by forecast horizon, WHO backtest, pre-specified models.** The values, with
95% intervals, are in S7 Table. MASE, mean absolute scaled error. AI note: figure drawn by
code written with AI assistance (see Use of AI tools).
<!-- outputs/who/figures/F2_mase_by_h.png -->

**Fig 4. Empirical coverage of the 80% and 95% intervals by horizon, WHO backtest.** The
dotted line marks nominal coverage. The values are in S7 Table. AI note: figure drawn by
code written with AI assistance (see Use of AI tools).
<!-- outputs/who/figures/F3_coverage.png -->

Under the selection rule, the 5% margin at h = 10 (MASE ≤ 2.754) contained ETS and the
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
origins W = 30 had a lower retrospective Brier score than W = 20 (0.0724 against 0.0881),
and it was the only one below the constant forecast's 0.0748; the window rule does not use
the Brier score, and it played no part in the choice (S1 File). Because the two windows
could not be separated, the whole assessment was repeated with W = 30 (below).

On the three test origins (163 cells at h = 10), the proposed model had the lowest MASE of
all models (1.84), against 2.36 for ETS and 2.48 for the ensemble, and 95% coverage of
0.945, against 0.877 and 0.975 (Table 3). Its MASE was lower than ETS's and the ensemble's
at each test origin separately (2008: 2.12, 2010: 2.01, 2012: 1.35; ensemble 2.86, 2.40 and
2.14; ETS 2.87, 2.33 and 1.84). In the original analysis the fit at the 2012 origin had not converged (maximum
R-hat 3.21); its revision-stage refit met the criterion and gave a MASE of 1.352, against
1.355 for the original fit, so the headline figure does not depend on that fit. Over all
five origins, which include the two it was tuned on, its MASE was 1.86 and its 95% coverage
0.964. [who/T1b_scores_test, rev1/accuracy_test, rev1/takeover_bayes_ladder]

**Table 3. Accuracy at h = 10 on the WHO test origins 2008, 2010 and 2012 (163 cells, the
cells of the takeover comparison).**

| Model | MASE (95% CI) | RMSE (95% CI) | 80% coverage | 95% coverage |
|---|---|---|---|---|
| Proposed (`bayes`), revision-stage refits | 1.84 (1.46–2.26) | 2.56 (1.70–3.34) | 0.804 | 0.945 |
| Proposed (`bayes`), original fits | 1.85 (1.47–2.27) | 2.56 (1.70–3.34) | 0.804 | 0.945 |
| ETS | 2.36 (1.89–2.90) | 3.07 (2.12–3.98) | 0.718 | 0.877 |
| Ensemble | 2.48 (1.88–3.13) | 3.34 (2.13–4.45) | 0.883 | 0.975 |
| MLP | 2.70 (2.24–3.18) | 3.23 (2.47–3.93) | 0.945 | 0.994 |
| ARIMA | 2.77 (2.15–3.43) | 3.69 (2.48–4.92) | 0.761 | 0.865 |
| LightGBM, no ID | 3.01 (2.47–3.57) | 3.31 (2.60–4.00) | 0.914 | 0.994 |
| Random walk | 3.04 (2.49–3.62) | 3.38 (2.51–4.22) | 0.761 | 0.865 |
| LightGBM, ID | 3.09 (2.39–3.79) | 3.55 (2.47–4.56) | 0.926 | 0.988 |
| Drift | 3.79 (3.00–4.61) | 4.36 (3.10–5.55) | 0.748 | 0.933 |
| Linear trend | 7.63 (5.91–9.33) | 6.52 (5.34–7.68) | 0.264 | 0.356 |
| *20-year window (revision-stage analysis)* | | | | |
| Ensemble, 20 years | 2.20 (1.62–2.85) | 3.24 (1.94–4.39) | 0.896 | 0.975 |
| ARIMA, 20 years | 2.45 (1.85–3.14) | 3.29 (2.05–4.40) | 0.601 | 0.798 |
| ETS, 20 years | 2.48 (1.93–3.18) | 3.42 (2.27–4.51) | 0.460 | 0.669 |
| Drift, 20 years | 2.60 (1.91–3.42) | 3.78 (2.42–4.98) | 0.890 | 0.951 |

The 20-year ensemble combines drift, ETS and ARIMA on the last 20 years with LightGBM (ID)
on the full history. This test-origins-only table was added after the first official run,
so that the comparison does not mix in the development origins; it reports the cells the
takeover rule had already compared. Abbreviations as in Table 1. AI note: values computed
by code written with AI assistance (see Use of AI tools).

**Window length (revision-stage analysis).** Fitting the comparators on the same 20-year
window improved the ensemble (MASE 2.48 to 2.20) and ARIMA (2.77 to 2.45) but not ETS
(2.36 to 2.48), whose 95% coverage fell to 0.669 (Table 3). Neither ETS nor the ensemble on
20 years reached the proposed model's 1.84, so under the reading rule fixed in advance the
proposed model's advantage is not mainly due to its window. The window accounts for part of
the gap, however: the 20-year ensemble closed about 44% of its distance to the proposed
model, and the proposed model's advantage over it was not statistically supported (Table 4;
absolute error, Holm p = 0.067; Wilcoxon p = 0.18). With W = 30 the conclusion was the same
(proposed model 1.86; ETS on 30 years 2.39, ensemble on 30 years 2.24).
[rev1/scores_test_h10, rev1/dm_test, rev1/W30 meta_evaluate]

**Tests on the test origins (revision-stage analysis).** Table 4 compares the proposed
model with ETS and the ensemble, and with their 20-year versions, on the three test origins
only. Against ETS and ETS on 20 years its advantage was significant for absolute error
after Holm adjustment (p = 0.019 and 0.012) and by the Wilcoxon test, but not for squared
error (Holm p = 0.09). Against the ensemble and the 20-year ensemble no difference was
significant after adjustment. The original analysis had tested the proposed model only
against the ensemble and over all five origins (squared error p = 0.013, absolute error
p = 0.0014). [rev1/dm_test, who/T2b_dm_bayes]

**Table 4. Country-level DM-type tests of the proposed model (revision-stage refits) on the
WHO test origins, h = 10 (62 countries).** Negative mean difference: the proposed model is
more accurate. Holm adjustment within each loss over six comparisons (these four and the
original fits against ETS and the ensemble, S8 Table).

| Comparator | Loss | Mean loss difference | p (t-test) | p (Holm) | p (Wilcoxon) |
|---|---|---|---|---|---|
| ETS | squared | −2.85 | 0.018 | 0.091 | 0.0010 |
| ETS | absolute | −0.43 | 0.0038 | 0.019 | 0.0018 |
| Ensemble | squared | −5.12 | 0.030 | 0.091 | 0.030 |
| Ensemble | absolute | −0.47 | 0.022 | 0.067 | 0.028 |
| ETS, 20 years | squared | −5.56 | 0.014 | 0.087 | 0.0040 |
| ETS, 20 years | absolute | −0.56 | 0.0020 | 0.012 | 0.0033 |
| Ensemble, 20 years | squared | −5.08 | 0.035 | 0.091 | 0.17 |
| Ensemble, 20 years | absolute | −0.32 | 0.058 | 0.067 | 0.18 |

DM, Diebold–Mariano. Countries share calendar years, so these p values may be too small.
AI note: values computed by code written with AI assistance (see Use of AI tools).

**Takeover decision.** In the original analysis all three criteria were met: MASE 1.848
against the ensemble's 2.479 (limit 1.05 × 2.479); 95% coverage 0.945 (distance 0.005 from
0.95) against 0.975 (distance 0.025); and a retrospective Brier score of 0.1122 against
0.1140 (156 samples). The proposed model therefore became the main WHO model. Judged again
on the revision-stage refits, with the rule unchanged, the decision was the same (Table 5,
first row): MASE 1.844, coverage 0.945 and Brier score 0.1122. The ensemble remains the
pre-specified selection and is reported as a sensitivity analysis. The MASE and coverage
margins were large; the Brier margin was 0.0018, with almost completely overlapping
bootstrap intervals (next section). [who/selection.json, rev1/takeover_bayes_ladder]

The decision was not robust to the choice of test origins (Table 5, post hoc). Without the
2008 origin, and with the 2010 origin alone, the proposed model undercovered (0.934 and
0.927) by more than the ensemble overcovered (0.962 and 0.964), so the coverage criterion
failed. MASE and the Brier score favoured the proposed model in every subset, so coverage
is the only criterion that ever decided the outcome, and its comparator is an interval that
is not that of a distribution (see Model selection rule). With W = 30 the takeover was also
met on the three test origins (MASE 1.858, coverage 0.969, Brier 0.1135, against 2.479,
0.975 and 0.1140), but in the post hoc subsets the Brier criterion failed without 2010 and
with 2012 alone. [rev1/takeover_bayes_ladder, W20 and W30]

**Table 5. Takeover criteria on the WHO test origins, revision-stage refits (W = 20).**
Only the first row is the decision; the other rows were computed post hoc.

| Origins | Cells | MASE proposed / ensemble | 95% coverage proposed / ensemble | Brier proposed / ensemble | All three met |
|---|---|---|---|---|---|
| 2008, 2010, 2012 (decision) | 163 | 1.844 / 2.479 | 0.945 / 0.975 | 0.1122 / 0.1140 | yes |
| 2010, 2012 | 106 | 1.696 / 2.277 | 0.934 / 0.962 | 0.1230 / 0.1249 | no (coverage) |
| 2008, 2012 | 108 | 1.757 / 2.519 | 0.954 / 0.981 | 0.0986 / 0.1012 | yes |
| 2008, 2010 | 112 | 2.068 / 2.633 | 0.946 / 0.982 | 0.1150 / 0.1160 | yes |
| 2008 only | 57 | 2.120 / 2.855 | 0.965 / 1.000 | 0.0924 / 0.0941 | yes |
| 2010 only | 55 | 2.015 / 2.403 | 0.927 / 0.964 | 0.1379 / 0.1383 | no (coverage) |
| 2012 only | 51 | 1.352 / 2.142 | 0.941 / 0.961 | 0.1058 / 0.1094 | yes |

The original fits gave the same decisions in every row (S8 Table). AI note: values
computed by code written with AI assistance (see Use of AI tools).

## Retrospective GBCI check (WHO)

Few countries met the target in the past. On the test origins 17 of 156 country–origin
samples (11%) were on track ten years later; on the development origins 8 of 107 (7.5%).
No model's probabilities beat the base-rate forecast (Table 6, Fig 5). The lowest test
Brier score was the linear trend's (0.109), which is the score of always forecasting "not
on track" (17/156 = 0.109), and no model scored lower than that constant forecast. The same
held on the development origins: the proposed model (0.088) and the ensemble (0.090) both
scored above the constant forecast (8/107 = 0.075). All bootstrap intervals overlapped. The
ensemble never predicted "on track" on the test origins; the proposed model did so 11
times, 2 of them correctly. In the highest calibration bin (p > 0.5) the proposed model's
mean probability was 0.597 and 2 of its 11 samples were on track. All splits and
calibration bins are in S1 Table. [who/T9, who/T9b]

*(Revision-stage analysis.)* A Brier score close to the constant forecast's does not show
that probabilities carry no information when only one sample in ten is positive, so we
separated ranking from calibration. On the test origins only the proposed model ranked
samples better than chance: its AUC was 0.68 (95% interval 0.53–0.85), against 0.48
(0.26–0.76) for the ensemble and 0.54 (0.31–0.77) for ETS, and every other model's
interval included 0.5 (Table 6). This did not hold with W = 30, where its test AUC was 0.63
(0.44–0.84). On the development origins the proposed model's AUC was 0.72 (0.57–0.85),
but LightGBM without identifier, which ranked no better than chance on the test origins,
reached 0.91 (0.76–0.99), so no model ranked well on both sets of origins except,
narrowly, the proposed model at W = 20. In the Brier decomposition the
proposed model had the highest resolution among the main models on the test origins
(0.0034, against 0.0003 for the ensemble and 0.0024 for ETS), but a worse reliability
(0.022 against 0.013), so its probabilities ranked samples but were too high. Of the
samples called on track, 18% (2 of 11) were on track for the proposed model and 27%
(3 of 11) for ETS, against a base rate of 11%; neither difference was significant
(one-sided Fisher p = 0.34 and 0.10). With 17 positives these estimates are imprecise:
no model showed demonstrable skill in predicting which countries would meet the target, but
the data cannot exclude a modest ability of the proposed model to rank them.
[rev1/skill W20 and W30]

**Table 6. Retrospective GBCI check, WHO test origins (156 samples, 17 on track).** A
sample is called on track if p ≥ 0.5.

| Model | TP | FP | TN | FN | Sensitivity | Specificity | Brier (95% CI) | AUC (95% CI) |
|---|---|---|---|---|---|---|---|---|
| Proposed (`bayes`) | 2 | 9 | 130 | 15 | 0.12 | 0.94 | 0.112 (0.065–0.168) | 0.68 (0.53–0.85) |
| Ensemble | 0 | 0 | 139 | 17 | 0.00 | 1.00 | 0.114 (0.068–0.170) | 0.48 (0.26–0.76) |
| ETS | 3 | 8 | 131 | 14 | 0.18 | 0.94 | 0.122 (0.070–0.188) | 0.54 (0.31–0.77) |
| ARIMA | 1 | 5 | 134 | 16 | 0.06 | 0.96 | 0.117 (0.067–0.177) | 0.49 (0.29–0.74) |
| Random walk | 0 | 1 | 138 | 17 | 0.00 | 0.99 | 0.123 (0.070–0.181) | 0.42 (0.26–0.57) |
| Drift | 0 | 2 | 137 | 17 | 0.00 | 0.99 | 0.124 (0.068–0.187) | 0.45 (0.30–0.62) |
| LightGBM, ID | 1 | 0 | 139 | 16 | 0.06 | 1.00 | 0.141 (0.107–0.183) | 0.46 (0.31–0.66) |
| LightGBM, no ID | 0 | 0 | 139 | 17 | 0.00 | 1.00 | 0.135 (0.104–0.172) | 0.51 (0.40–0.63) |
| MLP | 0 | 0 | 139 | 17 | 0.00 | 1.00 | 0.130 (0.100–0.166) | 0.55 (0.44–0.67) |
| Linear trend | 0 | 0 | 139 | 17 | 0.00 | 1.00 | 0.109 (0.046–0.185) | 0.36 (0.19–0.63) |

TP, FP, TN, FN: true and false positives and negatives; Brier, mean squared difference
between probability and outcome (lower is better); AUC, area under the ROC curve (0.5 = no
ranking ability; revision-stage analysis). Intervals: bootstrap over countries. The
proposed model's row is for the original fits; the revision-stage refits gave Brier 0.112
and AUC 0.68 (0.53–0.85). Brier decomposition and development origins: S1 Table. AI
note: values computed by code written with AI assistance (see Use of AI tools).

**Fig 5. Calibration of retrospective on-track probabilities, WHO backtest.** Mean
predicted probability against the observed share of samples on track, by probability bin,
for development, test and all origins (original fits). Point area is proportional to the
number of samples; the dotted line marks perfect calibration. AI note: figure drawn by
code written with AI assistance (see Use of AI tools).
<!-- outputs/who/figures/F9_retro_calibration.png -->

## Convergence of the proposed model

In the original analysis several fits missed the convergence target (Table 7). The worst
was the test origin 2012 (maximum R-hat 3.21 at Thailand's slope-noise scale, 116
parameters above 1.01, minimum effective sample size 2, one divergent transition). The
main WHO projection fit had a maximum R-hat of 1.137 (Georgia's slope-noise scale) and 137
parameters above 1.01; by the per-country flag only 2 of 62 countries converged, and none
of the countries on track. The development fits and the test fit at 2010 met the target.
Every Eurostat fit missed it, with 1, 61 and 7 divergent transitions at the origins 2018,
2019 and 2020. [who, gbd, eurostat and cross bayes_diagnostics]

*(Revision-stage analysis.)* Under the stricter criterion every backtest fit converged
(Table 7): those at 2008 and 2010 at level 1, and those at 2004, 2006 and 2012 at level 3.
At level 1 their only failure had been one or two divergent transitions; every R-hat was
at most 1.003 and every ESS at least 2,378. The main projection fit did not converge at any
level. At level 1 the maximum rank-normalised R-hat was 1.028 and the minimum bulk ESS 150,
23 of 326 parameters failed, and there were 2 divergent transitions. Sampling the level-
and slope-noise scales centred (level 2) made it worse (1,818 divergent transitions), and
a dense mass matrix with smaller steps (level 3) did not repair it (maximum R-hat 1.040, 75
divergent transitions). The failing parameters were mainly the noise scales of a few
countries, above all Georgia and Thailand, and the scales shared by all countries. As
fixed in advance, no further tuning was done. The main projection therefore uses the
level-1 fit, the one with the fewest divergent transitions; it is the same fit as the
post-freeze long-chain refit of the original analysis. In it 51 of 62 countries met the
per-country criterion, including Armenia, Switzerland and Denmark but not Kazakhstan or
Georgia, and the baseline level $\mu_{c,2020}$ had R-hat at most 1.005 in every country.
The W = 30 fits behaved in the same way: every backtest fit converged, and the projection
fit did not. [rev1/ladder_*, rev1/diag_rank_*, rev1/derived_project]

**Table 7. Convergence of the fits of the proposed model.** Original analysis: split R-hat
(target ≤ 1.01) and ESS as computed by NumPyro; countries converged: none of the country's
own parameters has R-hat > 1.01. Revision-stage refits: rank-normalised R-hat ≤ 1.01, bulk
and tail ESS ≥ 400 for every parameter; failing parameters fail any of these; min ESS is
the smaller of bulk and tail; countries converged: all of the country's own parameters
pass.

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
| *Revision-stage refits, W = 20 (level reached)* | | | | | |
| WHO, origins 2004, 2006, 2012 (level 3) | 1.001–1.003 | 0 | 1,931 | 0 | – |
| WHO, origins 2008, 2010 (level 1) | 1.001–1.003 | 0 | 2,378 | 0 | – |
| WHO, main projection, level 1 (main fit) | 1.028 (σ_level, GEO) | 23 | 150 | 2 | 51 of 62 |
| WHO, main projection, level 2 | 1.063 | – | 29 | 1,818 | – |
| WHO, main projection, level 3 | 1.040 (scale of σ_level) | 31 | 79 | 75 | – |
| *Revision-stage refits, W = 30* | | | | | |
| WHO, all five origins (levels 1 and 3) | 1.001 | 0 | 3,087 | 0 | – |
| WHO, main projection, level 1 | 1.029 (σ_slope, THA) | 27 | 81 | 0 | 46 of 62 |
| WHO, main projection, level 3 | 1.047 (scale of σ_slope) | 16 | 79 | 156 | – |

ESS, effective sample size; σ_level, σ_slope, level- and slope-noise scales; GEO, Georgia;
THA, Thailand. Rows above the revision-stage rows are the original analysis; the "long
chains" row is the same fit as the revision-stage level-1 projection fit. Diagnostics for
every parameter: S2 Table and S2 File. AI note: values computed by code written with AI
assistance (see Use of AI tools).

## Which countries are on track (WHO)

With the main fit, 5 of the 62 countries had an on-track probability of at least 0.5 for
2030 (Kazakhstan 0.91, Georgia 0.63, Armenia 0.60, Switzerland 0.56, Denmark 0.54) and 4
for 2040 (Kazakhstan 0.81, Armenia 0.55, Denmark 0.53, Georgia 0.51). Israel was at the
threshold in 2030 (0.494, and 0.503 in the original fit). The median probability was 0.11
for 2030 and 0.06 for 2040. The median projected rate was 0.87 times the 2020 baseline in
2030 (interquartile range 0.83–0.99), against a target of 0.776, and 0.76 in 2040
(0.70–0.97), against 0.603. Median 2040 probabilities were 0.06 in high-income and 0.01 in
upper-middle-income countries (Figs 6 and 7). With the pre-specified ensemble, 5 countries
were on track for 2030 (Kazakhstan 0.87, Switzerland 0.76, Georgia 0.59, Israel 0.59,
Armenia 0.54) and 2 for 2040 (Kazakhstan 0.79, Switzerland 0.60), with median
probabilities of 0.17 and 0.11. Its median projected 2030 rate was 0.91 times its 2020
baseline (interquartile range 0.85–1.00), and its median 2040 probabilities were 0.14 in
high-income and 0.04 in upper-middle-income countries. The probabilities for every country
are in S3 Table. [rev1/who_L1 T3_assessment_project, who/T3_assessment_preregistered,
who/groups]

**Fig 6. Probability of being on track for the 2040 target by region, WHO, main model.**
AI note: figure drawn by code written with AI assistance (see Use of AI tools).
<!-- outputs/rev1/who_main/figures/F4_prob_by_group.png -->

**Fig 7. Fan charts for six countries, main model, with 80% and 95% bands and the 2040
on-track probability.** AI note: figure drawn by code written with AI assistance (see Use
of AI tools).
<!-- outputs/rev1/who_main/figures/F5_fan_charts.png -->

**Data quality of the on-track countries (revision-stage analysis).** WHO rated the
cause-of-death registration data of 47 of the 62 countries as high quality, 13 as medium
and 2 as low, and did not use the registration data of 9 for its own estimates (S3 Table).
The countries most likely to be on track are not those with the most secure data (Table
8). Kazakhstan, the most likely in every analysis, has data rated high quality, but WHO
excluded them from its estimates because the cause-of-death pattern they implied was
implausible. Georgia's data are of medium quality, with usability as low as 30% in
some years. Armenia and Georgia enter the analysis only through gap
filling, and neither Kazakhstan nor Georgia met the per-country convergence criterion.
Only Switzerland and Denmark in 2030, and Denmark in 2040, are on track with registration
data that are rated high quality, used by WHO and free of gap filling; Israel, which meets
these conditions too, is at the threshold in 2030. Restricted to the 34 countries that meet
all three conditions, the counts are 2 for 2030 and 1 for 2040. [rev1/data_quality]

**Table 8. Data quality and convergence of the countries on track, or at the threshold,
in the main WHO analysis.**

| Country | p 2030 / 2040 | WHO quality rating | Usability (%) | Data used by WHO | Years gap-filled | In sample without filling | Converged (main fit) |
|---|---|---|---|---|---|---|---|
| Kazakhstan | 0.91 / 0.81 | high | 79–90 | no (implausible cause pattern) | 3 | yes | no |
| Georgia | 0.63 / 0.51 | medium | 30–89 | yes | 7 | no | no |
| Armenia | 0.60 / 0.55 | high | 80–95 | yes | 4 | no | yes |
| Switzerland | 0.56 / 0.42 | high | 84–88 | yes | 0 | yes | yes |
| Denmark | 0.54 / 0.53 | high | 82–86 | yes | 0 | yes | yes |
| Israel | 0.49 / 0.37 | high | 77–83 | yes | 0 | yes | yes |

p, probability of being on track; quality rating and usability (completeness of
registration × share of deaths with a usable cause; range over years) as published by WHO for the Global Health Estimates 2023
[@who2026ghemethods]; converged, all of the country's own parameters met the revision-stage
criterion. AI note: the WHO indicators were extracted with AI assistance and checked by
hand against the WHO report; values computed by code written with AI assistance (see Use
of AI tools).

**Table 9. Number of countries on track and agreement with the main analysis, WHO.**

| Analysis | On track 2030 | On track 2040 | Same call 2030 / 2040 | Kappa 2030 / 2040 |
|---|---|---|---|---|
| Main (proposed model, level-1 fit) | 5 | 4 | – | – |
| Original fit (frozen settings) | 6 | 4 | 98% / 100% | 0.90 / 1.00 |
| W = 30, level-1 fit (revision-stage) | 5 | 3 | 97% / 98% | 0.78 / 0.85 |
| Pre-specified selection (ensemble) | 5 | 2 | 97% / 94% | 0.78 / 0.30 |
| Pre-specified second-best (ETS) | 7 | 7 | 97% / 92% | 0.82 / 0.50 |
| Data up to 2019 only | 1 | 1 | 94% / 95% | 0.31 / 0.38 |
| 2020–21 interpolated | 4 | 3 | 98% / 98% | 0.88 / 0.85 |
| No gap filling (48 shared countries) | 4 | 2 | 98% / 100% | 0.85 / 1.00 |
| High-quality data only (34 countries) | 2 | 1 | – | – |

Same call: share of countries with the same on/off-track call (p ≥ 0.5) as the main
analysis. Kappa: Cohen's kappa. The sensitivity analyses of rows 4–8 use the frozen
sampler settings. High-quality data: rated high quality, used by WHO and not gap-filled.
AI note: values computed by code written with AI assistance (see Use of AI tools).

The on-track calls were fragile (Table 9, Fig 8). The high agreement percentages mostly
reflect the many countries that are off track in every analysis. With data up to 2019 only,
Denmark alone was on track, in both years, so the other calls depend on data from 2020
onwards. Interpolating 2020–21 removed Georgia in both years. Without gap filling Armenia
and Georgia leave the analysis. Against the ensemble, the main fit added Denmark and
dropped Israel in 2030, and added Armenia, Denmark and Georgia and dropped Switzerland in
2040. With W = 30, Armenia dropped out in both years (2030: 0.48) and Israel entered in
2030 (0.56), giving 5 and 3 countries. The country-level results of every sensitivity analysis are in
S4 Table. [rev1/who_L1 T3b_agreement, who/T3_assessment_pre2020]

**Fig 8. Sensitivity of the 2040 on-track probabilities.** Main model against the
pre-specified second-best model, data up to 2019, 2020–21 interpolated and no gap
filling. Grey lines mark the 0.5 threshold. AI note: figure drawn by code written with AI
assistance (see Use of AI tools).
<!-- outputs/rev1/who_main/figures/F6_sensitivity.png -->

**Sensitivity of the pre-specified selection.** The same sensitivity analyses applied to
the pre-specified ensemble, compared with the ensemble's own main assessment, gave the
results of the pre-specified analysis (Table 10). With data up to 2019 only, no country was
on track in either year, so every on-track call of the ensemble depends on data from 2020
onwards. With ETS, Belgium and Denmark joined in 2030, and Armenia, Belgium, Denmark, Israel
and Latvia in 2040. Interpolating 2020–21 removed only Georgia in 2030. Without gap
filling, Armenia and Georgia leave the analysis. These tables are identical to those of the
run made before the proposed model was added.
[who/T3b_preregistered_agreement, who/T3_preregistered_pre2020,
who/T3_preregistered_covid_interp, who/T3_preregistered_nofill]

**Table 10. Number of countries on track and agreement with the ensemble's main assessment,
WHO, pre-specified selection.**

| Analysis | On track 2030 | On track 2040 | Same call 2030 / 2040 | Kappa 2030 / 2040 |
|---|---|---|---|---|
| Pre-specified selection (ensemble) | 5 | 2 | – | – |
| Second-best model (ETS) | 7 | 7 | 97% / 92% | 0.82 / 0.42 |
| Data up to 2019 only | 0 | 0 | 92% / 97% | 0.00 / 0.00 |
| 2020–21 interpolated | 4 | 2 | 98% / 100% | 0.88 / 1.00 |
| No gap filling (48 shared countries) | 3 | 2 | 100% / 100% | 1.00 / 1.00 |

AI note: values computed by code written with AI assistance (see Use of AI tools).

**Original fit, seeds and sampler settings.** The original fit, with the frozen sampler
settings, differed from the main fit only in Israel's 2030 call, and no probability
differed by more than 0.014 (median 0.002). Refits of the frozen settings with seeds 1 and
2 gave 5 countries on track for 2030 and 3 for 2040 (Table 11); between seeds the
probabilities of countries on track under any seed varied by at most 0.021 (Georgia 2030),
and the counts changed only for countries at the threshold, Israel in 2030 (0.503, 0.490,
0.488) and Georgia in 2040 (0.517, 0.4998, 0.497). The level-3 refit, with 75 divergent
transitions, gave the same calls as the main fit (5 and 4); no probability differed from
the main fit by more than 0.006. Agreement between runs does not prove that the sampler
explored the whole posterior, but it shows that the reported probabilities are not an
artefact of one run. Country-level results are in S5 Table.
[who/T3_bayes_seed_sensitivity, who/T3_bayes_longchain, rev1/T3_assessment_project]

**Table 11. On-track counts and convergence across fits of the main WHO projection.**

| Fit | On track 2030 / 2040 | Countries converged | On track and converged, 2030 / 2040 |
|---|---|---|---|
| Level 1, seed 42 (main; same as the original long-chain refit) | 5 / 4 | 51 of 62 | 3 / 2 |
| Level 3 (revision-stage) | 5 / 4 | 45 of 62 | 2 / 1 |
| Original fit, seed 42 | 6 / 4 | 2 of 62 | 0 / 0 |
| Original settings, seed 1 | 5 / 3 | 5 of 62 | 0 / 0 |
| Original settings, seed 2 | 5 / 3 | 1 of 62 | 0 / 0 |
| W = 30, level 1 (revision-stage) | 5 / 3 | 46 of 62 | 3 / 1 |

Countries converged: revision-stage criterion for the level-1 and level-3 fits; split
R-hat ≤ 1.01 for every own parameter for the original fits. The seed refits were added
after the convergence results of the test run were seen. AI note: values computed by code
written with AI assistance (see Use of AI tools).

## Required annual decline

From their latest data year, the median WHO country needs its rate to fall by 2.92% per
year to reach the 2030 target and by 2.69% per year to reach the 2040 target (Fig 9). The
median recent trend was a decline of 1.34% per year, and 15 countries' rates rose over
their last 10 observed years. The median shortfall against the 2040 requirement was 1.47
percentage points per year. In 9 countries (Armenia, Belgium, Croatia, Estonia, Georgia,
Israel, Kazakhstan, Luxembourg, Switzerland) the recent decline matched or exceeded the
2040 requirement; for 2 of them (Croatia, Kazakhstan) the whole 95% interval of the recent
trend did. Georgia's current rate was already below its 2030 target. GBD data were further
off: a median requirement of 4.03% per year to 2030 and 3.13% per year to 2040, a median
recent rise of 0.82% per year (133 of 201 countries rising), a median shortfall of 3.94
points per year to 2040, and 6 countries meeting the 2040 requirement. Values for every
country are in S6 Table. These figures are the same, to the precision shown, with the
original fit's baselines. [rev1/who_L1 T8_required_decline, who/T8, gbd/T8]

**Fig 9. Recent annual change against the change required for the 2040 target, WHO.**
Dots: least-squares annual change over the last 10 observed years, with 95% confidence
interval. Crosses: annual change required from the latest data year to reach the main
model's 2040 target. Countries grouped by region. AI note: figure drawn by code written
with AI assistance (see Use of AI tools).
<!-- outputs/rev1/who_main/figures/F8_required_vs_recent.png -->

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
GBD had no on-track country, so kappa was 0 (Fig 10). [cross/T7]

**Fig 10. WHO against GBD 2040 on-track probability for the 62 shared countries, each
dataset's pre-specified selected model.** AI note: figure drawn by code written with AI
assistance (see Use of AI tools).
<!-- outputs/cross/F7_who_vs_gbd_p.png -->

**Post hoc, same model on both datasets.** Holding the model fixed raised the correlation
but did not reconcile the calls (Table 12). With the ensemble, Switzerland and Kazakhstan
were on track with WHO data and Armenia with GBD data, with no country in common
(kappa −0.02). With the proposed model the correlation was highest (r = 0.69), but 4
countries were on track with WHO data (Kazakhstan, Armenia, Denmark, Georgia) and none
with GBD data, so kappa was 0. The GBD-side fit of the proposed model converged for all
62 countries; the WHO-side fit is the original projection fit (the main level-1 fit gives
the same 4 countries). With LightGBM trained on the 62 shared countries, the median
projected 2040 rate was 0.89 (WHO) and 0.88 (GBD) times baseline. When LightGBM was
trained on all 201 GBD countries, as in the main GBD analysis, its median projection for
the same 62 countries was 1.06 times baseline. Pooling with countries whose rates are
rising therefore flattened the projections of countries whose rates are falling.
[cross/T7b_same_model, gbd/T3_assessment_main]

**Table 12. WHO against GBD 2040 assessment with the model held fixed (post hoc; 62 shared
countries).**

| Model | r | On track WHO / GBD | Kappa | Median 2040 rate / baseline, WHO / GBD |
|---|---|---|---|---|
| Ensemble | 0.44 | 2 / 1 | −0.02 | 0.87 / 0.91 |
| LightGBM, no ID | 0.31 | 0 / 0 | 1.00 | 0.89 / 0.88 |
| Proposed (`bayes`) | 0.69 | 4 / 0 | 0.00 | 0.76 / 0.84 |

r, Pearson correlation of the 2040 probabilities; kappa, Cohen's kappa of the calls. AI
note: values computed by code written with AI assistance (see Use of AI tools).

# Discussion

## Principal findings

The proposed hierarchical Bayesian model forecast national female breast-cancer mortality
ten years ahead more accurately than nine established methods on held-out WHO origins
(MASE 1.84, against 2.36 for ETS and 2.48 for the ensemble), with 95% intervals close to
nominal coverage. Its advantage over ETS was statistically supported for absolute error;
its advantage over the ensemble, and over an ensemble refitted on the same 20-year window,
was not. A linear trend in the log rate, the method behind several earlier projections
including our own, was the least accurate method at every horizon, and its 95% intervals
covered only about a third of outcomes ten years ahead.

Most countries are not on the GBCI path. From its latest data year the median country
needs its rate to fall by 2.7% a year to reach the 2040 target, twice the 1.3% a year by
which it fell over the last decade, and the rates of 15 of the 62 countries rose. With the
proposed model 5 countries are on track for 2030 and 4 for 2040, and the median country's
probability of reaching the 2040 target is about 0.06. This aggregate conclusion held with
every model, in every sensitivity analysis and on the GBD data.

Which countries are on track could not be determined reliably. Over ten years, no model's
probabilities predicted which countries would meet a 2.5% annual decline better than the
base rate. The proposed model ranked countries better than chance on the test origins, but
not with W = 30 and not consistently across origins. The calls changed with the model,
almost disappeared when data from 2020 onwards were excluded, depended on gap filling for
two countries and differed between WHO and GBD data. The countries with the highest
probabilities have the least secure data: WHO does not use Kazakhstan's registration data,
Georgia's are of medium quality, Armenia and Georgia are in the sample only through gap
filling, and Kazakhstan and Georgia did not meet the convergence criterion. Only
Switzerland and Denmark for 2030, and Denmark for 2040, are on track with registration
data that are rated high quality, used by WHO and complete.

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

## Pooling, window length and the choice of model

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

The original version of this article attributed the proposed model's accuracy to its
partial pooling. The comparison with methods fitted on the same window shows that this was
too strong. The proposed model uses only each country's last 20 years, and refitting the
ensemble on the same window closed about 44% of its gap to the proposed model, leaving a
difference that was not statistically significant. Neither ETS nor the ensemble matched
the proposed model on a 20- or 30-year window, so the window is not the whole
explanation, but part of the advantage comes from discounting older years, whose trends
may no longer apply, rather than from the model's structure. For GBCI monitoring the choice
of window may matter as much as the choice of model.

## What the convergence results mean for the conclusions

In the original analysis several fits of the proposed model missed the convergence target,
including the test fit at the 2012 origin and the main projection fit. In the revision
every backtest fit converged under a stricter criterion, and the test MASE changed from
1.848 to 1.844, so the accuracy results and the takeover decision rest on converged fits.
The main projection fit did not converge under any of the three sampler settings fixed in
advance, and we report it as not converged. Three observations bear on how much this
matters.

First, the parameters that failed are the noise scales of a few countries. In a short
series, level noise and slope noise can partly substitute for each other, so these scales
are weakly identified; sampling them centred, a standard remedy, made the sampling worse.
Second, the on-track probabilities were stable across every fit we ran. The probabilities
of countries on track differed by at most 0.021 between seeds, by at most 0.014 between the
original fit and the main fit, and by at most 0.006 between the level-1 and level-3 refits.
These differences are smaller than the distance from the 0.5 threshold for every
on-track country except Israel (2030) and Georgia (2040), whose calls should be read as
undetermined. Third, the convergence failures are concentrated at the top of the list:
Kazakhstan and Georgia did not converge even with the longest chains, whereas Armenia,
Switzerland and Denmark did. Agreement between runs does not prove that the sampler
explored the whole posterior, so the probabilities of Kazakhstan and Georgia should be
read with this in mind. The aggregate conclusion, that most countries are off track, does
not depend on them: the pre-specified ensemble and ETS lead to it as well, and the
required-decline comparison uses the model only through the 2020 baseline, whose R-hat was
at most 1.005 in every country.

## Implications for GBCI monitoring

Five practical points follow. First, linear extrapolation of the log rate should not be
used to judge progress towards the target: in our backtest it was both the least accurate
and the most overconfident method. Second, the most robust and most useful summary for
monitoring is the comparison between the annual decline a country needs from its latest
data year and the decline it has achieved recently. It depends on a model only through the
2020 baseline, its median changed by less than 0.01 percentage points between fits, and it
shows directly how far each country is from the path (Fig 9). Third, a country's
probability of being on track should be reported with its uncertainty and its sensitivity
to the model, the data period and the data source, not as an on/off call: for the
countries near the top of our list, the call changed in almost every sensitivity analysis.
Fourth, a country called on track should be checked for the quality of its registration
data before the call is used, because an apparent rapid decline can come from changes in
registration. Fifth, probabilities of meeting the target should themselves be checked
against past outcomes, and the countries that appear on track should be re-assessed as
further post-pandemic data are released, because the years from 2020 onwards carry much of
their signal.

## Limitations

This study has several limitations. First, we modelled all-age age-standardised rates.
Without age-specific data we cannot separate period effects from cohort effects or from
changes in the age structure inside the standardised rate. The rates also depend on the
standard population: WHO has announced a revised standard for 2026–2050 [@who2026stdpop],
and rates on that standard are not comparable with ours, although the target is a relative
decline within each country rather than a level.

Second, the proposed model was proposed after the pre-specified analysis, and its design
was informed by that analysis. When it was designed and the takeover rule was set, the
pre-specified backtest results of the other models, including those on the later test
origins, were already known. The model itself was tuned only on the 2004 and 2006 origins
and was not fitted to a test origin before the freeze, so the test comparison is out of
sample for the proposed model; but it is pre-committed, not blind, and is not a blind
comparison with the ensemble.

Third, the takeover is fragile. It depends on which test origins are included, and
coverage is the only criterion that ever decided it, with the ensemble's coverage measured
on an interval whose bounds are averages rather than quantiles of a distribution. The
Brier margin is small relative to its bootstrap interval. The window W = 20 was chosen
over W = 30 by a margin within Monte Carlo variation; W = 30 gave the same takeover
decision and on-track lists that differed by one or two countries. On GBD the proposed
model had a worse retrospective Brier score than the GBD selection, and on Eurostat it was
slightly less accurate than LightGBM and undercovered (80% coverage 0.68).

Fourth, the main projection fit of the proposed model did not meet the convergence
criterion under any of the three sampler settings fixed in advance, and Kazakhstan and
Georgia, two of the countries on track, were among the 11 countries whose own parameters
did not converge. Their probabilities were stable across runs, but stability does not
prove that the posterior was fully explored. The GBD and Eurostat fits were not refitted
at revision, and every Eurostat fit had divergent transitions. Convergence diagnostics of
predicted rates are not informative here, because the predictions include independent
observation noise that makes chains look alike, so we did not use them as evidence of
convergence.

Fifth, the Gaussian approximation and the fixed baseline apply to the pre-specified
models, including the ensemble sensitivity analysis and the main GBD model. For these, the
on-track probabilities assume a Gaussian predictive distribution on the log scale whose
width is taken from the 95% interval, and the 2020 baseline is a model prediction treated
as fixed, so the probabilities are somewhat too confident. The proposed model avoids both
approximations but relies on its own assumptions: Gaussian noise on the log scale, a
common damping factor and a 20-year window. Its baseline is also defined differently from
that of the other models, and for countries with data for 2020–21 it is informed by those
years.

Sixth, the projections extend up to 22 years ahead, beyond the 10-year main backtest and
the 15-year supplementary one; the supplementary backtest did not include the proposed
model. For the global models, intervals beyond ten steps were extended by a √h rule that
the backtest does not test.

Seventh, inclusion required 30 years of registration data but did not consider their
quality. The WHO results therefore describe 62 mostly high-income and upper-middle-income
countries, and the low-income countries where GBD estimates the highest mortality are
represented only in the GBD validation. Within the sample, WHO does not use the
registration data of 9 countries, including Kazakhstan, the country most likely to be on
track. An apparent rapid decline in a registration series may reflect a change in how
deaths are registered or coded, such as falling completeness or a rising share of deaths
assigned to ill-defined causes, rather than a fall in breast-cancer mortality
[@mikkelsen2015; @phillips2014]. Our data cannot distinguish the two, so the on-track calls
of countries with less secure data should be treated as unconfirmed. We report data
quality next to the results instead of excluding countries, because the backtest that
chose the model was run on this sample.

Eighth, the Diebold–Mariano-type tests treat countries as independent, although countries
share calendar years, so the reported p values may be too small; the tests restricted to
the test origins rest on only three origins.

Ninth, gap filling created two of the five 2030 on-track countries, and every on-track
call except Denmark's depended on data from 2020 onwards, a period affected by COVID-19;
with the pre-specified ensemble, every on-track call did.

Finally, several analyses were added after results were seen and should be read as
exploratory: the same-model comparison of WHO and GBD (Table 12), the takeover by origin
subset (Table 5, all rows but the first), the seed refits and the long-chain refit
(Table 11), the baseline-level R-hat, and the test-origins-only accuracy table (Table 3),
which was added after the first official run. The revision-stage analyses were requested
by reviewers after all results were known. Their criteria and reading rules were written
down before they were run, but they too are not blind.

## Future work

Age-specific forecasts would separate the effects of screening, treatment and cohort
changes. The proposed model could be extended with covariates, such as screening coverage
or human development, and with a joint model of registration data and modelled estimates,
which would allow the WHO analysis to include countries with shorter registration series.
The worst R-hat values were in the noise-scale parameters of a few countries (Georgia and
Thailand). Sampling these scales centred made the sampling worse, so a different
parametrisation, or more informative priors on those scales tested on new data, may be
needed before the model is used for monitoring. A joint model of the registration series
and an indicator of registration quality would let the data-quality concerns above enter
the probabilities directly.
Finally, the retrospective check should be repeated as more years of data accumulate; with
so few countries meeting the target in the past, it has little power to distinguish
models.

# Conclusions

Most of the 62 countries with long WHO registration series are not on track for the GBCI
target: the median annual decline they need from now is about twice the median decline of
the past decade. A hierarchical Bayesian trend model forecast their mortality ten years
ahead more accurately than nine established methods on held-out origins, although part of
its advantage came from using only the last 20 years, and its advantage over an
equal-weight ensemble was not statistically significant. No model forecast reliably which
countries would meet the target; the list of on-track countries changed with the model, the
data period and the data source, and the countries at the top of the list have the least
secure data. GBCI monitoring should therefore lead with each country's required against
recent decline, report on-track probabilities with their sensitivity analyses and the
quality of the underlying data, and not rest on a single list of countries.

# Data availability statement

The code, tests and the data snapshots used (WHO Mortality Database rates as published by
Our World in Data, the World Bank country classification and Eurostat table
`hlth_cd_asdr2`) are available at https://github.com/maxwellqiu/gbci-forecast and archived
at Zenodo, doi:10.5281/zenodo.24658675 (version `v1.1-revision`). The same Zenodo record
holds the analysis outputs of the run reported here, including the revision-stage
analyses (all tables, figures and diagnostics), except three files that contain the GBD
input series. The WHO data-quality indicators are from a public WHO report
[@who2026ghemethods] and are included in the repository. The WHO/Our World in Data and Eurostat data are publicly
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

**S2 File. Revision-stage analyses.** The analysis plan for the revision, with the
convergence criterion, the escalation of sampler settings and the reading rules written
down before the analyses were run; the escalation record of every refit; the extraction of
the WHO data-quality indicators; the window comparators; the full W = 30 assessment; and
the countries in the analysis without gap filling. (`paper/S2_File.md`)

**S1 Table. Retrospective GBCI check, all models, splits and calibration bins.** Including
(revision-stage) the AUC with bootstrap interval, the Brier-score decomposition and the
positive predictive value, for the original fits, the revision-stage refits and the
window comparators, W = 20 and W = 30. (`outputs/{who,gbd}/tables/T9_retro_scores.csv`,
`T9b_retro_calibration.csv`, `outputs/rev1/who/W*/skill_evaluate.csv`)

**S2 Table. Convergence diagnostics of every fit of the proposed model.** R-hat, effective
sample size and divergent transitions per parameter; for the revision-stage refits,
rank-normalised R-hat and bulk and tail ESS. (`outputs/*/bayes_diagnostics*.csv`,
`outputs/rev1/who*/W*/diag_rank_*.csv`, `ladder_*.csv`)

**S3 Table. On-track probabilities by country, WHO, main model.** Baseline, target,
projected rate with 95% interval, probability and per-country convergence flag for 2030
and 2040, with the WHO data-quality indicators and the number of gap-filled years.
(`outputs/rev1/who_L1/W20/T3_assessment_project.csv`, `data_quality.csv`)

**S4 Table. On-track probabilities by country, WHO, sensitivity analyses.** Original fit,
W = 30, pre-specified selection, second-best model, data up to 2019, 2020–21 interpolated
and no gap filling, with the main model and with the pre-specified selection.
(`outputs/who/tables/T3_assessment_*.csv`, `T3_preregistered_*.csv`,
`T3b_preregistered_agreement.csv`, `outputs/rev1/who_L1/W*/T3_assessment_project.csv`,
`T3b_agreement_agreement.csv`)

**S5 Table. Seed, run-length and sampler-setting sensitivity of the main WHO fit, by
country.** Including the R-hat of the derived quantities.
(`outputs/who/tables/T3_bayes_seed_sensitivity*.csv`, `T3_bayes_longchain*.csv`,
`T3_bayes_derived_rhat.csv`, `outputs/rev1/who*/W20/derived_project.csv`)

**S6 Table. Required annual decline by country, WHO and GBD.**
(`outputs/rev1/who_L1/W20/T8_required_decline_decline.csv`,
`outputs/gbd/tables/T8_required_decline.csv`)

**S7 Table. Accuracy by model and horizon, WHO backtest (revision-stage analysis).** MAE,
RMSE, MASE, and 80% and 95% coverage at every horizon from 1 to 10 years, with
country-bootstrap 95% intervals for MAE, RMSE and MASE; all origins and test origins,
including the window comparators. (`outputs/rev1/who/W*/accuracy_*_accuracy.csv`)

**S8 Table. Tests and takeover criteria on the test origins (revision-stage analysis).**
Country-level DM-type tests and takeover criteria by origin subset for the original fits
and the revision-stage refits, W = 20 and W = 30.
(`outputs/rev1/who/W*/dm_test_evaluate.csv`, `takeover_*_evaluate.csv`)

# References

<!-- generated by pandoc --citeproc from references.bib with plos.csl -->
