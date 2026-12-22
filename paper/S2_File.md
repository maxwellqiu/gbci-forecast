---
title: "S2 File. Revision-stage analyses"
---

This file documents the analyses added at the first revision, at the reviewers' request:
what was fixed before they were run, the record of every refit, and results that are not
shown in full in the main text. All code is in the package `gbci.rev1` of the repository
(branch `revision-1`, tag `v1.1-revision`); all outputs are under `outputs/rev1/` in the
Zenodo archive.

# 1. What was fixed before the analyses were run

The revision plan was committed to the public repository on 20 December 2026 (commit
c92c4e7), before any refit or new comparator was run. It fixed: the convergence criterion
and the three-level escalation of sampler settings (section 2); the window comparators and
the rule for reading them (section 3); the tests on the test origins; the measures of
probability skill; the full repeat with W = 30; and the data-quality indicators. One
amendment was committed before any result it affects was computed (commit eaedb9c): the
LightGBM member of the 20-year ensemble keeps the full history, because its conformal
intervals need at least 25 years per country.

Two choices were made after results were seen, and are reported as such: (1) because the
main projection fit did not converge at any level, the main projection uses the level-1
fit, the one with the fewest divergent transitions; (2) the wording of the probability-skill
results was settled after the AUC values were known.

The frozen model files were not changed; the pipeline checks their SHA-256 hashes before
any fit.

# 2. Convergence criterion and escalation record

Criterion, per fit: rank-normalised split R-hat ≤ 1.01, bulk and tail effective sample size
(ESS) ≥ 400 for every reported parameter (global parameters, region means, and for each
country its long-run slope, three noise scales and last latent level), computed with ArviZ
0.23.4, and no divergent transitions after warm-up.

Levels: (1) 4 chains × (4,000 warm-up + 8,000 retained iterations), target acceptance 0.95,
maximum tree depth 10, diagonal mass matrix, seed 42; (2) as 1, with the per-country log
level-noise and/or slope-noise scales sampled centred, for whichever had a failing
parameter at level 1 (skipped if neither had); (3) as 2, with a dense mass matrix, target
acceptance 0.99 and maximum tree depth 12. A fit stopped at the first level that met the
criterion; a fit that failed at level 3 was reported as not converged.

| W | Fit | Level | Centred scales | Max R-hat | Min bulk / tail ESS | Divergent | Converged |
|---|---|---|---|---|---|---|---|
| 20 | origin 2004 | 1 | – | 1.0012 | 2,581 / 4,717 | 1 | no |
| 20 | origin 2004 | 2 | skipped (no noise scale flagged) | | | | |
| 20 | origin 2004 | 3 | – | 1.0008 | 3,562 / 4,955 | 0 | yes |
| 20 | origin 2006 | 1 | – | 1.0024 | 3,133 / 3,457 | 1 | no |
| 20 | origin 2006 | 2 | skipped (no noise scale flagged) | | | | |
| 20 | origin 2006 | 3 | – | 1.0026 | 3,104 / 2,715 | 0 | yes |
| 20 | origin 2008 | 1 | – | 1.0029 | 2,378 / 3,333 | 0 | yes |
| 20 | origin 2010 | 1 | – | 1.0012 | 6,360 / 4,363 | 0 | yes |
| 20 | origin 2012 | 1 | – | 1.0007 | 5,097 / 5,005 | 2 | no |
| 20 | origin 2012 | 2 | skipped (no noise scale flagged) | | | | |
| 20 | origin 2012 | 3 | – | 1.0011 | 5,226 / 1,931 | 0 | yes |
| 20 | main projection | 1 | – | 1.0279 | 150 / 384 | 2 | no |
| 20 | main projection | 2 | level, slope | 1.0630 | 69 / 29 | 1,818 | no |
| 20 | main projection | 3 | level, slope | 1.0399 | 111 / 79 | 75 | no |
| 30 | origin 2004 | 1 | – | 1.0006 | 3,923 / 6,493 | 2 | no |
| 30 | origin 2004 | 2 | skipped (no noise scale flagged) | | | | |
| 30 | origin 2004 | 3 | – | 1.0008 | 4,567 / 5,333 | 0 | yes |
| 30 | origin 2006 | 1 | – | 1.0008 | 3,846 / 3,087 | 0 | yes |
| 30 | origin 2008 | 1 | – | 1.0009 | 4,738 / 4,920 | 0 | yes |
| 30 | origin 2010 | 1 | – | 1.0014 | 3,688 / 4,233 | 0 | yes |
| 30 | origin 2012 | 1 | – | 1.0007 | 3,620 / 4,007 | 1 | no |
| 30 | origin 2012 | 2 | skipped (no noise scale flagged) | | | | |
| 30 | origin 2012 | 3 | – | 1.0013 | 5,163 / 5,012 | 0 | yes |
| 30 | main projection | 1 | – | 1.0294 | 119 / 81 | 0 | no |
| 30 | main projection | 2 | level, slope | 1.0820 | 44 / 93 | 1,120 | no |
| 30 | main projection | 3 | level, slope | 1.0474 | 79 / 99 | 156 | no |


The level-1 projection fit at W = 20 is the same fit as the post-freeze long-chain refit of
the original analysis: the settings and seed are the same and all 124 on-track
probabilities agree exactly.

# 3. Window comparators

Drift, ETS and ARIMA were refitted on each country's last W years (W = 20 and W = 30) at
every forecast origin; the W-year ensemble is the equal-weight mean of these three and
LightGBM with identifier on the full history. As a check, ETS refitted on the full history
reproduced the archived backtest exactly. Reading rule (fixed in advance): if ETS or the
ensemble on the W-year window had a test MASE at h = 10 no higher than the proposed model's,
its advantage would be attributed mainly to the window.

| Model | W = 20 window | W = 30 window | Full history |
|---|---|---|---|
| Proposed model (revision-stage refits, window W) | 1.844 | 1.858 | – |
| Ensemble | 2.197 | 2.243 | 2.479 |
| ETS | 2.483 | 2.388 | 2.363 |
| ARIMA | 2.452 | 2.564 | 2.767 |
| Drift | 2.604 | 2.658 | 3.794 |

Test MASE at h = 10, 163 cells. Neither comparator met the reading rule at either window.

# 4. Full assessment with W = 30

| Quantity | W = 20 (main) | W = 30 |
|---|---|---|
| Backtest fits converged | 5 of 5 | 5 of 5 |
| Projection fit converged | no | no |
| Test MASE at h = 10 | 1.844 | 1.858 |
| Test 95% coverage | 0.945 | 0.969 |
| Test retrospective Brier | 0.1122 | 0.1135 |
| Takeover rule met (test origins) | yes | yes |
| Post hoc subsets failing the rule | without 2008; 2010 only (coverage) | without 2010; 2012 only (Brier) |
| Development retrospective Brier (constant 0.0748) | 0.0877 | 0.0724 |
| AUC, test origins | 0.68 (0.53–0.85) | 0.63 (0.44–0.84) |
| AUC, development origins | 0.72 (0.57–0.85) | 0.75 (0.60–0.86) |
| On track 2030 | 5 (KAZ, GEO, ARM, CHE, DNK) | 5 (KAZ, GEO, DNK, ISR, CHE) |
| On track 2040 | 4 (KAZ, ARM, DNK, GEO) | 3 (KAZ, DNK, GEO) |
| Countries converged in the projection fit | 51 of 62 | 46 of 62 |

Comparisons against the ensemble on the ensemble's cells; AUC intervals from a bootstrap over
countries (2,000 resamples).

# 5. Data-quality indicators

Source: Table 4.1 (pp. 8–14) of WHO, *WHO methods and data sources for country-level causes
of death 2000–2023*, Global Health Estimates Technical Paper WHO/HSA/DDA/GHE/2026.2. For
each country we recorded the quality category (high, medium, low, very low; from average
usability from 2013 to the latest year), the minimum and maximum completeness (ages 15+)
and usability (completeness × (1 − share of deaths assigned to garbage codes)) over the
years WHO holds, whether WHO used the data in the Global Health Estimates 2023, and WHO's
note or reason. Usability is not given for Russia and Ukraine. The values were extracted
from the PDF text with AI assistance (see Use of AI tools in the main text) and every row
was checked against the PDF: 45 rows by automated text matching and 17 by hand. The table
(`data/rev1/who_ghe2023_table4_1.csv`) is in the repository and in S3 Table.

# 6. Countries in the analysis without gap filling

Without gap filling 49 countries qualify; all but Belize are among the 62 of the main
analysis. Without filling, Belize's last contiguous run (1993–2022) is 30 years long and
contains no zero rate. Filling its one-year gap at 1992 joins that run to earlier years that
include zero rates (1965, 1967, 1971, 1976, 1982 and 1989), so the filled series is
excluded for a non-positive rate. The analyses without gap filling therefore share 48
countries with the main analysis.
