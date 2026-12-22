# PLOS ONE revision 1 (PONE-D-26-60705): plan and pre-commitments

Decision: major revision, 2026-12-20 (academic editor Daren Zhao). Due 2027-02-18 23:59.
Deliverables: Response to Reviewers, Revised Manuscript with Track Changes, Manuscript
(clean), plus the editor's journal requirements (PLOS style and file naming; expanded
AI-use section; AI disclosure in figure/table legends).

This file is committed **before** any revision analysis is run. It records how each new
result will be read, so that the reading cannot be chosen after the numbers are seen.
Everything below was agreed with the author on 2026-12-20 (two grilling rounds, Q1–Q19).

## 0. Ground rules

- The tag `bayes-frozen`, `src/gbci/config.py`, `src/gbci/models/bayes.py` and the existing
  `outputs/` stay untouched. The frozen-hash check must keep passing.
- All revision work lives on branch `revision-1`. New results go to `outputs/rev1/`
  (own `manifest.json`). New code goes in new modules; frozen modules are not edited.
- Every new analysis is labelled in the paper as *revision-stage, run after reading the
  reviewers' comments*.
- New code is written test-first.

## 1. Facts already settled

- **C11A (49 vs 48).** The country is Belize (BLZ). Without filling, its last contiguous run
  is 1993–2022 (30 years, no zero) and it qualifies. Filling the one-year gap at 1992
  joins that run to earlier years that contain zero rates (1965, 1967, ..., 1989), so the
  filled series fails the no-zero criterion (`exclusions.csv`: `nonpositive_rate`). The
  reviewer's guess is correct. Text change only.

## 2. Convergence (C2, C3; Q4, Q14, Q15)

The model definition (likelihood, priors, structure, W = 20) is not changed. Only
sampler settings and the centred/non-centred parametrisation of the per-country noise
scales change; these target the same posterior.

**Convergence criterion (per fit):** rank-normalised split R-hat ≤ 1.01, bulk-ESS ≥ 400
and tail-ESS ≥ 400 for every reported parameter (Vehtari et al. 2021, computed with
ArviZ), and 0 divergent transitions after warmup. Reported parameters as in the frozen
diagnostics (globals, region means, per-country beta and the three sigmas, last latent
level).

**Escalation ladder**, applied per fit (each of the 5 backtest origins and the main
projection fit), stopping at the first level that meets the criterion:

1. Long-chain settings already used post-freeze: 4 chains × (4000 warmup + 8000 draws),
   `target_accept_prob` 0.95, `max_tree_depth` 10, diagonal mass.
2. As 1, plus per-country log `sigma_level` and log `sigma_slope` sampled centred
   (switch each one only if it is among the flagged parameters at level 1).
3. As 2, plus dense mass matrix, `target_accept_prob` 0.99, `max_tree_depth` 12.

Note: during grilling the ladder was first stated as starting at 4 × (2000 + 2000) and
ending at 4 × (5000 + 5000). The frozen settings (4 × (1000 + 2000)) and the existing
long-chain refit (4 × (4000 + 8000)) already exceed the first of these, so the ladder was
re-based on the long-chain run lengths. The intent (fixed escalation, fixed ceiling) is
unchanged.

Countries that still fail at level 3 are reported as not converged; no further tuning.

**Backtest metrics and takeover (Q15).** Pooled test MASE (h = 10), 95% coverage and
retrospective Brier are recomputed from the converged-ladder fits at 2008, 2010, 2012
(dev origins 2004, 2006 also refitted for C5/C11B). The frozen takeover rule is applied
unchanged (thresholds as in `config.py`). If it passes, `bayes` stays the main model. If it
fails, the main model reverts to the pre-specified ensemble and the title, abstract and
conclusions are rewritten accordingly. If any test origin still fails the criterion at
level 3, pooled metrics are reported both with all origins and with converged origins
only, and the takeover is judged on all origins with that caveat stated.

**Main projection (C3).** The main projection fit is the ladder fit. Original frozen fit
moves to the supplement. On-track counts in 2030/2040 are recomputed.

## 3. Window confound (C1; Q5)

Refit ETS, ARIMA and the ensemble (all four members: drift, ets, arima, lgbm_id, with the
same conformal procedure) on each country's last 20 years at each origin. Report MASE,
95%/80% coverage and retrospective Brier at the test origins next to `bayes` and the
full-history versions.

**Amendment (2026-12-20, before any C1 result was computed; agreed with the author).** The
lgbm_id member's split-conformal intervals need at least 25 years per country (10
calibration + 15 fitting), which no 20-year window has. Ensemble-20 is therefore the
equal-weight mean of drift, ETS and ARIMA fitted on the last 20 years and lgbm_id on the
full history (a global model that uses only 5 lags), taken from the archived backtest rows.

**Reading, fixed now:** if the test-origin MASE of ETS-20 **or** ensemble-20 is ≤ that of
`bayes` (converged ladder fits), the abstract and Discussion state that the accuracy gain
comes mainly from the window length, not from hierarchical pooling. Otherwise they state
that `bayes` remains more accurate than the window-matched comparators, with the size of
the window effect given.

## 4. Significance tests (C9; Q17)

Same test as the paper: country-level Diebold–Mariano-type t-test (loss difference averaged
over origins per country, one-sample t-test), Wilcoxon signed-rank as secondary. Test
origins only (2008, 2010, 2012), h = 10, squared and absolute loss. Comparisons: bayes vs
ETS, bayes vs ensemble, bayes vs ETS-20 (and vs ensemble-20). Holm adjustment across these
comparisons within each loss. The non-independence caveat stays.

## 5. Probability skill (C5, C11B; Q18)

For every model, at dev and at test origins: AUC with a 95% interval from a country-cluster
bootstrap (2000 resamples, countries resampled with all their origins), and the Murphy
decomposition of the Brier score (reliability, resolution, uncertainty) with 5 equal-width
probability bins, bin counts reported. Wording throughout: "no model showed demonstrable
skill", not "the probabilities were uninformative". State the dev-origin failure to beat
the constant forecast (bayes 0.088, ensemble 0.090 vs 0.0748) as well.

## 6. Window W = 30 sensitivity (C6; Q16)

Full assessment with W = 30, same ladder: 5 backtest origins, takeover rule, main
projection, on-track counts 2030/2040. Main analysis stays W = 20 whatever the outcome. The
dev-origin Brier of W = 30 (0.0724, below the constant 0.0748) is stated in the text.

## 7. Data quality (C7; Q6)

A completeness / ill-defined-causes indicator for all 62 countries from a published WHO
source (WHO Mortality Database quality assessment or Mikkelsen et al. 2015 VSPI, whichever
covers the countries; checked before use). Table in the supplement, on-track countries
called out in the Results. Discussion: registration change as an alternative explanation
of rapid apparent declines (Kazakhstan, Georgia, Armenia), and gap filling for two of them.
Not used as an inclusion criterion.

## 8. Text changes (C4, C8, C10, R2, editor; Q7–Q13)

- C4: in the selection-rule section, say the ensemble interval averages member bounds and
  is not a predictive distribution; its near-nominal coverage is what decided the takeover.
- C8: stage 1 "pre-specified (blind)"; stage 2 "pre-committed but not blind", stating that
  competitor test results were known when the thresholds were set.
- C10 / R2 objective: explicit primary objective and primary outcomes at the end of the
  Introduction; abstract leads with required vs recent decline; new title (wording settled
  after the results).
- Q13: accuracy defined as MASE of the 10-year-ahead national age-standardised rate plus 95%
  interval coverage; skill at calling on-track status measured separately (Brier, AUC).
  Results open with a direct answer to "which model is most accurate".
- R2: study flow chart (new Fig 1); references for every model; selection rule, priors,
  convergence, freeze and takeover rewritten as prose with the purpose of each step; prior
  references; primary outcome; tables (all error measures, 95% intervals) for current
  Figs 2 and 3; abbreviation list; Introduction limitations of earlier forecasts; rewrite
  lines 65–71 and 80–91; language pass.
- Editor: AI section with tool name/version, use, validation, affected/unaffected parts;
  AI note in every figure and table legend.

## 9. Order of work

1. Tooling: ArviZ added to the lock file; rank-normalised diagnostics module + tests.
2. Ladder fits, W = 20: 5 origins + projection (C2, C3). Takeover re-judged (Q15).
3. Window-20 comparators (C1).
4. Tests (C9), AUC/Brier decomposition (C5, C11B).
5. W = 30 full assessment (C6).
6. Data-quality table (C7).
7. Grilling round 3: interpretation and wording given the results.
8. Manuscript, response letter, three PLOS files, NAAS figure check.
9. Tag `v1.1-revision`, new Zenodo version under concept 10.5281/zenodo.24658675.

## 10. Round 3 decisions (2026-12-22, after all computations; author: "全部同意")

- Q20 Projection non-convergence: stop at the ladder cap as pre-committed and report it. Main
  projection stays the frozen fit. S file gives all three ladder levels' diagnostics and the 17
  flagged countries (W=20), flagged in the country table; on-track probabilities moved at most
  0.016 from the frozen fit. No extra non-centred dense run.
- Q21 On-track count: main text 6 (2030) / 4 (2040) from the frozen fit, noting ISR sits at the
  threshold (0.503 frozen, 0.496 ladder); W=30 gives 5 / 3. Abstract: "5–6 countries".
- Q22 Most accurate model: Bayesian model, test MASE 1.84 vs 2.36 ETS and 2.48 ensemble, 95%
  coverage 0.945; advantage over ETS supported for absolute loss after Holm, over the ensemble
  not. Leave-one-origin-out takeover instability goes in a robustness table; only MASE favours
  the model in every subset.
- Q23 C1: "window length accounts for part, but not most, of the gap"; state that the
  window-matched ensemble is statistically indistinguishable from the Bayesian model.
- Q24 Skill (replaces the Q18 wording): no model's probabilities beat the base-rate forecast on
  Brier; only the Bayesian model ranked countries better than chance (test AUC 0.68, 0.53–0.85),
  not robust at W=30 (0.63, 0.44–0.84).
- Q25 C7: name KAZ, GEO, ARM in Results; only CHE, DNK, ISR are on track with high-quality,
  WHO-used registration and no gap filling; give counts for all and for high-quality only.
  Data quality is still not an inclusion criterion.
- Q26 Title: "Required versus recent declines in breast cancer mortality: forecasting progress
  toward the WHO Global Breast Cancer Initiative target in 62 countries with a hierarchical
  Bayesian model".

## 11. Round 4 decisions (2026-12-22; author: "全部同意")

- Q27 Discussion: (1) Principal findings lead with the Q22 answer, then required vs recent
  decline, then on-track count (Q21/Q25); (2) pooling section takes in C1 and withdraws the
  "all due to pooling" claim; (3) convergence section rewritten on rank-normalised results (all
  5 origins converge, projection does not; the 2012 R-hat 3.21 problem resolved, per-origin
  MASE given); (4) new data-quality limitation incl. registration change as an alternative
  explanation, skill per Q24; (5) monitoring implications made concrete (gap, interval, quality
  flag, not on/off-track alone).
- Q28 Response letter: English, point by point (italic quote / Response / Changes with page and
  line of the clean manuscript); also answer both journal requirements; concede C1, C2, C7;
  "Reviewer 1 / Reviewer 2"; docx.
- Q29 Track changes: keep the submitted submission/Manuscript.docx in submission/original/;
  build clean docx with pandoc; Word Compare via AppleScript, manual fallback.
- Q30 New analyses go in the existing subsections marked "(revision-stage analysis)"; full
  tables in S7 Table and S2 File; flow chart becomes Fig 1, others renumbered.
- Q31 New S table: all horizons 1-10, MASE, RMSE, MAE, Cov80, Cov95 per model, MASE and RMSE
  with country-cluster bootstrap 95% intervals (2000 replicates); Table 1 gains RMSE and the
  h=10 MASE interval; abbreviations under each table.
- Q32 Procedural detail of selection rule, freeze and takeover moves to S1 File; main-text
  sections rewritten purpose-first; main text grows by at most ~10%.

## 12. Correction to Q20/Q21/Q25 (2026-12-22; author: "同意")

The Q20 recommendation (frozen fit stays main) contradicted §2 ("the main projection fit is
the ladder fit") and R1 C3. Replaced by Q20′: the main projection is ladder level 1, i.e.
the long-chain settings 4 × (4000 + 8000), the non-converged fit with the fewest
divergences (2); levels 2 and 3 (1818 and 75 divergences) are reported in the S file as
tried and worse; the frozen fit moves to the supplement. Level 1 is re-run on its own
(outputs/rev1/who_L1) because the ladder saved only the last level.
Q21′: main text 5 (2030) / 4 (2040); frozen 6 / 4 and W=30 5 / 3 as sensitivity; abstract
"5 countries (5–6 across sensitivity analyses)".
Q25′: on track with high-quality, WHO-used registration and no gap filling: CHE, DNK
(2030), DNK (2040).
