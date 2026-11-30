# Bayesian model: development log (dev origins only)

This log records every development run of the hierarchical Bayesian model (`bayes`) before
it was frozen at the git tag `bayes-frozen` (design spec §5.3).

**Data used.** Only the WHO backtest origins **2004 and 2006** (the development origins,
`config.DEV_ORIGINS`) were used. No run fitted bayes on the test origins (2008, 2010, 2012),
and no run touched GBD or Eurostat. Inputs: `outputs/who/clean_long.csv`, `groups.csv` and
`imputations.csv` (read only); the ensemble's backtest rows at the same two origins come from
the pre-bayes archive `outputs_pre_bayes/who/backtest_h10.csv`.

**How the runs were made.** A throwaway script outside the repository called
`backtest.run_backtest_bayes(long_df, groups, origins=(o,), horizon=10, min_train=20,
imputations, bayes_kwargs)` once per dev origin o. Nothing was written under `outputs/`.
Prior variants were tried by setting the prior constants of `gbci.models.bayes` in that
script (`_SIGMA_SCALE`, `_CENTRED_SIGMA`, `_PHI_AB`); the constants were moved out of the
model function for this purpose, with the initial values unchanged.

**Scores.** h = 10 MASE and 95% (and 80%) interval coverage come from `evaluate.score` on
the bayes rows combined with the ensemble rows at the same origins, models
["ensemble", "bayes"], with `evaluate.mase_scales(long_df, (2004, 2006))`. Only cells that
both models forecast are scored: 111 cells at h = 10. Reference, the ensemble at the same
cells: **MASE 3.1272, cov95 0.991 (110 of 111), cov80 0.820**. The dev Brier score of the
retrospective GBCI check (`retro.retro_samples`, `retro_probs_gaussian` for the ensemble,
the draw-based probabilities for bayes, `retro_scores`) is for information only and played no
part in any decision: 107 samples, ensemble Brier 0.0896.

**Diagnostics.** Per origin: the largest split R-hat over all reported parameters (global,
region, per-country `beta`, `sigma_obs`, `sigma_level`, `sigma_slope`, and the last latent
level), the smallest effective sample size, the number of divergent transitions after
warmup, and the wall time of the fit (including forecasting and probabilities). Several
runs shared the machine (3–5 at once), so wall times are approximate and larger than a fit
alone (the earlier feasibility fit at 2004, W=30, 4x500 took 84 s by itself).

**Targets.** Choice of W (rule fixed in advance): lowest dev MASE at h = 10; among windows
within 5% of it, the one whose cov95 is closest to 0.95. Convergence for the chosen W: max
R-hat <= 1.01 and no divergences at both dev origins. Allowed tuning: prior scales, the phi
prior, warmup/samples/chains, sampler settings (target_accept_prob, max_tree_depth, dense
mass matrix), centred vs non-centred parametrisation. The model structure (spec §5.1) was
not changed.

Initial settings: `window=30, num_warmup=500, num_samples=500, num_chains=4`, NUTS defaults
(target_accept_prob 0.8, max_tree_depth 10, diagonal mass matrix), seed 42, priors as in the
`models/bayes.py` docstring with every `scale_k ~ HalfNormal(0.5)`, all log-scales
non-centred.

## 1. Window choice with the initial settings

Run r1 (three windows, initial settings otherwise):

| Run | W | Settings changed from initial | MASE h10 bayes | cov95 bayes | cov80 bayes | Brier bayes | max R-hat 2004 / 2006 | min ESS 2004 / 2006 | divergences 2004 / 2006 | wall s 2004 / 2006 |
|---|---|---|---|---|---|---|---|---|---|---|
| r1_W20 | 20 | none | 1.8642 | 0.991 | 0.928 | 0.0874 | 1.0213 (sigma_level[ISL]) / 1.1089 (sigma_slope[THA]) | 219 / 45 | 1 / 1 | 72 / 73 |
| r1_W30 | 30 | none | 1.9051 | 0.991 | 0.919 | 0.0723 | 1.0296 (loc_obs) / 1.0345 (loc_obs) | 184 / 176 | 2 / 0 | 90 / 87 |
| r1_WNone | all | none | 2.7358 | 0.973 | 0.757 | 0.0754 | 1.1156 (sigma_level[LCA]) / 1.0305 (sigma_level[LCA]) | 42 / 123 | 0 / 0 | 159 / 164 |

Selection: the lowest MASE is W = 20 (1.8642). W = 30 (1.9051) is within 5% of it (+2.2%);
W = all (2.7358) is not. Within the 5% band, cov95 does not separate the two: both cover
110 of the 111 cells (0.991), equally far from 0.95. The rule's tie-break on coverage
leaves the first criterion, lowest MASE, so **W = 20**.

None of the three fits met the convergence target (R-hat up to 1.12, divergences in W = 20
and W = 30), so the settings were tuned for W = 20.

## 2. Convergence tuning at W = 20

### 2a. Sampler settings and run length only (priors unchanged)

| Run | W | Settings changed from initial | MASE h10 bayes | cov95 bayes | cov80 bayes | Brier bayes | max R-hat 2004 / 2006 | min ESS 2004 / 2006 | divergences 2004 / 2006 | wall s 2004 / 2006 |
|---|---|---|---|---|---|---|---|---|---|---|
| t4_W20_w1000s1000 | 20 | num_warmup=1000, num_samples=1000 | 1.9087 | 0.991 | 0.910 | 0.0890 | 1.0093 (sigma_level[ISL]) / 1.1147 (sigma_slope[THA]) | 352 / 26 | 3 / 5 | 98 / 101 |
| t1_W20_w1000s1000_ta90 | 20 | num_warmup=1000, num_samples=1000, target_accept_prob=0.9 | 1.9051 | 0.991 | 0.919 | 0.0890 | 1.1211 (sigma_slope[THA]) / 1.2288 (sigma_slope[THA]) | 20 / 14 | 10 / 0 | 114 / 111 |
| t2_W20_w2000s1000_ta95 | 20 | num_warmup=2000, num_samples=1000, target_accept_prob=0.95 | 1.8938 | 0.991 | 0.910 | 0.0880 | 1.0127 (sigma_slope[LCA]) / 1.2229 (sigma_slope[THA]) | 282 / 25 | 0 / 0 | 152 / 146 |
| t3_W20_w1000s1000_dense | 20 | num_warmup=1000, num_samples=1000, dense_mass=True | 1.8986 | 0.991 | 0.910 | 0.0887 | 1.0072 (tau_beta) / 1.0283 (sigma_slope[THA]) | 648 / 150 | 1 / 1 | 647 / 578 |

Reason: the worst parameter is `sigma_slope[THA]` (Thailand's slope-noise scale), with an
ESS of only 14–45, and with it other countries' `sigma_slope` and `tau_beta`. A separate
per-chain look (origin 2006, W = 20, initial priors, 4 x 1000, not scored) showed the four
chains agree on its median (0.0033–0.0038) but mix slowly in its tail. Thailand's log rate
rises from 0.08 to 1.67 within the 20-year window (posterior `sigma_level` ~0.16 against
0.01–0.05 elsewhere), an outlier that leaves its slope-noise scale weakly identified. Longer runs (t4), a higher acceptance target (t1, t2) and even a dense mass
matrix (t3, about 6x slower: ~10 min per origin) did not remove it: t3 came closest
(1.0072 / 1.0283) but still had divergences. Changing only the sampler was not enough.

### 2b. Prior scale, phi prior and parametrisation

All with `num_warmup=1000, num_samples=1000`, target_accept_prob 0.8 (e4: seed 1, priors
unchanged, to see how much a seed alone moves the diagnostics).

| Run | W | Settings changed from initial | MASE h10 bayes | cov95 bayes | cov80 bayes | Brier bayes | max R-hat 2004 / 2006 | min ESS 2004 / 2006 | divergences 2004 / 2006 | wall s 2004 / 2006 |
|---|---|---|---|---|---|---|---|---|---|---|
| e1_W20_scaleslope025 | 20 | num_warmup=1000, num_samples=1000, _SIGMA_SCALE={'obs': 0.5, 'level': 0.5, 'slope': 0.25} | 1.9025 | 0.991 | 0.910 | 0.0888 | 1.0172 (tau_beta) / 1.0075 (sigma_obs[ECU]) | 340 / 376 | 0 / 5 | 105 / 113 |
| e2_W20_scaleall025 | 20 | num_warmup=1000, num_samples=1000, _SIGMA_SCALE={'obs': 0.25, 'level': 0.25, 'slope': 0.25} | 1.9003 | 0.991 | 0.928 | 0.0858 | 2.4420 (sigma_level[THA]) / 1.0289 (sigma_level[LCA]) | 4 / 152 | 59 / 28 | 100 / 126 |
| e3_W20_centredslope | 20 | num_warmup=1000, num_samples=1000, _CENTRED_SIGMA=['slope'] | 1.9107 | 0.991 | 0.919 | 0.0880 | 1.0957 (scale_slope) / 1.0534 (loc_slope) | 27 / 65 | 261 / 63 | 124 / 148 |
| e4_W20_seed1 | 20 | num_warmup=1000, num_samples=1000, seed=1 | 1.8945 | 0.991 | 0.910 | 0.0874 | 1.1336 (sigma_slope[THA]) / 1.0105 (tau_beta) | 36 / 427 | 4 / 5 | 101 / 113 |
| e5_W20_phi_beta2_2 | 20 | num_warmup=1000, num_samples=1000, _PHI_AB=[2.0, 2.0] | 1.9452 | 0.991 | 0.919 | 0.0868 | 1.0070 (sigma_level[LCA]) / 1.0646 (sigma_slope[THA]) | 306 / 120 | 2 / 3 | 109 / 121 |

Reason for each:
- e1, `scale_slope ~ HalfNormal(0.25)` (was 0.5): pools the countries' slope-noise scales
  more strongly, which keeps weakly identified `sigma_slope` values (Thailand's) from
  wandering. Fixed the 2006 R-hat (1.0075) but left 5 divergences and a mild `tau_beta`
  R-hat at 2004 (1.017). Best of this group.
- e2, all three scales at 0.25: much worse (R-hat 2.44 at `sigma_level[THA]`, 59
  divergences). Thailand's level noise (posterior median ~0.16, far above the other
  countries' 0.01–0.05) needs a wide `scale_level`. Rejected.
- e3, centred log `sigma_slope`: hundreds of divergences (a funnel). Rejected; non-centred
  kept.
- e4, seed 1 with the initial priors: R-hat 1.13 at `sigma_slope[THA]` now at 2004, which
  shows the problem is not one unlucky seed.
- e5, `phi ~ Beta(2, 2)` (was Beta(8, 2)): fixed 2004 but not 2006 (1.065 at
  `sigma_slope[THA]`), and raised MASE. Rejected; Beta(8, 2) kept.

### 2c. e1's prior plus sampler settings

| Run | W | Settings changed from initial | MASE h10 bayes | cov95 bayes | cov80 bayes | Brier bayes | max R-hat 2004 / 2006 | min ESS 2004 / 2006 | divergences 2004 / 2006 | wall s 2004 / 2006 |
|---|---|---|---|---|---|---|---|---|---|---|
| f1_W20_ss025_ta95 | 20 | num_warmup=1000, num_samples=1000, target_accept_prob=0.95, _SIGMA_SCALE={'obs': 0.5, 'level': 0.5, 'slope': 0.25} | 1.8883 | 0.991 | 0.910 | 0.0887 | 1.0117 (sigma_level[LCA]) / 1.0184 (tau_beta) | 345 / 209 | 0 / 0 | 129 / 140 |
| f2_W20_ss025_ta95_w2000s2000 | 20 | num_warmup=2000, num_samples=2000, target_accept_prob=0.95, _SIGMA_SCALE={'obs': 0.5, 'level': 0.5, 'slope': 0.25} | 1.8974 | 0.991 | 0.910 | 0.0882 | 1.0067 (sigma_slope[CHE]) / 1.0085 (sigma_level[MUS]) | 597 / 635 | 0 / 0 | 197 / 195 |
| f3_W20_ss025_ta99 | 20 | num_warmup=1000, num_samples=1000, target_accept_prob=0.99, _SIGMA_SCALE={'obs': 0.5, 'level': 0.5, 'slope': 0.25} | 1.9001 | 0.991 | 0.910 | 0.0881 | 1.0115 (scale_obs) / 1.0415 (tau_beta) | 366 / 212 | 0 / 0 | 205 / 192 |
| f5_W20_ss025_sl10_ta95 | 20 | num_warmup=1000, num_samples=1000, target_accept_prob=0.95, _SIGMA_SCALE={'obs': 0.5, 'level': 1.0, 'slope': 0.25} | 1.8577 | 0.991 | 0.928 | 0.0876 | 1.0084 (sigma_level[ISL]) / 1.0152 (tau_beta) | 313 / 264 | 2 / 0 | 129 / 143 |
| f6_W20_ss025_ta95_td12 | 20 | num_warmup=1000, num_samples=1000, target_accept_prob=0.95, max_tree_depth=12, _SIGMA_SCALE={'obs': 0.5, 'level': 0.5, 'slope': 0.25} | 1.8815 | 0.991 | 0.919 | 0.0883 | 1.0129 (sigma_level[ISL]) / 1.0162 (beta[UKR]) | 327 / 167 | 2 / 0 | 227 / 224 |

Reason: e1's remaining issues were divergences (a step-size problem) and a slowly mixing
`tau_beta` (an ESS problem), so a higher acceptance target and longer runs were combined
with it. f2 (warmup 2000, samples 2000, target_accept_prob 0.95) met the target; f1 (1000 /
1000) narrowly missed it at 2006 (`tau_beta` 1.018); target 0.99 (f3) and tree depth 12 (f6)
did not help; widening `scale_level` to 1.0 (f5) left divergences.

### 2d. Smallest change that meets the target, and a seed check

| Run | W | Settings changed from initial | MASE h10 bayes | cov95 bayes | cov80 bayes | Brier bayes | max R-hat 2004 / 2006 | min ESS 2004 / 2006 | divergences 2004 / 2006 | wall s 2004 / 2006 |
|---|---|---|---|---|---|---|---|---|---|---|
| g1_W20_ss025_ta80_w2000s2000 | 20 | num_warmup=2000, num_samples=2000, _SIGMA_SCALE={'obs': 0.5, 'level': 0.5, 'slope': 0.25} | 1.8948 | 0.991 | 0.910 | 0.0879 | 1.0057 (sigma_slope[CHE]) / 1.0226 (tau_beta) | 865 / 504 | 8 / 8 | 153 / 170 |
| g2_W20_ss025_ta95_w1000s2000 | 20 | num_warmup=1000, num_samples=2000, target_accept_prob=0.95, _SIGMA_SCALE={'obs': 0.5, 'level': 0.5, 'slope': 0.25} | 1.8883 | 0.991 | 0.910 | 0.0881 | 1.0061 (sigma_level[LUX]) / 1.0083 (tau_beta) | 691 / 364 | 0 / 0 | 156 / 175 |
| g3_W20_f2_seed1 | 20 | num_warmup=2000, num_samples=2000, target_accept_prob=0.95, seed=1, _SIGMA_SCALE={'obs': 0.5, 'level': 0.5, 'slope': 0.25} | 1.8973 | 0.991 | 0.910 | 0.0871 | 1.0064 (tau_beta) / 1.0061 (loc_obs) | 642 / 771 | 0 / 1 | 190 / 200 |
| r2_W30 | 30 | num_warmup=2000, num_samples=2000, target_accept_prob=0.95, _SIGMA_SCALE={'obs': 0.5, 'level': 0.5, 'slope': 0.25} | 1.8964 | 0.991 | 0.919 | 0.0723 | 1.0124 (sigma_level[LCA]) / 1.0043 (loc_obs) | 660 / 1127 | 0 / 1 | 267 / 237 |
| r2_WNone | all | num_warmup=2000, num_samples=2000, target_accept_prob=0.95, _SIGMA_SCALE={'obs': 0.5, 'level': 0.5, 'slope': 0.25} | 2.7262 | 0.973 | 0.739 | 0.0758 | 1.0141 (sigma_level[LCA]) / 1.0137 (sigma_level[LCA]) | 234 / 623 | 1 / 0 | 439 / 407 |

- g1: same as f2 but the default acceptance target 0.8: 8 divergences at each origin, so
  0.95 is needed.
- **g2: warmup 1000 (not 2000), samples 2000, target 0.95: meets the target** (max R-hat
  1.0061 / 1.0083, no divergences). It is a smaller change than f2 (less warmup), so it
  is the final setting. A configuration with warmup 500 and samples 2000 was not tried.
- g3: f2 with seed 1 (also within target except 1 divergence at 2006), for information.
- r2_W30 / r2_WNone: the window re-check run first with f2's settings; superseded by r3
  below once g2 was chosen.

## 3. Window re-check with the final settings

A prior was changed (scale_slope), so the three windows were re-run with the final settings
(r3; the W = 20 row is g2 itself). Seed-1 replicates of W = 20 and W = 30 are added for
information on Monte Carlo variation.

| Run | W | Settings changed from initial | MASE h10 bayes | cov95 bayes | cov80 bayes | Brier bayes | max R-hat 2004 / 2006 | min ESS 2004 / 2006 | divergences 2004 / 2006 | wall s 2004 / 2006 |
|---|---|---|---|---|---|---|---|---|---|---|
| g2_W20_ss025_ta95_w1000s2000 | 20 | num_warmup=1000, num_samples=2000, target_accept_prob=0.95, _SIGMA_SCALE={'obs': 0.5, 'level': 0.5, 'slope': 0.25} | 1.8883 | 0.991 | 0.910 | 0.0881 | 1.0061 (sigma_level[LUX]) / 1.0083 (tau_beta) | 691 / 364 | 0 / 0 | 156 / 175 |
| r3_W30 | 30 | num_warmup=1000, num_samples=2000, target_accept_prob=0.95, _SIGMA_SCALE={'obs': 0.5, 'level': 0.5, 'slope': 0.25} | 1.8961 | 0.991 | 0.919 | 0.0724 | 1.0053 (sigma_level[LCA]) / 1.0039 (sigma_level[ECU]) | 551 / 1088 | 0 / 0 | 194 / 218 |
| r3_WNone | all | num_warmup=1000, num_samples=2000, target_accept_prob=0.95, _SIGMA_SCALE={'obs': 0.5, 'level': 0.5, 'slope': 0.25} | 2.7258 | 0.973 | 0.748 | 0.0757 | 1.0091 (sigma_level[LCA]) / 1.0071 (sigma_level[LCA]) | 378 / 382 | 2 / 0 | 339 / 334 |
| r3_W20_seed1 | 20 | num_warmup=1000, num_samples=2000, target_accept_prob=0.95, seed=1, _SIGMA_SCALE={'obs': 0.5, 'level': 0.5, 'slope': 0.25} | 1.8860 | 0.991 | 0.910 | 0.0867 | 1.0083 (tau_beta) / 1.0049 (loc_obs) | 592 / 815 | 0 / 0 | 141 / 164 |
| r3_W30_seed1 | 30 | num_warmup=1000, num_samples=2000, target_accept_prob=0.95, seed=1, _SIGMA_SCALE={'obs': 0.5, 'level': 0.5, 'slope': 0.25} | 1.9043 | 0.991 | 0.928 | 0.0721 | 1.0075 (loc_obs) / 1.0044 (loc_obs) | 929 / 1029 | 0 / 0 | 189 / 196 |

At seed 42 (the project seed): W = 20 has the lowest MASE (1.8883); W = 30 (1.8961) is
within 5% (+0.4%); W = all (2.7258) is not. cov95 again ties at 110 / 111 for W = 20 and
W = 30, so the choice stays **W = 20**. The seed-1 replicates agree (1.8860 vs 1.9043).

Notes for the reader:
- The W = 20 vs W = 30 MASE difference is small compared with run-to-run Monte Carlo
  variation: across the W = 20 runs above (different sampler settings and seeds) MASE
  ranged from 1.858 to 1.945. The rule was applied as written to the final-settings table.
- With the first settings tried in the re-check (f2's: warmup 2000), W = 30 was lower by
  0.001 (1.8964 vs 1.8974). Those settings were not chosen (g2 is the smaller change), and at
  g2's settings W = 20 is lower at both seeds.
- The dev Brier score (information only) is lower for W = 30 (0.072) than for W = 20
  (0.088); the ensemble's is 0.0896. It was not part of the selection rule and was not used.
- W = 30 also converges with the final settings (r3_W30: 1.0053 / 1.0039, no divergences).

## 4. Final (frozen) settings

`config.BAYES`:

```python
BAYES = dict(window=20, num_warmup=1000, num_samples=2000, num_chains=4, rhat_max=1.01,
             target_accept_prob=0.95, max_tree_depth=10, dense_mass=False)
```

Priors (`models/bayes.py`): unchanged from the initial values except
`scale_slope ~ HalfNormal(0.25)` (was 0.5). `phi ~ Beta(8, 2)`; all log-scales and the
country/region effects non-centred. Seed 42.

Convergence at the dev origins with these settings (run g2, reproduced bit for bit from
the committed `config.BAYES` as run FINAL below): max R-hat 1.0061 (2004) and 1.0083
(2006), min ESS 691 and 364 (`tau_beta`), no divergent transitions. Dev h = 10 MASE 1.8883
(ensemble 3.1272), cov95 0.991 (ensemble 0.991), cov80 0.910 (ensemble 0.820).

Run FINAL used the committed `config.BAYES` and priors with no overrides (W = 20 passed
explicitly, equal to the config value), on the same two dev origins; its rows,
probabilities and diagnostics are identical to g2's:

| Run | W | Settings changed from initial | MASE h10 bayes | cov95 bayes | cov80 bayes | Brier bayes | max R-hat 2004 / 2006 | min ESS 2004 / 2006 | divergences 2004 / 2006 | wall s 2004 / 2006 |
|---|---|---|---|---|---|---|---|---|---|---|
| final_W20_config | 20 | committed config (= g2) | 1.8883 | 0.991 | 0.910 | 0.0881 | 1.0061 (sigma_level[LUX]) / 1.0083 (tau_beta) | 691 / 364 | 0 / 0 | 133 / 146 |

Code changes made during development (all before the freeze, none to the model
structure): `fit_bayes`/`forecast_bayes` accept `target_accept_prob`, `max_tree_depth`
and `dense_mass` (passed to NumPyro's NUTS); the prior constants were moved to module
constants (`_SIGMA_SCALE` per scale, `_CENTRED_SIGMA`, `_M_GLOBAL`, `_TAU_REGION_SD`,
`_TAU_BETA_SD`, `_PHI_AB`).
