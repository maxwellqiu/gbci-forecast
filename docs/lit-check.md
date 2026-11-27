# Literature check: country-level breast cancer mortality projections vs. GBCI 2.5%/yr target

Date of search: 2026-11-27. Method: web search plus page fetches (PubMed, PMC, Europe PMC). PubMed and some PMC pages were blocked by bot checks, so some fields come from search snippets or abstracts and are marked "unverified". No citation below is invented; fields I could not confirm are flagged.

## Papers that project country-level breast cancer mortality forward

| # | Paper | Countries | Method | Horizon | Backtested? | Compared to 2.5%/yr target? |
|---|---|---|---|---|---|---|
| 1 | GBD 2023 Breast Cancer Collaborators (Bhangdia K, May ML, Kocarnik JM, et al.). Global, regional, and national burden of breast cancer among females, 1990-2023, with forecasts to 2050. Lancet Oncol 2026;27(3):302-326. doi:10.1016/S1470-2045(25)00730-2. PMID 41785894. https://www.thelancet.com/journals/lanonc/article/PIIS1470-2045(25)00730-2/abstract | Global, regional, national (GBD locations) | GBD forecasting framework; CODEm mortality estimates. IHME dataset page says 2024-2050 values are GBD 2021 forecasts intercept-shifted to GBD 2023 (https://ghdx.healthdata.org/record/ihme-data/gbd-2023-breast-cancer-forecasts-2024-2050) | 2024-2050 | No out-of-sample country-level backtest found in abstract or coverage (full text NOT read; unverified) | Yes, qualitatively. Abstract says many countries will fall short of the 2.5%/yr ASMR reduction by 2040 absent interventions. Per-country on-track tally not confirmed from full text |
| 2 | Kim J, et al. Global patterns and trends in breast cancer incidence and mortality across 185 countries. Nat Med, 24 Feb 2025 (DOI not verified here). IARC release: https://www.iarc.who.int/wp-content/uploads/2025/02/pr361_E.pdf | 185 countries (2022/2050 burden); 10-yr mortality trends in 46 very-high-HDI countries, WHO Mortality Database | GLOBOCAN burden projected assuming constant rates; observed trend (APC) analysis | 2050 (burden); trends are historical | No | Observed trends vs. target, not projections: mortality fell in 29 of 46 countries, only 7 (e.g. Belgium, Denmark) achieved >=2.5%/yr. IARC states it is not a formal GBCI evaluation |
| 3 | Torres-Roman JS, et al. Disparities in breast cancer mortality among Latin American women: trends and predictions for 2030. BMC Public Health 2023. doi:10.1186/s12889-023-16328-w. PMC10386226 | 17 Latin American and Caribbean countries, WHO Mortality Database, 1997-2017 | Trend analysis plus projection (exact model not verified; I could not read full text) | 2030 | Not reported in what I could read (unverified) | No (frames against SDG 2030, no GBCI target in what I saw) |
| 4 | Rauniyar SK, Hashizume M, Yoneoka D, Nomura S. Projection of morbidity and mortality due to breast cancer between 2020 and 2050 across 42 low- and middle-income countries. Heliyon 2023;9(6):e16427. doi:10.1016/j.heliyon.2023.e16427. https://pmc.ncbi.nlm.nih.gov/articles/PMC10238690/ | 42 LMICs, IHME GBD data | Bidirectional LSTM with HBG/BMI/SDI covariates; EAPC for trends | 2020-2050 | Only a random 80:20 split plus validation subset; no accuracy metrics reported, no rolling-origin backtest | Cited as motivation; proposed as reference for monitoring, but does not test whether countries meet 2.5%/yr |
| 5 | Lee-Carter projection of breast cancer mortality, East and South Asian countries (Asia, 2022). https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8964109/ (authors/journal not verified) | East and South Asian countries | Lee-Carter | 2030 | Not verified | No |
| 6 | European cancer mortality predictions for 2025 with focus on breast cancer. https://pubmed.ncbi.nlm.nih.gov/40074664/ (authors/journal not verified) | EU and UK | Joinpoint-based predictions | 2025 (1 year ahead) | Not verified | No |
| 7 | Breast cancer burden (1990-2040) in individuals aged 55 and above: GBD 2021 analysis. Front Public Health 2025. doi:10.3389/fpubh.2025.1586497. https://pmc.ncbi.nlm.nih.gov/articles/PMC12350376/ | GBD countries/regions | BAPC, with sensitivity analysis and scenarios | 2040 | Not verified | Not verified |
| 8 | Global, Regional, and National Burden of Breast Cancer, 1990-2021, and Projections to 2050 (GBD 2021). https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12050159/ (authors/journal not verified) | Global/regional/national | BAPC | 2050 | Not verified | Not verified |
| 9 | Global burden and projections of breast cancer incidence and mortality to 2050: GLOBOCAN. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12611818/ (authors/journal not verified) | Global/regional | Demographic projection of GLOBOCAN rates | 2050 | Not verified | Not verified |
| 10 | Arnold M, et al.-style GLOBOCAN projection to 2040 (>1 million deaths/yr). https://pmc.ncbi.nlm.nih.gov/articles/PMC9465273/ (authors/journal not verified; the "Arnold" attribution comes from a secondary citation in Girardi 2026, so confirm before citing) | Global, transition-level | Demographic projection, constant rates | 2040 | No | No |

Rows 7-10 are secondary: I only saw search snippets, so the "Not verified" cells should be checked before the paper cites them.

## Related GBCI-monitoring paper that does NOT project mortality

- Girardi F, Nyangasi M, Callender C, et al. Global breast cancer survival estimates in 2017-2021 to advance the WHO Global Breast Cancer Initiative. Nat Med 2026;32(9):3313-3321. doi:10.1038/s41591-026-04531-2. Read in full via PMC13577899. 194 countries, Bayesian hierarchical logit model for 5-year net survival, up to 2021 only; it does cross-validation (random, country hold-out, forward hold-out) but on survival, not mortality, and does not test the 2.5%/yr target. Useful as a methodological precedent for forward hold-out validation, and as the WHO-side GBCI baseline.

## Searches run (no further hits)

"Global Breast Cancer Initiative" projection; breast cancer mortality forecast 2040 countries; breast cancer mortality projections WHO mortality database (also with BAPC/ARIMA/joinpoint/age-period-cohort); GBCI 2.5% on track. No paper surfaced that fits models to WHO Mortality Database per-country series, rolling-origin backtests several model classes, and then judges each country against the 2.5%/yr-to-2040 path.

## Closest to our design (position against these)

1. GBD 2023 Breast Cancer Collaborators, Lancet Oncol 2026 (row 1): the only one with national forecasts and an explicit GBCI 2.5%/yr statement. Weaknesses to exploit: model-based GBD estimates (not raw WHO vital registration), a single modelling framework with no model comparison, no visible out-of-sample country-level backtest, and the target assessment is a headline sentence. **Caveat: I did not read the full text or supplement; the author must check whether it contains a validation section or a per-country on-track table before claiming novelty.**
2. Kim et al., Nat Med 2025 (row 2): same data source (WHO Mortality Database), same target, but retrospective APC rather than forecasts, 46 countries, no backtest.
3. Torres-Roman et al., BMC Public Health 2023 (row 3): WHO Mortality Database, per-country projections for 17 countries, but horizon 2030, regional, no GBCI target, no backtest shown. Runner-up: Rauniyar et al., Heliyon 2023 (row 4), per-country 2050 projections for 42 LMICs with an LSTM, weak validation.

## Assessment

No paper found does all three of: per-country projections, formal backtesting (rolling-origin or similar), and judgment against the GBCI 2.5%/yr target. The GBD 2023 paper is the nearest threat, and its backtesting status is unconfirmed from full text.

VERDICT: novel
