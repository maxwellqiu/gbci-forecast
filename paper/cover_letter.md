Wenyang Qiu
Smith School of Business, Queen's University
Kingston, ON, Canada
maxwell.qiu@queensu.ca

30 November 2026

The Editors
PLOS ONE

Dear Editors,

I am submitting the manuscript "Probabilistic forecasts of national progress towards the
WHO Global Breast Cancer Initiative mortality target: a hierarchical Bayesian model with
backtested validation" for consideration as a Research Article in PLOS ONE.

The WHO Global Breast Cancer Initiative asks countries to reduce age-standardised
breast-cancer mortality by 2.5% per year. Whether a country is on that path is usually
judged from its past trend or from a single projection. This study asks how reliable such
judgements are. Using WHO Mortality Database series for 62 countries, it compares nine
forecasting methods in a rolling-origin backtest, estimates each country's probability of
being on track in 2030 and 2040, and proposes a hierarchical Bayesian damped local linear
trend model designed for this assessment. The model selection rule and the rule under
which the proposed model would replace the selected method were fixed in the code
repository before the relevant results were seen, and the proposed model was frozen before
it was fitted on the test origins.

The main findings are that most countries are off track, with the median country needing
about twice its recent rate of decline, and that the list of on-track countries cannot be
determined reliably: it changed with the model, the data period and the data source, and
no model's probabilities predicted which countries met the target in the past better than
a constant forecast. The manuscript reports these negative and unfavourable results in
full, including the convergence problems of the proposed model and post hoc checks of the
model choice, because they bear directly on how GBCI progress should be monitored.

I believe the work suits PLOS ONE because its contribution is methodological rigour and
transparent reporting rather than a single headline estimate. All code, tests, analysis
outputs and public data snapshots are available on GitHub and archived on Zenodo
(doi:10.5281/zenodo.24658676); the GBD 2023 estimates used for validation cannot be
redistributed under IHME terms, and the repository documents how to obtain them.

This manuscript has not been published and is not under consideration elsewhere. [If a
preprint is posted, state where.] The study used only publicly available, aggregated data
and did not require ethics approval. I received no specific funding for this work and have
no competing interests to declare.

Thank you for considering this submission.

Yours sincerely,

Wenyang Qiu
