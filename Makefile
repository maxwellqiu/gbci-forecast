.PHONY: install test data backtest evaluate project report all crossdataset all-datasets \
	bayes-dev check-reproduction

DATASET ?= who
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python)
PIPELINE = $(PYTHON) -m gbci.pipeline

install:
	$(PYTHON) -m pip install -r requirements.lock && $(PYTHON) -m pip install -e .

test:
	$(PYTHON) -m pytest -q

data backtest evaluate project report all:
	$(PIPELINE) $@ --dataset $(DATASET)

crossdataset:
	$(PIPELINE) crossdataset

GBD_RAW = data/raw/gbd2023_breast_female_asr.csv

all-datasets:
	$(PIPELINE) all --dataset who
	$(PIPELINE) all --dataset eurostat
	@if [ -f $(GBD_RAW) ]; then $(PIPELINE) all --dataset gbd; \
	else echo "warning: $(GBD_RAW) not found; skipping gbd (WHO vs GBD comparison will be missing)"; fi
	$(PIPELINE) crossdataset

# Bayesian model development (spec 5.3): bayes only, on the WHO dev origins, into
# $(OUT)/who/bayes_dev/ (needs $(OUT)/who/clean_long.csv, groups.csv, imputations.csv).
OUT ?= outputs
bayes-dev:
	$(PIPELINE) backtest --dataset who --bayes-origins dev --out $(OUT)

# Old models' results must match the pre-bayes archive (spec 5.8) before new results are used.
REPRO_OLD ?= outputs_pre_bayes
REPRO_NEW ?= outputs
check-reproduction:
	$(PYTHON) scripts/check_reproduction.py $(REPRO_OLD) $(REPRO_NEW)
