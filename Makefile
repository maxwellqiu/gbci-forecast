.PHONY: install test data backtest evaluate project report all crossdataset all-datasets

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
