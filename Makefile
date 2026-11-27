.PHONY: install test data backtest evaluate project report all

DATASET ?= who
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python)
PIPELINE = $(PYTHON) -m gbci.pipeline

install:
	pip install -r requirements.lock && pip install -e .

test:
	$(PYTHON) -m pytest -q

data backtest evaluate project report all:
	$(PIPELINE) $@ --dataset $(DATASET)
