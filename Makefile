.PHONY: install test data backtest evaluate project paper all

install:
	pip install -r requirements.lock && pip install -e .

test:
	pytest -q

data backtest evaluate project paper:
	@echo "TODO: $@ (not implemented yet)"

all: data backtest evaluate project paper
