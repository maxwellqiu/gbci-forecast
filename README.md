# gbci-forecast

Forecasting national female breast-cancer mortality (OWID/WHO) and the probability
each country meets the WHO Global Breast Cancer Initiative (GBCI) target.

Status: scaffold. See `docs/superpowers/` for the spec and plan.

    python3.11 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.lock && pip install -e .
    pytest -q
