"""The convergence ladder of plan §2, applied per fit.

Level 1: 4 chains x (4000 warmup + 8000 draws), target_accept 0.95, depth 10, diagonal mass.
Level 2: as 1, with the per-country log sigma_level / log sigma_slope sampled centred, each
         only if one of its parameters failed at level 1 (skipped if none did).
Level 3: as 2, plus dense mass, target_accept 0.99, depth 12.
The first level meeting ``diagnostics.converged`` is kept; otherwise the level-3 fit is kept
and reported as not converged. Only sampler settings and the parametrisation change: the
posterior is the frozen model's.

``patched`` swaps ``gbci.models.bayes.fit_bayes`` for the ladder, so the unchanged
``run_backtest_bayes`` and ``assess_bayes`` (which import it at call time) use it.
"""
import os
import time
from contextlib import contextmanager

from gbci.models import bayes
from gbci.rev1.diagnostics import converged, flagged_sigmas, rank_diagnostics

_ORIGINAL_FIT = bayes.fit_bayes

_L1 = dict(num_warmup=4000, num_samples=8000, num_chains=4, target_accept_prob=0.95,
           max_tree_depth=10, dense_mass=False)
LEVELS = {1: _L1, 2: _L1, 3: dict(_L1, target_accept_prob=0.99, max_tree_depth=12,
                                   dense_mass=True)}
if os.environ.get("GBCI_BAYES_FAST") == "1":  # tests and smoke runs only
    _F = dict(num_warmup=100, num_samples=100, num_chains=2)
    LEVELS = {k: dict(v, **_F) for k, v in LEVELS.items()}

_PASS = ("window", "seed", "rhat_max", "label")  # caller settings kept; the rest is the ladder's


@contextmanager
def centred_sigma(keys):
    """Temporarily sample the given per-country log-scales centred (frozen value: ())."""
    old = bayes._CENTRED_SIGMA
    bayes._CENTRED_SIGMA = tuple(keys)
    try:
        yield
    finally:
        bayes._CENTRED_SIGMA = old


def ladder_fit(train, groups, missing=None, *, fit_fn=None, diag_fn=rank_diagnostics,
               records=None, stop_after: int = 3, **kw):
    fit_fn = fit_fn or _ORIGINAL_FIT
    base = {k: kw[k] for k in _PASS if k in kw}
    centred, fit, d, ok, level = (), None, None, False, 0
    for level in range(1, stop_after + 1):
        settings = LEVELS[level]
        rec = dict(label=kw.get("label"), level=level, skipped=False)
        if level == 2:
            centred = flagged_sigmas(d)
            if not centred:
                rec.update(skipped=True, centred=())
                if records is not None:
                    records.append(rec)
                continue
        t0 = time.perf_counter()
        with centred_sigma(centred):
            fit = fit_fn(train, groups, missing, **base, **settings)
        d = diag_fn(fit, settings["num_chains"])
        ok = converged(d)
        rec.update(centred=centred, converged=ok, wall_s=round(time.perf_counter() - t0, 1),
                   max_rhat=float(d.rhat.max()), min_ess_bulk=float(d.ess_bulk.min()),
                   min_ess_tail=float(d.ess_tail.min()), n_divergent=int(d.n_divergent.max()),
                   **settings)
        if records is not None:
            records.append(rec)
        print(f"  [ladder] {kw.get('label')}: level {level} centred={centred} "
              f"converged={ok} max R-hat {rec['max_rhat']:.4f} min bulk/tail ESS "
              f"{rec['min_ess_bulk']:.0f}/{rec['min_ess_tail']:.0f} div {rec['n_divergent']} "
              f"({rec['wall_s']}s)", flush=True)
        if ok:
            break
    fit.rev1 = dict(level=level, converged=ok, centred=centred, diag=d,
                    num_chains=LEVELS[level]["num_chains"])
    return fit


@contextmanager
def patched(records: list, stop_after: int = 3, sink: list | None = None,
            label: str | None = None):
    """Route ``bayes.fit_bayes`` through the ladder. Each returned fit is also appended to
    ``sink`` (if given) so callers can read ``fit.rev1``."""
    def fit(train, groups, missing=None, **kw):
        if label is not None:
            kw["label"] = label
        f = ladder_fit(train, groups, missing, records=records, stop_after=stop_after, **kw)
        if sink is not None:
            sink.append(f)
        return f

    bayes.fit_bayes = fit
    try:
        yield
    finally:
        bayes.fit_bayes = _ORIGINAL_FIT
