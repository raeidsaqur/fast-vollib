# Author: Raeid Saqur
# Date: 2026-12-08
"""Jäckel solves quotes one ULP below the upper price bound.

The solver sees only the normalised price beta, so for these quotes b_max - beta has lost most
of its digits and the root it returns fails the repricing check. v0.2.5 refused them (NaN with
the signal), which put Jäckel below the protocol's coverage floor against v0.2.4. The row policy
now re-solves such rows on the distance to the upper bound, which the classification holds in
double-double, and returns the result only if it passes the same repricing check.

Fixture: the 351 strict development-set rows (forward and spot form, r != 0, q != 0) that at
least one v0.2.5 Jäckel route refused. Every route must return a finite value within the
frozen tolerance on every row.
"""

from __future__ import annotations

from pathlib import Path
import sys
import warnings

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _cases  # noqa: E402

ROUTES = [(s, b) for s, b in _cases.available_routes() if s == "jackel"]


def _assert_all_solved(df, values: np.ndarray) -> None:
    assert (df["scoring"].to_numpy() == "strict").all()
    result = _cases.RouteResult(values, np.zeros(len(df), dtype=bool), 0)
    ok = _cases.score(df, result, "jackel")
    bad = df["key"].to_numpy()[~ok]
    assert not bad.size, (bad.size, list(bad[:10]))


@pytest.mark.parametrize(("solver", "backend"), ROUTES, ids=[b for _, b in ROUTES])
def test_public_route_solves_quotes_next_to_the_upper_bound(solver: str, backend: str) -> None:
    df = _cases.load_upper_bound_recovery()
    result = _cases.run_route(df, solver, backend)
    _assert_all_solved(df, result.values)
    assert result.lib_warnings_per_call == 0


def _by_model(df, call) -> np.ndarray:
    out = np.full(len(df), np.nan)
    for model, idx in df.groupby("model").indices.items():
        sub = df.iloc[idx]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[idx] = call(sub, model)
    return out


def test_torch_autograd_solves_quotes_next_to_the_upper_bound() -> None:
    torch = pytest.importorskip("torch")
    from fast_vollib.jackel import implied_volatility_autograd

    def call(sub, model):
        t = lambda c: torch.as_tensor(sub[c].to_numpy(float), dtype=torch.float64)  # noqa: E731
        out = implied_volatility_autograd(
            t("price"), t("U"), t("K"), t("T"), t("r"), list(sub["flag"]), t("q"),
            model=model, on_error="ignore",
        )  # fmt: skip
        return out.detach().cpu().numpy()

    df = _cases.load_upper_bound_recovery()
    _assert_all_solved(df, _by_model(df, call))


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_jax_autograd_solves_quotes_next_to_the_upper_bound(jit: bool) -> None:
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    from fast_vollib.jackel import implied_volatility_autograd_jax

    def call(sub, model):
        j = lambda c: jnp.asarray(sub[c].to_numpy(float), dtype=jnp.float64)  # noqa: E731
        flags = list(sub["flag"])

        def solve(price, underlying, strike, time, rate, yield_):
            return implied_volatility_autograd_jax(
                price, underlying, strike, time, rate, flags, yield_, model=model, on_error="ignore"
            )

        if jit:
            solve = jax.jit(solve)
        return np.asarray(solve(*(j(c) for c in ("price", "U", "K", "T", "r", "q"))))

    df = _cases.load_upper_bound_recovery()
    _assert_all_solved(df, _by_model(df, call))


def _prepare_black(sub):
    from fast_vollib.jackel import _policy

    cols = ("price", "U", "K", "T", "r", "flag")
    return _policy.prepare("black", *(sub[c].to_numpy() for c in cols), None)


def test_re_solve_does_not_bypass_the_repricing_check(monkeypatch) -> None:
    """A re-solved volatility is returned only if it reprices the quote."""
    from fast_vollib.jackel import _policy

    df = _cases.load_upper_bound_recovery()
    sub = df[df["model"] == "black"].iloc[:4]
    prep = _prepare_black(sub)
    no_root = np.full(prep.solve.size, np.nan)
    assert np.isfinite(_policy.finish(prep, no_root.copy(), "ignore")).all()

    real = _policy._upper_polish
    monkeypatch.setattr(_policy, "_upper_polish", lambda *a: 0.5 * real(*a))
    with pytest.raises(ValueError, match="did not converge"):
        _policy.finish(_prepare_black(sub), no_root.copy(), "raise")
