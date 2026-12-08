"""American-exercise pricing, Greeks and implied volatility.

Two pricing methods, selected explicitly with ``method=``:

``"lattice"``
    Binomial tree with early exercise at every step: Leisen-Reimer by default
    (smooth ``O(1/N^2)`` convergence), Cox-Ross-Rubinstein with ``tree="crr"``.
    The reference engine.
``"baw"``
    Barone-Adesi and Whaley (1987) quadratic approximation.  Closed form plus a
    short Newton solve: much faster, about ``1e-3`` relative accuracy for
    maturities up to a year, worse for long-dated deep in-the-money puts.
    At non-positive rates, rows that require numerical early-exercise pricing
    use the NumPy lattice with the requested ``steps`` and ``tree``.

All three model conventions are supported and reduce to one cost-of-carry
kernel: ``black_scholes`` (carry ``b = r``), ``black_scholes_merton``
(``b = r - q``) and ``black`` (options on futures, ``b = 0``).

Both methods use the European closed form for calls with ``q <= min(r, 0)``
and puts with ``r <= min(q, 0)``, where ``q = r - b``. Expired rows
(``t == 0``) return the exercise value. Zero-spot puts are worth
``K * exp(-min(r, 0) * t)`` and zero-spot calls are worth zero.
Zero-volatility rows use the exact deterministic optimum. Rows outside the
domain return ``NaN``.

Discrete cash dividends are not modelled.

Examples
--------
>>> from fast_vollib.american import american_price
>>> round(american_price("p", 36.0, 40.0, 1.0, 0.06, 0.2, model="black_scholes",
...                      method="lattice", steps=1001), 3)
4.486
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..utils.validation import ensure_on_error, handle_error
from ._baw import baw_price
from ._common import AMERICAN_METHODS, AMERICAN_MODELS, AmericanInputs, intrinsic, normalise
from ._lattice import (
    DEFAULT_STEPS,
    TREES,
    lattice_price,
    lattice_price_and_nodes,
    resolve_lattice_backend,
)

__all__ = [
    "AMERICAN_METHODS",
    "AMERICAN_MODELS",
    "DEFAULT_STEPS",
    "TREES",
    "american_greeks",
    "american_implied_volatility",
    "american_price",
]

_GREEKS = ("delta", "gamma", "theta", "rho", "vega")
_RATE_BUMP = 1e-4


def _method(method: Any) -> str:
    value = getattr(method, "value", method)
    if value not in AMERICAN_METHODS:
        raise ValueError(f"method must be one of {sorted(AMERICAN_METHODS)}; got {method!r}")
    return str(value)


def _engine(method: str, steps: int, tree: str, backend: str) -> Any:
    if method == "baw":
        if backend not in ("auto", "numpy"):
            from ..instruments.errors import UnsupportedInstrumentError

            raise UnsupportedInstrumentError(
                f"Barone-Adesi-Whaley has no {backend!r} kernel; use backend='numpy' or 'auto'"
            )
        return lambda x: baw_price(x, steps=steps, tree=tree)
    kernel = resolve_lattice_backend(backend)
    return lambda x: lattice_price_and_nodes(x, steps=steps, tree=tree, backend=kernel)[0]


def _shape(values: np.ndarray, shape: tuple[int, ...]) -> Any:
    return values.reshape(shape) if shape else values.reshape(()).item()


def american_price(
    flag: Any,
    S: Any,
    K: Any,
    t: Any,
    r: Any,
    sigma: Any,
    q: Any = None,
    *,
    model: str,
    method: str,
    steps: int = DEFAULT_STEPS,
    tree: str = "lr",
    backend: str = "auto",
) -> Any:
    """American option price.

    Parameters follow the functional API (``flag``, spot or futures price
    ``S``, strike ``K``, year fraction ``t``, rate ``r``, volatility ``sigma``,
    continuous yield ``q`` for ``black_scholes_merton``).  ``model`` and
    ``method`` are required: no engine or convention is guessed.

    ``steps`` and ``tree`` control lattice pricing, including when ``"baw"``
    uses the NumPy lattice at non-positive rates. ``backend`` is ``"auto"``
    or ``"numpy"`` for both methods, or ``"numba"`` for ``"lattice"``.
    Other backends raise :class:`~fast_vollib.instruments.UnsupportedInstrumentError`.

    Returns a float for scalar input, else an array of the broadcast shape.
    """
    m = _method(method)
    x = normalise(flag, S, K, t, r, sigma, q, model=model)
    return _shape(_engine(m, steps, tree, backend)(x), x.shape)


def _bumped_rho(price: Any, x: AmericanInputs, *, carry_tracks_rate: bool) -> np.ndarray:
    """Rate sensitivity per 1%, with yield (or futures carry) held fixed."""
    dr = _RATE_BUMP
    db = dr if carry_tracks_rate else 0.0
    up = price(x.replace(r=x.r + dr, b=x.b + db))
    down = price(x.replace(r=x.r - dr, b=x.b - db))
    return (up - down) / (2.0 * dr) * 0.01


def _bumped(price: Any, x: AmericanInputs, *, carry_tracks_rate: bool) -> dict[str, np.ndarray]:
    """Finite-difference Greeks in the functional API's units."""
    out: dict[str, np.ndarray] = {}
    # Spot: relative central bump.
    hs = np.maximum(1e-4 * x.S, 1e-8)
    up, dn, mid = (
        price(x.replace(S=x.S + hs)),
        price(x.replace(S=np.maximum(x.S - hs, 0.0))),
        price(x),
    )
    lo = np.maximum(x.S - hs, 0.0)
    out["delta"] = (up - dn) / (x.S + hs - lo)
    hg = np.maximum(1e-2 * x.S, 1e-6)
    gu = price(x.replace(S=x.S + hg))
    gd = price(x.replace(S=np.maximum(x.S - hg, 0.0)))
    out["gamma"] = np.where(x.S > hg, (gu - 2.0 * mid + gd) / (hg * hg), np.nan)
    # Volatility: per 1.00 vol, reported per 1% (x 0.01) like the European kernels.
    hv = 1e-3
    vu = price(x.replace(sigma=x.sigma + hv))
    vd = price(x.replace(sigma=np.maximum(x.sigma - hv, 0.0)))
    out["vega"] = (vu - vd) / (x.sigma + hv - np.maximum(x.sigma - hv, 0.0)) * 0.01
    out["rho"] = _bumped_rho(price, x, carry_tracks_rate=carry_tracks_rate)
    # Calendar theta per day: dV/dt = -dV/dT.
    ht = np.minimum(1.0 / 365.0, 0.5 * x.T)
    tu = price(x.replace(T=x.T + ht))
    td = price(x.replace(T=x.T - ht))
    with np.errstate(divide="ignore", invalid="ignore"):
        out["theta"] = np.where(ht > 0, -(tu - td) / (2.0 * ht), np.nan) / 365.0
    return out


def american_greeks(
    flag: Any,
    S: Any,
    K: Any,
    t: Any,
    r: Any,
    sigma: Any,
    q: Any = None,
    *,
    model: str,
    method: str,
    steps: int = DEFAULT_STEPS,
    tree: str = "lr",
    backend: str = "auto",
) -> dict[str, Any]:
    """Delta, gamma, theta, rho and vega of American options.

    Units match :func:`fast_vollib.get_all_greeks`: theta per calendar day,
    vega and rho per 1% move.  Rho holds the dividend yield fixed
    (``black_scholes``/``black_scholes_merton``) or the futures price fixed
    (``black``).

    On the lattice, delta and gamma are read from the tree's step-1 and step-2
    nodes (no re-pricing); the other Greeks, and every BAW Greek, are central
    finite differences. Both BAW rho bumps use the NumPy lattice when the rate
    bump crosses zero. Expired rows report ``NaN`` theta and gamma.
    """
    m = _method(method)
    x = normalise(flag, S, K, t, r, sigma, q, model=model)
    price = _engine(m, steps, tree, backend)
    carry_tracks_rate = model != "black"
    out = _bumped(price, x, carry_tracks_rate=carry_tracks_rate)
    if m == "baw":
        crosses_zero = (x.r > -_RATE_BUMP) & (x.r <= _RATE_BUMP)
        if crosses_zero.any():
            out["rho"][crosses_zero] = _bumped_rho(
                lambda rows: lattice_price(rows, steps=steps, tree=tree),
                x.select(crosses_zero),
                carry_tracks_rate=carry_tracks_rate,
            )
    if m == "lattice":
        kernel = resolve_lattice_backend(backend)
        _, n1, n2, s2 = lattice_price_and_nodes(x, steps=steps, tree=tree, backend=kernel)
        tree_rows = np.isfinite(n1).all(axis=1)
        if tree_rows.any():
            s1_lo = np.sqrt(s2[:, 0] * s2[:, 1])
            s1_hi = np.sqrt(s2[:, 1] * s2[:, 2])
            with np.errstate(divide="ignore", invalid="ignore"):
                delta = (n1[:, 1] - n1[:, 0]) / (s1_hi - s1_lo)
                d_hi = (n2[:, 2] - n2[:, 1]) / (s2[:, 2] - s2[:, 1])
                d_lo = (n2[:, 1] - n2[:, 0]) / (s2[:, 1] - s2[:, 0])
                gamma = (d_hi - d_lo) / (0.5 * (s2[:, 2] - s2[:, 0]))
            out["delta"] = np.where(tree_rows, delta, out["delta"])
            out["gamma"] = np.where(tree_rows, gamma, out["gamma"])
    expired = x.T == 0
    out["delta"] = np.where(
        expired,
        np.where(
            x.is_call,
            (x.S > x.K).astype(float),
            -(x.S < x.K).astype(float),
        ),
        out["delta"],
    )
    return {name: _shape(out[name], x.shape) for name in _GREEKS}


def american_implied_volatility(
    price: Any,
    flag: Any,
    S: Any,
    K: Any,
    t: Any,
    r: Any,
    q: Any = None,
    *,
    model: str,
    method: str = "lattice",
    steps: int = DEFAULT_STEPS,
    tree: str = "lr",
    backend: str = "auto",
    on_error: str = "warn",
    sigma_bounds: tuple[float, float] = (1e-6, 10.0),
    tol: float = 1e-10,
    max_iter: int = 100,
) -> Any:
    """Invert an American price for volatility.

    A bracketed Illinois (modified regula falsi) search over ``sigma`` on the
    chosen engine's price, vectorised across rows.  The American price is
    strictly increasing in volatility above the exercise boundary, so the
    bracket always holds a single root.

    Row policy, aligned with the European solvers:

    * ``t == 0`` with a valid price: ``0.0``;
    * a price equal to the zero-volatility American value (for most rows the
      exercise value): ``0.0``;
    * a price below it, at or above the value at ``sigma_bounds[1]``, or not
      finite: ``NaN`` plus a signal following ``on_error``;
    * no convergence within ``max_iter``: ``NaN`` plus a signal.
    """
    on_error = ensure_on_error(on_error)
    m = _method(method)
    lo_sigma, hi_sigma = (float(v) for v in sigma_bounds)
    if not 0 <= lo_sigma < hi_sigma:
        raise ValueError("sigma_bounds must satisfy 0 <= low < high")
    shape = np.broadcast_shapes(
        np.shape(price),
        np.shape(flag),
        np.shape(S),
        np.shape(K),
        np.shape(t),
        np.shape(r),
        () if q is None else np.shape(q),
    )
    x = normalise(np.broadcast_to(np.asarray(flag), shape), S, K, t, r, 0.0, q, model=model)
    target = np.broadcast_to(np.asarray(price, dtype=np.float64), shape).reshape(-1)
    engine = _engine(m, steps, tree, backend)

    out = np.full(target.size, np.nan)
    counts: dict[str, int] = {}

    # The zero-volatility American value is exact for both engines; a tree at a
    # tiny positive sigma can be degenerate (risk-neutral probability outside (0, 1)).
    floor = (
        engine(x.replace(sigma=np.zeros_like(x.S)))
        if lo_sigma <= 1e-6
        else engine(x.replace(sigma=np.full_like(x.S, lo_sigma)))
    )
    ceiling = engine(x.replace(sigma=np.full_like(x.S, hi_sigma)))
    scale = np.maximum(x.K, 1.0)
    expired = (x.T == 0) & np.isfinite(target)
    out[expired & np.isclose(target, intrinsic(x), rtol=0, atol=tol * scale)] = 0.0
    bad_expired = expired & ~np.isfinite(out)
    if bad_expired.any():
        counts["expired price differs from exercise value"] = int(bad_expired.sum())

    live = ~expired
    nonfinite = live & ~np.isfinite(target)
    at_floor = live & np.isfinite(target) & (np.abs(target - floor) <= tol * scale)
    below = live & np.isfinite(target) & (target < floor - tol * scale)
    above = live & np.isfinite(target) & (target >= ceiling)
    out[at_floor] = 0.0
    for label, mask in (
        ("not finite or invalid inputs", nonfinite | (live & ~np.isfinite(floor))),
        ("below the American lower bound", below),
        ("at or above the upper bound", above),
    ):
        if mask.any():
            counts[label] = int(mask.sum())
    solve = live & np.isfinite(target) & np.isfinite(floor) & ~at_floor & ~below & ~above
    if solve.any():
        idx = np.flatnonzero(solve)
        sub = x.select(idx)
        y = target[idx]
        a: np.ndarray = np.full(idx.size, lo_sigma)
        b: np.ndarray = np.full(idx.size, hi_sigma)
        fa: np.ndarray = floor[idx] - y
        fb: np.ndarray = ceiling[idx] - y
        side: np.ndarray = np.zeros(idx.size)
        result = np.full(idx.size, np.nan)
        active = np.ones(idx.size, dtype=bool)
        for _ in range(max_iter):
            c = np.where(active, (a * fb - b * fa) / (fb - fa), a)
            c = np.where(np.isfinite(c) & (c > a) & (c < b), c, 0.5 * (a + b))
            fc = engine(sub.replace(sigma=c)) - y
            # A degenerate tree only occurs at volatilities so low that the price
            # is the deterministic floor, i.e. below the target.
            fc = np.where(np.isfinite(fc), fc, -np.abs(y))
            done = active & (
                (np.abs(fc) <= tol * np.maximum(y, 1e-300) + 1e-300) | (b - a <= 1e-14 * b)
            )
            result[done] = c[done]
            active &= ~done
            if not active.any():
                break
            right = active & (fc > 0)
            left = active & (fc <= 0)
            # Illinois: halve the retained endpoint's value when it is kept twice.
            fa = np.where(right & (side == -1), 0.5 * fa, fa)
            fb = np.where(left & (side == 1), 0.5 * fb, fb)
            b = np.where(right, c, b)
            fb = np.where(right, fc, fb)
            a = np.where(left, c, a)
            fa = np.where(left, fc, fa)
            side = np.where(right, -1, np.where(left, 1, side))
        out[idx] = result
        if active.any():
            counts["not converged"] = int(active.sum())
    if counts:
        detail = ", ".join(f"{k}: {v}" for k, v in counts.items())
        handle_error(f"American implied volatility returned NaN for some rows ({detail})", on_error)
    return _shape(out, x.shape)
