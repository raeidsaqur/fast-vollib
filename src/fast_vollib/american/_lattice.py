"""Binomial lattice for American exercise.

Two trees are offered:

``"lr"`` (default)
    Leisen and Reimer (1996), with the Peizer-Pratt method-2 inversion.  The
    tree is centred on the strike, so the price converges smoothly at order
    ``1/N^2`` instead of oscillating.  The step count is forced odd, as the
    construction requires.
``"crr"``
    Cox, Ross and Rubinstein (1979).  Kept for comparison with textbook
    values.  It converges at order ``1/N`` and oscillates with the parity of
    ``N``.

Backward induction takes ``max(continuation, exercise)`` at every node.  The
same routine also returns the step-1 and step-2 node values, from which the
tree's own delta and gamma are read without re-pricing.

The NumPy kernel works on a ``(rows, N + 1)`` block, chunked so the block stays
within a fixed memory budget.  The Numba kernel loops over rows in parallel and
needs only one ``N + 1`` work vector per thread.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._common import (
    AmericanInputs,
    deterministic_american,
    european_price_rows,
    intrinsic,
    invalid_rows,
    never_early,
)

__all__ = ["DEFAULT_STEPS", "TREES", "lattice_price", "lattice_price_and_nodes"]

#: Default number of time steps.  Leisen-Reimer at 201 steps prices the
#: standard Haug reference grid to roughly 1e-4 relative accuracy.
DEFAULT_STEPS = 201

TREES: frozenset[str] = frozenset({"lr", "crr"})

#: Float64 cells per NumPy chunk (about 32 MiB per working array).
_CHUNK_CELLS = 1 << 22


def _check_steps(steps: Any, tree: str) -> int:
    if isinstance(steps, (bool, np.bool_)) or not isinstance(steps, (int, np.integer)):
        raise ValueError("steps must be an integer")
    steps = int(steps)
    if steps < 3:
        raise ValueError("steps must be at least 3")
    if tree not in TREES:
        raise ValueError(f"unknown tree {tree!r}; expected one of {sorted(TREES)}")
    if tree == "lr" and steps % 2 == 0:
        steps += 1
    return steps


def _pp_inversion(z: np.ndarray, n: int) -> np.ndarray:
    """Peizer-Pratt method-2 inversion ``h(z)`` used by Leisen-Reimer."""
    a = z / (n + 1.0 / 3.0 + 0.1 / (n + 1.0))
    return 0.5 + np.copysign(0.5, z) * np.sqrt(1.0 - np.exp(-(a * a) * (n + 1.0 / 6.0)))


def tree_parameters(
    S: np.ndarray, K: np.ndarray, T: np.ndarray, b: np.ndarray, sigma: np.ndarray, n: int, tree: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Up factor, down factor and risk-neutral up probability per row."""
    dt = T / n
    growth = np.exp(b * dt)
    if tree == "crr":
        u = np.exp(sigma * np.sqrt(dt))
        d = 1.0 / u
        p = (growth - d) / (u - d)
        return u, d, p
    vol = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (b + 0.5 * sigma * sigma) * T) / vol
    d2 = d1 - vol
    p = _pp_inversion(d2, n)
    p_bar = _pp_inversion(d1, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = growth * p_bar / p
        d = (growth - p * u) / (1.0 - p)
    return u, d, p


def _numpy_block(
    is_call: np.ndarray,
    S: np.ndarray,
    K: np.ndarray,
    r: np.ndarray,
    dt: np.ndarray,
    u: np.ndarray,
    d: np.ndarray,
    p: np.ndarray,
    n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sign = np.where(is_call, 1.0, -1.0)[:, None]
    log_s, log_d = np.log(S)[:, None], np.log(d)[:, None]
    log_ud = (np.log(u) - np.log(d))[:, None]
    j = np.arange(n + 1, dtype=np.float64)[None, :]
    strike = K[:, None]
    disc = np.exp(-r * dt)[:, None]
    pu = disc * p[:, None]
    pd = disc * (1.0 - p)[:, None]
    values = np.maximum(sign * (np.exp(log_s + n * log_d + j * log_ud) - strike), 0.0)
    step1 = step2 = None
    for i in range(n - 1, -1, -1):
        jj = j[:, : i + 1]
        spot = np.exp(log_s + i * log_d + jj * log_ud)
        continuation = pu * values[:, 1 : i + 2] + pd * values[:, : i + 1]
        values = np.maximum(continuation, sign * (spot - strike))
        if i == 2:
            step2 = values.copy()
        elif i == 1:
            step1 = values.copy()
    assert step1 is not None and step2 is not None
    return values[:, 0], step1, step2


def _numba_kernel() -> Any:
    from .._numba_lattice import american_lattice_rows

    return american_lattice_rows


def _numba_available() -> bool:
    try:
        import numba  # noqa: F401
    except ImportError:
        return False
    return True


def lattice_price_and_nodes(
    x: AmericanInputs,
    *,
    steps: int = DEFAULT_STEPS,
    tree: str = "lr",
    backend: str = "numpy",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Price rows and return the step-1 and step-2 node values and spots.

    Returns ``(price, nodes1, nodes2, spots2)`` where ``nodes1`` has shape
    ``(rows, 2)``, ``nodes2`` and ``spots2`` shape ``(rows, 3)``.  Node arrays
    are ``NaN`` for rows not priced on the tree (invalid, expired, zero spot,
    zero volatility, or no early exercise); callers that need tree Greeks must
    treat those rows separately.
    """
    n = _check_steps(steps, tree)
    if backend not in ("numpy", "numba"):
        raise ValueError("lattice backend must be 'numpy' or 'numba'")
    rows = x.S.size
    price = np.full(rows, np.nan)
    nodes1 = np.full((rows, 2), np.nan)
    nodes2 = np.full((rows, 3), np.nan)
    spots2 = np.full((rows, 3), np.nan)

    bad = invalid_rows(x)
    expired = ~bad & (x.T == 0)
    zero_spot = ~bad & ~expired & (x.S == 0)
    zero_vol = ~bad & ~expired & ~zero_spot & (x.sigma == 0)
    european = ~bad & ~expired & ~zero_spot & ~zero_vol & never_early(x)
    on_tree = ~(bad | expired | zero_spot | zero_vol | european)

    exercise_now = intrinsic(x)
    price[expired | zero_spot] = exercise_now[expired | zero_spot]
    if zero_vol.any():
        price[zero_vol] = deterministic_american(x)[zero_vol]
    if european.any():
        price[european] = european_price_rows(x)[european]
    if not on_tree.any():
        return price, nodes1, nodes2, spots2

    idx = np.flatnonzero(on_tree)
    S, K, T, r, b, sigma = (a[idx] for a in (x.S, x.K, x.T, x.r, x.b, x.sigma))
    is_call = x.is_call[idx]
    u, d, p = tree_parameters(S, K, T, b, sigma, n, tree)
    dt = T / n
    with np.errstate(invalid="ignore"):
        sane = (p > 0) & (p < 1) & (u > d) & (d > 0) & np.isfinite(u) & np.isfinite(d)
    if backend == "numba":
        kernel = _numba_kernel()
        v, n1, n2 = kernel(is_call, S, K, r, dt, u, d, p, n)
    else:
        v = np.empty(idx.size)
        n1 = np.empty((idx.size, 2))
        n2 = np.empty((idx.size, 3))
        chunk = max(1, _CHUNK_CELLS // (n + 1))
        for start in range(0, idx.size, chunk):
            sl = slice(start, start + chunk)
            v[sl], n1[sl], n2[sl] = _numpy_block(
                is_call[sl], S[sl], K[sl], r[sl], dt[sl], u[sl], d[sl], p[sl], n
            )
    v = np.where(sane, v, np.nan)
    # An American option is worth at least its European counterpart.  The tree's
    # discretisation error can leave it a hair below the closed form; clamp to it.
    sub = AmericanInputs(is_call, S, K, T, r, b, sigma, S.shape)
    v = np.maximum(v, european_price_rows(sub))
    price[idx] = v
    nodes1[idx] = np.where(sane[:, None], n1, np.nan)
    nodes2[idx] = np.where(sane[:, None], n2, np.nan)
    spots2[idx] = (S * d * d)[:, None] * (u / d)[:, None] ** np.arange(3.0)[None, :]
    return price, nodes1, nodes2, spots2


def lattice_price(
    x: AmericanInputs, *, steps: int = DEFAULT_STEPS, tree: str = "lr", backend: str = "numpy"
) -> np.ndarray:
    return lattice_price_and_nodes(x, steps=steps, tree=tree, backend=backend)[0]


def resolve_lattice_backend(backend: str) -> str:
    """Map a fast-vollib backend name onto a lattice kernel; never silently."""
    if backend == "auto":
        return "numba" if _numba_available() else "numpy"
    if backend == "numba":
        if not _numba_available():
            raise ImportError("backend='numba' requested but numba is not installed")
        return "numba"
    if backend == "numpy":
        return "numpy"
    from ..instruments.errors import UnsupportedInstrumentError

    raise UnsupportedInstrumentError(
        f"American lattice has no {backend!r} kernel; use backend='numpy' or 'numba'"
    )
