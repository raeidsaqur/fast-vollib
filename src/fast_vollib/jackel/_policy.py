# Author: Raeid Saqur
# Date: 2026-11-19
"""Row policy shared by the Jäckel full-model wrappers (NumPy, PyTorch, JAX).

The wrappers use the same classification and ``on_error`` signal as the Halley backends
(``backends._iv_common``): bounds in double-double precision; T = 0 and quotes exactly at
intrinsic return 0.0; zero prices, prices below intrinsic or at/above the upper bound and invalid
inputs return NaN with one aggregated warning/error per call. Interior rows are handed to the
solver as an out-of-the-money call on the discounted forward/strike pair (Fo <= Ko) at the time
value; Black prices are homogeneous in (price, F, K), so this is the same problem in normalised
form, per row, with no host fallback.

Domain: the Jäckel solver works on the normalised price beta = tv / sqrt(Fo Ko). Rows with
beta below the smallest normal double are refused (NaN with the signal): there beta itself is
sub-normal and the solver's lower-branch objective has lost its precision. The Halley solver
accepts those rows.

Verification: every solved row is repriced on its better-conditioned side, the time value
c(s) = Fo N(d1) - Ko N(d2) or the distance to the upper bound u(s) = Fo N(-d1) + Ko N(d2)
(no cancellation), and must reproduce the quote's value to within the quote's own rounding
(half an ulp of the price) plus VERIFY_RTOL relative. Otherwise the
row is reported as not converged (NaN with the signal) rather than returned as a wrong finite
volatility. This happens close to the upper bound, where the solver's normalised price leaves
too little of b_max - beta, and for near-at-the-money rows with tiny beta.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import log_ndtr, ndtr

from ..backends import _iv_common as _ivc

#: Agreement required between the repriced value and the quote's value (see module doc): half an
#: ulp of the quoted price (the quote's own rounding interval) plus VERIFY_RTOL of the target.
#: Wider bands (one or two ulps) were measured to let wrong volatilities through and are not used.
VERIFY_RTOL = 1e-8

#: Bracket growth and iteration caps of the upper-side re-solve (``_upper_polish``). Newton's
#: method converges in a handful of steps; the caps bound the bisection fallback (s doubles from
#: at most ~1e-308 to beyond the root; 2**-52 relative width after ~60 halvings).
_POLISH_MAX_DOUBLINGS = 1100
_POLISH_MAX_ITERS = 100
_POLISH_NATIVE_ITERS = 16
_LN_SQRT_2PI = float(0.5 * np.log(2.0 * np.pi))


@dataclass
class Prepared:
    shape: tuple
    result: np.ndarray  # NaN, 0.0 on zero-volatility rows
    code: np.ndarray  # int8 row codes
    solve: np.ndarray  # flat indices of the rows to solve
    beta: np.ndarray  # normalised out-of-the-money price, per solved row
    x: np.ndarray  # -|ln(F/K)|, per solved row
    price: np.ndarray
    tv: np.ndarray
    gap: np.ndarray
    fo: np.ndarray
    ko: np.ndarray
    t: np.ndarray


def prepare(model: str, price: Any, s: Any, k: Any, t: Any, r: Any, flag: Any, q: Any) -> Prepared:
    shape, price, s, k, t, r, flag, q = _ivc.flatten_inputs(price, s, k, t, r, flag, q)
    qv = q if (q is not None and model == "black_scholes_merton") else np.zeros_like(r)
    rows = _ivc.classify_np(model, price, s, k, t, r, qv, flag == "c")
    code = rows["code"]
    result = np.full(price.shape, np.nan)
    result[rows["zero_vol"]] = 0.0
    idx = np.flatnonzero(rows["interior"])
    tv, gap, fo, ko, a = (rows[key][idx] for key in ("tv", "gap", "Fo", "Ko", "a"))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        beta = tv / (np.sqrt(fo) * np.sqrt(ko))
    outside = ~(beta >= _ivc.JAECKEL_BETA_MIN)
    code[idx[outside]] = _ivc.OUTSIDE_DOMAIN
    keep = ~outside
    return Prepared(
        shape,
        result,
        code,
        idx[keep],
        beta[keep],
        a[keep],
        price[idx][keep],
        tv[keep],
        gap[keep],
        fo[keep],
        ko[keep],
        t[idx][keep],
    )


def _reprices(prep: Prepared, sigma: np.ndarray) -> np.ndarray:
    """True where sigma reproduces the quote on its better-conditioned side."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        s = sigma * np.sqrt(prep.t)
        d1 = prep.x / s + 0.5 * s
        d2 = d1 - s
        upper = prep.gap < prep.tv
        model = np.where(
            upper,
            prep.fo * ndtr(-d1) + prep.ko * ndtr(d2),
            prep.fo * ndtr(d1) - prep.ko * ndtr(d2),
        )
        target = np.where(upper, prep.gap, prep.tv)
        band = 0.5 * np.spacing(prep.price) + VERIFY_RTOL * target
        return np.abs(model - target) <= band


def _log_gap_and_slope(
    x: np.ndarray, s: np.ndarray, ln_fo: np.ndarray, ln_ko: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """ln u(s) and d ln u / ds for u(s) = Fo N(-d1) + Ko N(d2), evaluated in log space.

    u is the distance of the out-of-the-money call price to its upper bound Fo: a sum of two
    positive terms (no cancellation), and log_ndtr keeps its relative accuracy far in the tail,
    where N(-d1) and N(d2) underflow. du/ds = -Fo phi(d1) (= -vega in total volatility s).
    """
    d1 = x / s + 0.5 * s
    d2 = d1 - s
    ln_u = np.logaddexp(ln_fo + log_ndtr(-d1), ln_ko + log_ndtr(d2))
    slope = -np.exp(ln_fo - 0.5 * d1 * d1 - _LN_SQRT_2PI - ln_u)
    return ln_u, slope


def _upper_polish(prep: Prepared, sigma: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Re-solve rows close to the upper bound on the distance to that bound.

    The Jäckel solver receives only the normalised price beta, so near the upper bound it sees
    b_max - beta after the subtraction has lost most of its digits: its root is inaccurate (or
    beta has rounded onto b_max and no root is returned). The classification has the distance to
    the bound, ``gap``, in double-double. This solves ln u(s) = ln gap (u as in
    ``_log_gap_and_slope``) by Newton's method in total volatility s, safeguarded by a bracket
    [lo, hi] with u(lo) > gap > u(hi) that every iterate tightens (bisection when a Newton step
    leaves it). u decreases strictly from Fo at s = 0 to 0, so the root is unique.

    Returns annualised volatilities for ``rows`` (indices into the solved rows); NaN where no
    root was bracketed. The result is not trusted here: ``finish`` reprices it with the same
    verification as every other row.
    """
    x = prep.x[rows]
    t = prep.t[rows]
    ln_fo = np.log(prep.fo[rows])
    ln_ko = np.log(prep.ko[rows])
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        ln_gap = np.log(prep.gap[rows])
        s0 = sigma[rows] * np.sqrt(t)
        # upper bracket: from the solver's root (or 1) double until u(hi) < gap
        hi = np.where(np.isfinite(s0) & (s0 > 0.0), s0, 1.0)
        lo = np.zeros_like(hi)
        for _ in range(_POLISH_MAX_DOUBLINGS):
            f_hi = _log_gap_and_slope(x, hi, ln_fo, ln_ko)[0] - ln_gap
            grow = f_hi >= 0.0
            if not grow.any():
                break
            lo = np.where(grow, hi, lo)
            hi = np.where(grow, 2.0 * hi, hi)
        ok = (_log_gap_and_slope(x, hi, ln_fo, ln_ko)[0] - ln_gap) < 0.0
        s = np.where(np.isfinite(s0) & (s0 > lo) & (s0 < hi), s0, 0.5 * (lo + hi))
        for _ in range(_POLISH_MAX_ITERS):
            ln_u, slope = _log_gap_and_slope(x, s, ln_fo, ln_ko)
            f = ln_u - ln_gap
            lo = np.where(f > 0.0, s, lo)
            hi = np.where(f < 0.0, s, hi)
            step = f / slope
            newton = s - step
            inside = np.isfinite(newton) & (newton > lo) & (newton < hi)
            s_new = np.where(inside, newton, 0.5 * (lo + hi))
            done = (f == 0.0) | (np.abs(s_new - s) <= 4.0 * np.spacing(s))
            s = np.where(done, s, s_new)
            if done.all():
                break
        return np.where(ok, s / np.sqrt(t), np.nan)


def finish(prep: Prepared, sigma: np.ndarray, on_error: str) -> np.ndarray:
    """Store the solved volatilities; non-finite or non-positive ones are 'not converged'.

    Rows on the upper side (``gap < tv``) that fail the repricing check are re-solved on the
    distance to the upper bound (``_upper_polish``) and must then pass the same check.
    """
    sigma = np.asarray(sigma, dtype=np.float64)
    good = np.isfinite(sigma) & (sigma > 0.0)
    good &= _reprices(prep, np.where(good, sigma, 1.0))
    retry = np.flatnonzero(~good & (prep.gap < prep.tv))
    if retry.size:
        sigma = sigma.copy()
        polished = _upper_polish(prep, sigma, retry)
        sigma[retry] = polished
        valid = np.isfinite(sigma) & (sigma > 0.0)
        good[retry] = valid[retry] & _reprices(prep, np.where(valid, sigma, 1.0))[retry]
    prep.result[prep.solve] = np.where(good, sigma, np.nan)
    prep.code[prep.solve[~good]] = _ivc.NOT_CONVERGED
    _ivc.report_row_errors(_ivc.count_codes(prep.code), prep.code.size, on_error)
    return prep.result.reshape(prep.shape)


def _upper_polish_native(xp: Any, x: Any, t: Any, fo: Any, ko: Any, gap: Any, sigma: Any) -> Any:
    """``_upper_polish`` on native torch / JAX arrays, traceable: a fixed number of Newton steps.

    Starts from the solver's root, or where it returned none, from the x = 0 inverse
    s0 = -2 N^-1(gap / (Fo + Ko)). ln u is concave and decreasing in s, so Newton's method
    approaches the root monotonically after its first step; a step to s <= 0 is replaced by
    halving s. Applied to every row (masked by the caller); the result is checked by the caller.
    """
    is_torch = xp.__name__.startswith("torch")
    if is_torch:
        import torch

        log_ndtr, ndtri = torch.special.log_ndtr, torch.special.ndtri
    else:
        from jax.scipy import special as jss

        log_ndtr, ndtri = jss.log_ndtr, jss.ndtri
    sqrt_t = xp.sqrt(t)
    ln_fo = xp.log(fo)
    ln_ko = xp.log(ko)
    ln_gap = xp.log(gap)
    seed = -2.0 * ndtri(xp.clip(gap / (fo + ko), 1e-300, 0.5))
    s = sigma * sqrt_t
    s = xp.where(xp.isfinite(s) & (s > 0.0), s, seed)

    def newton_step(s: Any) -> Any:
        d1 = x / s + 0.5 * s
        d2 = d1 - s
        ln_u = xp.logaddexp(ln_fo + log_ndtr(-d1), ln_ko + log_ndtr(d2))
        slope = -xp.exp(ln_fo - 0.5 * d1 * d1 - _LN_SQRT_2PI - ln_u)
        step = s - (ln_u - ln_gap) / slope
        return xp.where(xp.isfinite(step) & (step > 0.0), step, 0.5 * s)

    if is_torch:
        for _ in range(_POLISH_NATIVE_ITERS):
            s = newton_step(s)
    else:
        from jax import lax

        s = lax.fori_loop(0, _POLISH_NATIVE_ITERS, lambda _, val: newton_step(val), s)
    return s / sqrt_t


def solve_native(
    xp: Any,
    ndtr: Any,
    solver: Any,
    model: str,
    price: Any,
    s: Any,
    k: Any,
    t: Any,
    r: Any,
    q: Any,
    is_call: Any,
    zero_vol_value: float = 0.0,
) -> tuple[Any, Any, Any]:
    """The same row policy on native torch / JAX arrays (traceable; used by the autograd wrappers).

    ``solver(tv, fo, ko, t)`` returns annualised volatilities for an out-of-the-money call on
    (fo, ko) at time value tv. Returns ``(sigma, invalid, code)``: sigma is NaN on refused rows
    and ``zero_vol_value`` on zero-volatility rows (T = 0, quote exactly at intrinsic); ``invalid`` marks rows without a well-defined solution
    (for the implicit-function backward); ``code`` holds the row codes.
    """
    rows = _ivc.classify(xp, model, price, s, k, t, r, q, is_call)
    exact = _ivc.classify(xp, model, price, s, k, t, r, q, is_call, precise=True)
    near = rows["near"]
    rows = {key: xp.where(near, exact[key], value) for key, value in rows.items()}
    interior = rows["interior"]
    one = xp.ones_like(price)
    tv = xp.where(interior, rows["tv"], one)
    gap = xp.where(interior, rows["gap"], one)
    fo = xp.where(interior, rows["Fo"], one)
    ko = xp.where(interior, rows["Ko"], one)
    a = xp.where(interior, rows["a"], -one)
    tt = xp.where(interior, t, one)
    beta = tv / (xp.sqrt(fo) * xp.sqrt(ko))
    outside = interior & ~(beta >= _ivc.JAECKEL_BETA_MIN)
    solve = interior & ~outside
    sigma = solver(tv, fo, ko, tt)
    upper = gap < tv
    target = xp.where(upper, gap, tv)
    spacing = xp.nextafter(price, xp.full_like(price, float("inf"))) - price
    band = 0.5 * spacing + VERIFY_RTOL * target

    def verified(sig: Any) -> Any:
        finite = xp.isfinite(sig) & (sig > 0.0)
        sv = xp.where(finite, sig, one) * xp.sqrt(tt)
        d1 = a / sv + 0.5 * sv
        d2 = d1 - sv
        value = xp.where(upper, fo * ndtr(-d1) + ko * ndtr(d2), fo * ndtr(d1) - ko * ndtr(d2))
        return solve & finite & (xp.abs(value - target) <= band)

    good = verified(sigma)
    retry = solve & upper & ~good

    def polish() -> tuple[Any, Any]:
        polished = _upper_polish_native(xp, a, tt, fo, ko, gap, sigma)
        return xp.where(retry, polished, sigma), good | (retry & verified(polished))

    if xp.__name__.startswith("torch"):
        if xp.compiler.is_compiling() or xp.jit.is_tracing() or bool(xp.any(retry)):
            sigma, good = polish()
    else:
        from jax import lax

        sigma, good = lax.cond(xp.any(retry), polish, lambda: (sigma, good))
    code = rows["code"]
    code = xp.where(outside, _ivc.OUTSIDE_DOMAIN, code)
    code = xp.where(solve & ~good, _ivc.NOT_CONVERGED, code)
    out = xp.where(good, sigma, xp.full_like(price, float("nan")))
    out = xp.where(rows["zero_vol"], xp.full_like(price, zero_vol_value), out)
    return out, ~good, code


def report_codes(code: Any, on_error: str) -> None:
    """Aggregated on_error signal from a (host-convertible) array of row codes."""
    values = np.asarray(code)
    _ivc.report_row_errors(_ivc.count_codes(values), values.size, on_error)
