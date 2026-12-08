"""Barone-Adesi and Whaley (1987) quadratic approximation.

The early-exercise premium is approximated by the solution of a quadratic
ordinary differential equation, anchored at a critical spot price found by
Newton iteration.  Follows the presentation in Haug, *The Complete Guide to
Option Pricing Formulas* (2nd ed., 2007), section 3.3.

Accuracy is about ``1e-3`` relative for maturities up to a year and degrades
for long-dated, deep in-the-money puts.  Use the lattice when that matters.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from ._common import (
    AmericanInputs,
    analytic_prices,
    european_carry_price,
)
from ._lattice import DEFAULT_STEPS, lattice_price

__all__ = ["baw_price"]

_MAX_ITER = 200
_TOL = 1e-10


def _npdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)


def _critical_price(
    is_call: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    r: np.ndarray,
    b: np.ndarray,
    sigma: np.ndarray,
    q_exp: np.ndarray,
    m_over_k: np.ndarray,
) -> np.ndarray:
    """Newton iteration for the critical spot (Haug 2007, 3.3.1)."""
    nn = 2.0 * b / sigma**2
    vol = sigma * np.sqrt(T)
    carry = np.exp((b - r) * T)
    # Seed from the perpetual critical price.
    root_inf = np.sqrt((nn - 1.0) ** 2 + 4.0 * 2.0 * r / sigma**2)
    q_inf = np.where(is_call, (-(nn - 1.0) + root_inf) / 2.0, (-(nn - 1.0) - root_inf) / 2.0)
    s_inf = K / (1.0 - 1.0 / q_inf)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        h_call = -(b * T + 2.0 * vol) * K / (s_inf - K)
        h_put = (b * T - 2.0 * vol) * K / (K - s_inf)
        seed_call = K + (s_inf - K) * (1.0 - np.exp(h_call))
        seed_put = s_inf + (K - s_inf) * np.exp(h_put)
    s = np.where(is_call, seed_call, seed_put)
    s = np.where(np.isfinite(s) & (s > 0), s, K)
    sign = np.where(is_call, 1.0, -1.0)
    active = np.ones(s.shape, dtype=bool)
    for _ in range(_MAX_ITER):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            d1 = (np.log(s / K) + (b + 0.5 * sigma**2) * T) / vol
            cdf = ndtr(sign * d1)
            euro = european_carry_price(AmericanInputs(is_call, s, K, T, r, b, sigma, s.shape))
            lhs = sign * (s - K)
            rhs = euro + sign * (1.0 - carry * cdf) * s / q_exp
            slope = (
                sign * carry * cdf * (1.0 - 1.0 / q_exp) + (sign - carry * _npdf(d1) / vol) / q_exp
            )
            if not np.isfinite(slope).all():
                slope = np.where(np.isfinite(slope), slope, 0.0)
            # Haug's update, written once for both signs.
            new = np.where(
                is_call,
                (K + rhs - slope * s) / (1.0 - slope),
                (K - rhs + slope * s) / (1.0 + slope),
            )
        new = np.where(np.isfinite(new) & (new > 0), new, s)
        done = np.abs(lhs - rhs) / K < _TOL
        active &= ~done
        s = np.where(active, new, s)
        if not active.any():
            break
    return s


def baw_price(x: AmericanInputs, *, steps: int = DEFAULT_STEPS, tree: str = "lr") -> np.ndarray:
    """Use the quadratic approximation at positive rates and the lattice otherwise."""
    price, live = analytic_prices(x)
    # The quadratic approximation assumes a single early-exercise boundary and
    # seeds it from a perpetual option. Neither is reliable at non-positive rates.
    on_lattice = live & (x.r <= 0.0)
    if on_lattice.any():
        price[on_lattice] = lattice_price(x.select(on_lattice), steps=steps, tree=tree)
    live &= ~on_lattice
    if not live.any():
        return price

    idx = np.flatnonzero(live)
    is_call = x.is_call[idx]
    S, K, T, r, b, sigma = (a[idx] for a in (x.S, x.K, x.T, x.r, x.b, x.sigma))
    sub = AmericanInputs(is_call, S, K, T, r, b, sigma, S.shape)
    nn = 2.0 * b / sigma**2
    # Compute the positive-rate discount difference accurately as r approaches zero.
    k_fac = -np.expm1(-r * T)
    r_over_k = np.divide(r, k_fac, out=1.0 / T, where=k_fac != 0.0)
    m_over_k = 2.0 * r_over_k / sigma**2
    root = np.sqrt((nn - 1.0) ** 2 + 4.0 * m_over_k)
    q_exp = np.where(is_call, (-(nn - 1.0) + root) / 2.0, (-(nn - 1.0) - root) / 2.0)
    s_crit = _critical_price(is_call, K, T, r, b, sigma, q_exp, m_over_k)

    sign = np.where(is_call, 1.0, -1.0)
    vol = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        d1 = (np.log(s_crit / K) + (b + 0.5 * sigma**2) * T) / vol
        a_coef = sign * (s_crit / q_exp) * (1.0 - np.exp((b - r) * T) * ndtr(sign * d1))
        euro = european_carry_price(sub)
        premium = a_coef * (S / s_crit) ** q_exp
    continuation = np.where(is_call, S < s_crit, S > s_crit)
    exercise = sign * (S - K)
    value = np.where(continuation, euro + premium, exercise)
    # The approximation can undershoot the hard lower bounds by rounding.
    value = np.maximum(value, np.maximum(euro, np.maximum(exercise, 0.0)))
    price[idx] = value
    return price
