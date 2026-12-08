"""Input normalisation shared by the American engines.

Every supported model convention reduces to one generalised cost-of-carry
state ``(S, K, T, r, b, sigma)``:

* ``black_scholes``          -- spot ``S``, carry ``b = r``;
* ``black_scholes_merton``   -- spot ``S``, carry ``b = r - q``;
* ``black`` (Black-76)       -- the underlying is the futures price ``F``, which
  has zero drift under the risk-neutral measure, so ``b = 0``.

One kernel therefore serves all three conventions.  The carry mapping lives
here, in one place, so the lattice and the quadratic approximation cannot
disagree about it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import ndtr

__all__ = [
    "AMERICAN_METHODS",
    "AMERICAN_MODELS",
    "AmericanInputs",
    "european_carry_price",
    "never_early",
    "normalise",
]

#: Models with an American route.  Same vocabulary as ``ModelLiteral``.
AMERICAN_MODELS: frozenset[str] = frozenset({"black", "black_scholes", "black_scholes_merton"})

#: Engines.  Part of the request, never inferred: a request for one engine never
#: falls back to another.
AMERICAN_METHODS: frozenset[str] = frozenset({"lattice", "baw"})


class AmericanInputs:
    """Broadcast, validated float64 rows in cost-of-carry form."""

    __slots__ = ("is_call", "S", "K", "T", "r", "b", "sigma", "shape")

    def __init__(
        self,
        is_call: Any,
        S: Any,
        K: Any,
        T: Any,
        r: Any,
        b: Any,
        sigma: Any,
        shape: tuple[int, ...],
    ):
        self.is_call = is_call
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.b = b
        self.sigma = sigma
        self.shape = shape

    def replace(self, **changes: Any) -> "AmericanInputs":
        values = {name: getattr(self, name) for name in self.__slots__}
        values.update(changes)
        return AmericanInputs(**values)

    def select(self, rows: np.ndarray) -> "AmericanInputs":
        is_call = self.is_call[rows]
        return AmericanInputs(
            is_call,
            self.S[rows],
            self.K[rows],
            self.T[rows],
            self.r[rows],
            self.b[rows],
            self.sigma[rows],
            is_call.shape,
        )


def _flags(flag: Any) -> np.ndarray:
    raw = np.asarray(flag)
    if raw.dtype.kind in "US":
        lowered = np.char.lower(raw.astype(str))
        calls = np.isin(lowered, ("c", "call"))
        puts = np.isin(lowered, ("p", "put"))
        if not (calls | puts).all():
            raise ValueError("flag must be 'c'/'call' or 'p'/'put'")
        return calls
    if raw.dtype == object:
        values = np.asarray([getattr(x, "value", x) for x in raw.reshape(-1)])
        if values.dtype != object:
            return _flags(values.reshape(raw.shape))
    if raw.dtype.kind == "b":
        return raw.astype(bool)
    raise ValueError("flag must be strings 'c'/'p' (or a boolean is_call array)")


def normalise(
    flag: Any,
    S: Any,
    K: Any,
    T: Any,
    r: Any,
    sigma: Any,
    q: Any = None,
    *,
    model: str,
) -> AmericanInputs:
    """Broadcast inputs and map the model convention to a carry ``b``."""
    if model not in AMERICAN_MODELS:
        raise ValueError(f"unsupported model {model!r}; expected one of {sorted(AMERICAN_MODELS)}")
    if model == "black_scholes_merton":
        if q is None:
            raise ValueError(
                "Must pass a `q` to black scholes merton model (annualized continuous dividend yield)."
            )
    elif q is not None and model == "black_scholes" and np.any(np.asarray(q, dtype=float) != 0):
        raise ValueError("black_scholes has no dividend yield; use black_scholes_merton")
    is_call = _flags(flag)
    arrays = [np.asarray(x, dtype=np.float64) for x in (S, K, T, r, sigma)]
    qa = np.asarray(0.0 if q is None else q, dtype=np.float64)
    shape = np.broadcast_shapes(is_call.shape, qa.shape, *(a.shape for a in arrays))
    is_call = np.broadcast_to(is_call, shape).reshape(-1)
    S, K, T, r, sigma = (np.broadcast_to(a, shape).reshape(-1).copy() for a in arrays)
    qa = np.broadcast_to(qa, shape).reshape(-1)
    if model == "black":
        b = np.zeros_like(r)
    elif model == "black_scholes":
        b = r.copy()
    else:
        b = r - qa
    return AmericanInputs(is_call, S, K, T, r, b, sigma, shape)


def invalid_rows(x: AmericanInputs) -> np.ndarray:
    """Rows outside the pricing domain; they price to ``NaN``."""
    finite = np.isfinite(x.S) & np.isfinite(x.K) & np.isfinite(x.T) & np.isfinite(x.r)
    finite &= np.isfinite(x.b) & np.isfinite(x.sigma)
    return ~finite | (x.S < 0) | (x.K <= 0) | (x.T < 0) | (x.sigma < 0)


def intrinsic(x: AmericanInputs) -> np.ndarray:
    return np.where(x.is_call, np.maximum(x.S - x.K, 0.0), np.maximum(x.K - x.S, 0.0))


def never_early(x: AmericanInputs) -> np.ndarray:
    """Rows where early exercise is never optimal, so American equals European.

    In yield notation, a call needs ``q <= 0`` and ``q <= r``. By put-call
    symmetry, a put needs ``r <= 0`` and ``r <= q``. See Healy (2021),
    *Pricing American options under negative rates*, Propositions 1–2.
    """
    return np.where(x.is_call, (x.b >= x.r) & (x.b >= 0.0), (x.r <= 0.0) & (x.b <= 0.0))


def european_carry_price(x: AmericanInputs) -> np.ndarray:
    """Generalised Black-Scholes price with cost of carry ``b`` (Haug 2007, 1.1.6)."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        vol = x.sigma * np.sqrt(x.T)
        fwd_disc = x.S * np.exp((x.b - x.r) * x.T)
        k_disc = x.K * np.exp(-x.r * x.T)
        d1 = (np.log(x.S / x.K) + (x.b + 0.5 * x.sigma**2) * x.T) / vol
        d2 = d1 - vol
        call = fwd_disc * ndtr(d1) - k_disc * ndtr(d2)
        put = k_disc * ndtr(-d2) - fwd_disc * ndtr(-d1)
        price = np.where(x.is_call, call, put)
        # Zero total volatility: the discounted forward intrinsic value.
        deterministic = np.where(
            x.is_call, np.maximum(fwd_disc - k_disc, 0.0), np.maximum(k_disc - fwd_disc, 0.0)
        )
    return np.where(vol > 0, price, deterministic)


def deterministic_american(x: AmericanInputs) -> np.ndarray:
    """Exact American value at zero volatility.

    With ``sigma = 0`` the underlying follows ``S e^{bt}`` and the holder picks
    the best exercise time.  The discounted exercise value
    ``e^{-rt}(K - S e^{bt})`` (put) has a single interior stationary point
    ``t* = ln(rK / ((r - b) S)) / b``, shared with the call, so the optimum is
    at ``0``, ``T`` or ``t*`` clipped to ``[0, T]``.
    """
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio = (x.r * x.K) / ((x.r - x.b) * x.S)
        t_star = np.where((ratio > 0) & (x.b != 0), np.log(ratio) / x.b, 0.0)
        t_star = np.clip(np.nan_to_num(t_star, nan=0.0, posinf=0.0, neginf=0.0), 0.0, x.T)
    best = np.zeros_like(x.S)
    for t in (np.zeros_like(x.T), x.T, t_star):
        grown = x.S * np.exp(x.b * t)
        value = np.exp(-x.r * t) * np.where(x.is_call, grown - x.K, x.K - grown)
        best = np.maximum(best, value)
    return best


def european_price_rows(x: AmericanInputs) -> np.ndarray:
    """European price, used for the no-early-exercise rows; ``T = 0`` is intrinsic."""
    out = european_carry_price(x)
    return np.where(x.T > 0, out, intrinsic(x))


def analytic_prices(x: AmericanInputs) -> tuple[np.ndarray, np.ndarray]:
    """Price boundary and European rows, returning a mask for numerical pricing."""
    price = np.full(x.S.size, np.nan)
    valid = ~invalid_rows(x)
    expired = valid & (x.T == 0)
    price[expired] = intrinsic(x.select(expired))

    zero_spot = valid & ~expired & (x.S == 0)
    price[zero_spot & x.is_call] = 0.0
    zero_spot_put = zero_spot & ~x.is_call
    # The payoff is K at every exercise date. Under a negative rate, wait until expiry.
    price[zero_spot_put] = x.K[zero_spot_put] * np.exp(
        -np.minimum(x.r[zero_spot_put], 0.0) * x.T[zero_spot_put]
    )

    live = valid & ~expired & ~zero_spot
    deterministic = live & (x.sigma == 0)
    if deterministic.any():
        price[deterministic] = deterministic_american(x.select(deterministic))
    stochastic = live & ~deterministic
    european = stochastic & never_early(x)
    if european.any():
        price[european] = european_price_rows(x.select(european))
    return price, stochastic & ~european
