# American Exercise

`fast_vollib.american` prices American calls and puts, computes their Greeks
and inverts their prices for implied volatility. `AmericanOption` and
`AmericanOptionBatch` carry American terms through the instrument adapters, and
horizon P&L values American legs directly when you name the engine.

## Engines

Select a pricing method with `method=`.

| `method` | Algorithm | Accuracy | Use when |
|---|---|---|---|
| `"lattice"` | Binomial tree with exercise at every step. Leisen–Reimer (`tree="lr"`, default, odd step count) or Cox–Ross–Rubinstein (`tree="crr"`). | Converges with `steps`. At the default 201 steps, within about 3e-3 of the converged value on a 40-strike put. | Reference values, calibration, Greeks. |
| `"baw"` | Barone-Adesi–Whaley (1987) quadratic approximation, with a Newton solve for the critical price. | A few cents on a 100 strike up to one year. Overstates the premium most for high-volatility, out-of-the-money and long-dated rows. | Large grids where speed matters more than the third decimal. |

All three model conventions reduce to one cost-of-carry state:

| `model` | Underlying | Carry `b` |
|---|---|---|
| `black_scholes` | spot | `r` |
| `black_scholes_merton` | spot | `r − q` |
| `black` | futures price | `0` |

Both methods use the European closed form when early exercise is never optimal.
With effective yield `q = r − b`, this holds for calls when `q ≤ min(r, 0)`,
and for puts when `r ≤ min(q, 0)`. A call on a non-dividend-paying stock can
therefore have an early-exercise premium at a negative rate. Negative rates
can also produce two exercise boundaries. See [Healy, *Pricing American
options under negative rates*](https://arxiv.org/abs/2109.15157).

For non-positive rates, `"baw"` uses the NumPy lattice with the requested
`steps` and `tree` for rows that require numerical early-exercise pricing.
The quadratic approximation uses one exercise boundary with a perpetual-option
seed; the lattice allows exercise at every node without assuming a boundary
shape.

Expired rows return the exercise value. A zero-spot put pays the strike at
every exercise date, so its value is `K exp(−min(r, 0) T)`. Zero-spot calls
are worth zero. Zero-volatility rows return the exact deterministic optimum.
Rows outside the domain return `NaN`.

```python
from fast_vollib.american import american_price, american_greeks, american_implied_volatility

price = american_price("p", 36.0, 40.0, 1.0, 0.06, 0.2,
                       model="black_scholes", method="lattice", steps=1001)   # 4.486
greeks = american_greeks("p", 36.0, 40.0, 1.0, 0.06, 0.2,
                         model="black_scholes", method="lattice")
iv = american_implied_volatility(price, "p", 36.0, 40.0, 1.0, 0.06,
                                 model="black_scholes", method="lattice")      # 0.2
```

### Greeks

Units match `get_all_greeks`: theta per calendar day, and vega and rho per 1%
move. Rho holds the dividend yield fixed (or the futures price, under `black`).
On the lattice, delta and gamma come from the tree's first two steps. Theta,
vega and rho, and every BAW Greek, use finite differences. If the rate bump
crosses zero in BAW, both rho evaluations use the NumPy lattice so the
sensitivity is measured with a single pricing method.

### Implied volatility

`american_implied_volatility` brackets the volatility in `sigma_bounds` and runs
a vectorised Illinois search on the chosen engine. The row policy follows the
European solvers. An expired row with a valid price returns `0.0`. A price equal
to the zero-volatility American value returns `0.0`. Inside the exercise region
that value is the exercise value, and volatility is not identified there. A
price below that floor, at or above the value at the upper bound, or not finite
returns `NaN` and a signal that follows `on_error`.

### Backends

The lattice runs on NumPy, or on Numba when it is installed (`backend="auto"`
or `"numba"`). BAW runs on NumPy. Requesting `torch` or `jax` raises
`UnsupportedInstrumentError` instead of staging through NumPy. There is no
differentiable route.

Indicative throughput on a 4-core cloud container (10,000 BSM puts, maturities
up to 2 years):

| Engine | Backend | Steps | Rows/s |
|---|---|---|---|
| BAW | NumPy | — | ≈1,000,000 |
| Lattice | Numba | 101 | ≈70,000 |
| Lattice | Numba | 201 | ≈23,000 |
| Lattice | NumPy | 201 | ≈4,000 |

## Validation

The test suite (`tests/american`) checks the engines against:

- the published Barone-Adesi–Whaley table for American calls on futures
  (Haug 2007), to 2e-3;
- an independent textbook CRR tree, and a Bermudan version of it that
  reproduces the Longstaff–Schwartz (2001) finite-difference table (50 exercise
  dates a year), which the continuous-exercise lattice must dominate;
- the continuous-exercise reference value 4.4867 (S = 36, K = 40, r = 6%,
  σ = 20%, T = 1);
- no-arbitrage bounds on randomised grids, independent CRR comparisons at
  negative rates, and exact European equality where early exercise is never
  optimal;
- NumPy/Numba parity, agreement between tree and bumped Greeks, and implied
  volatility round trips.

## Instruments

```python
from fast_vollib.instruments import AmericanOption, VanillaMarketInputs, price_instrument

put = AmericanOption(underlier="ACME", option_type="put", strike=40.0, maturity=1.0)
market = VanillaMarketInputs(underlying=36.0, rate=0.06, volatility=0.2)
price_instrument(put, market, model="black_scholes", method="lattice", steps=401)
```

`price_instrument`, `greeks_instrument` and `implied_volatility_instrument` take
`method=` (required for American contracts, refused for European ones), `steps=`
and `tree=`. `capabilities(AmericanOption).exercise_methods` lists the engines.
`AmericanOption` and `EuropeanOption` are sibling types: neither is an instance
of the other, so an American contract never reaches a European kernel. Records
serialize with `instrument_type: "american_option"`.

## Horizon P&L and position Greeks

```python
from fast_vollib.pnl import AmericanPolicy, pnl_at_horizon, position_greeks

profile = pnl_at_horizon(snapshot, spots, horizons=..., market=..., model="black_scholes_merton",
                         backend="numpy", convention="act_365",
                         american=AmericanPolicy(method="lattice", steps=201))
```

Without `american=`, American legs are still refused. With it, American legs go
through the named engine and European legs keep the closed form in the same
chunked loop. The result has basis `"model_american"`, records the policy in
`vol_source`, and carries this caveat:

> American model value at each horizon, for a leg still alive at that horizon;
> exercise or assignment before the horizon is not path-modelled, and discrete
> dividends, delivery and pin risk are not modelled.

The same keyword works on `pnl_at_horizon_samples` and `position_greeks`.
`probability_of_profit` stays terminal-only. `european_proxy_profile` and
`european_proxy_samples` remain available as European illustrations.

## Not modelled

Discrete cash dividends, Bermudan exercise schedules, early-exercise boundary
reports, and differentiable (torch/JAX) American pricing.
