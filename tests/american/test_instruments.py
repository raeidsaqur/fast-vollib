"""American contracts through the instrument adapters."""

from __future__ import annotations

import numpy as np
import pytest

from fast_vollib.american import american_greeks, american_price
from fast_vollib.instruments import (
    AmericanOption,
    AmericanOptionBatch,
    EuropeanOption,
    EuropeanOptionBatch,
    ExerciseStyle,
    InstrumentValidationError,
    PricingModel,
    UnsupportedModelError,
    UnsupportedSolverError,
    VanillaMarketInputs,
    capabilities,
    greeks_instrument,
    implied_volatility_instrument,
    instrument_from_json,
    instrument_to_json,
    payoff,
    price_instrument,
)

MARKET = VanillaMarketInputs(underlying=36.0, rate=0.06, volatility=0.2, dividend_yield=0.01)


def _put(**kw):
    return AmericanOption(underlier="ACME", option_type="p", strike=40.0, maturity=1.0, **kw)


def test_types_are_siblings_not_subtypes():
    put = _put()
    assert put.exercise_style is ExerciseStyle.AMERICAN
    assert not isinstance(put, EuropeanOption)
    batch = AmericanOptionBatch.from_instruments([put])
    assert not isinstance(batch, EuropeanOptionBatch)
    with pytest.raises(InstrumentValidationError):
        AmericanOptionBatch.from_instruments(
            [EuropeanOption(underlier="ACME", option_type="p", strike=40.0, maturity=1.0)]
        )
    with pytest.raises(InstrumentValidationError):
        EuropeanOptionBatch.from_instruments([put])


@pytest.mark.parametrize("model", ["black", "black_scholes", "black_scholes_merton"])
@pytest.mark.parametrize("method", ["lattice", "baw"])
def test_adapter_delegates_exactly(model, method):
    put = _put(notional=-3.0)
    q = 0.01 if model == "black_scholes_merton" else None
    got = price_instrument(put, MARKET, model=model, method=method, steps=301)
    want = american_price("p", 36.0, 40.0, 1.0, 0.06, 0.2, q, model=model, method=method, steps=301)
    np.testing.assert_array_equal(got, [-3.0 * want])
    greeks = greeks_instrument(put, MARKET, model=model, method=method, steps=301)
    direct = american_greeks(
        "p", 36.0, 40.0, 1.0, 0.06, 0.2, q, model=model, method=method, steps=301
    )
    for name, value in direct.items():
        np.testing.assert_array_equal(greeks[name], [-3.0 * value])


def test_batch_and_iv_round_trip():
    batch = AmericanOptionBatch.from_arrays(
        option_type=["p", "p", "c"],
        strike=[36.0, 40.0, 44.0],
        maturity=[0.5, 1.0, 2.0],
        underlier="ACME",
        notional=[1.0, 2.0, -1.0],
    )
    prices = price_instrument(batch, MARKET, model="black_scholes_merton", method="lattice")
    observed = VanillaMarketInputs(underlying=36.0, rate=0.06, dividend_yield=0.01, price=prices)
    iv = implied_volatility_instrument(
        batch, observed, model="black_scholes_merton", method="lattice"
    )
    np.testing.assert_allclose(iv, 0.2, atol=1e-8)
    assert len(batch.instruments()) == 3
    assert AmericanOptionBatch.from_instruments(batch.instruments()).equals(batch)


def test_engine_is_required_and_never_substituted():
    put = _put()
    with pytest.raises(UnsupportedModelError, match="early-exercise"):
        price_instrument(put, MARKET, model="black_scholes")
    with pytest.raises(UnsupportedModelError, match="not an American"):
        price_instrument(
            EuropeanOption(underlier="ACME", option_type="p", strike=40.0, maturity=1.0),
            MARKET,
            model="black_scholes",
            method="lattice",
        )
    with pytest.raises(UnsupportedModelError, match="Unknown early-exercise"):
        price_instrument(put, MARKET, model="black_scholes", method="fd")
    with pytest.raises(UnsupportedSolverError):
        implied_volatility_instrument(
            put,
            VanillaMarketInputs(underlying=36.0, rate=0.06, price=5.0),
            model="black_scholes",
            method="lattice",
            return_native=True,
        )


def test_capabilities_and_serialization():
    caps = capabilities(AmericanOption)
    assert caps.exercise_methods == {"lattice", "baw"}
    assert caps.supports_price(PricingModel.BLACK_SCHOLES_MERTON)
    assert not caps.simulate and not caps.implied_volatility
    assert capabilities(EuropeanOption).exercise_methods == frozenset()
    put = _put(instrument_id="lot-1")
    assert instrument_from_json(instrument_to_json(put)) == put
    np.testing.assert_array_equal(payoff(put, np.array([30.0, 50.0])), [10.0, 0.0])
