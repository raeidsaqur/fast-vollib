"""American legs valued directly in horizon P&L and position Greeks."""

from dataclasses import replace
from decimal import Decimal as D

import numpy as np
import pytest

from fast_vollib.american import american_greeks, american_price
from fast_vollib.instruments import VanillaMarketInputs
from fast_vollib.pnl import (
    AMERICAN_CAVEAT,
    AmericanPolicy,
    PnLError,
    PnLProfile,
    SurfaceSensitivityBand,
    SurfaceVolSamples,
    european_proxy_profile,
    plot_pnl,
    pnl_at_horizon,
    pnl_at_horizon_samples,
    position_greeks,
)
from fast_vollib.pnl.serialization import loads
from fast_vollib.portfolio import OptionLeg, Position, hypothetical_snapshot

from ._fixtures import NOW, WORLD
from .test_horizon import JointLaw, euro, market, maturity, snapshot, vol

ARGS = dict(model="black_scholes_merton", backend="numpy", convention="act_365")


def mixed_snapshot():
    legs = (
        OptionLeg(
            contract=euro("put", "95", american=True),
            quantity=2,
            allocated_entry=D(2),
            allocated_fees=D(1),
            leg_id="am_put",
        ),
        OptionLeg(
            contract=euro("call", "105", american=False),
            quantity=-3,
            allocated_entry=D(3),
            allocated_fees=D(1),
            leg_id="eu_call",
        ),
    )
    return hypothetical_snapshot(
        Position.from_legs(legs), valuation_time=NOW, knowledge_cutoff=NOW, world_id=WORLD
    )


@pytest.mark.parametrize("policy", [AmericanPolicy(method="lattice"), AmericanPolicy(method="baw")])
def test_mixed_book_prices_each_leg_with_its_own_route(policy):
    s = mixed_snapshot()
    T = maturity(s)
    horizons = (0.0, T / 2)
    spots = np.array([85.0, 100.0, 115.0])
    p = pnl_at_horizon(s, spots, horizons=horizons, market=market(), american=policy, **ARGS)
    assert isinstance(p, PnLProfile)
    assert p.meta.basis == "model_american"
    assert AMERICAN_CAVEAT in p.meta.caveat
    assert '"american"' in p.meta.vol_source and policy.method in p.meta.vol_source
    for hi, h in enumerate(horizons):
        am = american_price(
            "p",
            spots,
            95.0,
            T - h,
            0.03,
            0.2,
            0.01,
            model="black_scholes_merton",
            method=policy.method,
            steps=policy.steps,
        )
        size = float(s.position.legs[0].signed_size)
        np.testing.assert_allclose(p.leg_values[hi, :, 0], size * am, rtol=1e-12)
        # The European leg is unchanged by the policy.
        eu = pnl_at_horizon(
            replace(s, position=Position.from_legs((s.position.legs[1],))),
            spots,
            horizons=horizons,
            market=market(),
            **ARGS,
        )
        np.testing.assert_allclose(p.leg_values[hi, :, 1], eu.leg_values[hi, :, 0], rtol=1e-12)
    restored = loads(p.to_json())
    assert restored.meta.basis == "model_american"
    plt = pytest.importorskip("matplotlib.pyplot", reason="optional viz extra is not installed")
    figure = plot_pnl([p])
    assert any(
        "American model" in t.get_text() for ax in figure.axes for t in ax.get_legend().get_texts()
    )
    plt.close(figure)


def test_american_value_dominates_the_european_proxy():
    s = snapshot(american=True)
    args = dict(horizons=(0.0,), market=market(), **ARGS)
    proxy = european_proxy_profile(s, [80.0, 100.0, 120.0], **args)
    model = pnl_at_horizon(
        s, [80.0, 100.0, 120.0], american=AmericanPolicy(method="lattice"), **args
    )
    long_put = model.leg_values[..., 0] >= proxy.leg_values[..., 0] - 1e-12
    short_call = model.leg_values[..., 1] <= proxy.leg_values[..., 1] + 1e-12
    assert long_put.all() and short_call.all()


def test_policy_is_required_and_never_inferred():
    s = snapshot(american=True)
    args = dict(horizons=(0.0,), market=market(), **ARGS)
    with pytest.raises(PnLError, match="AmericanPolicy"):
        pnl_at_horizon(s, [100.0], **args)
    with pytest.raises(PnLError, match="at least one American"):
        pnl_at_horizon(snapshot(), [100.0], american=AmericanPolicy(method="baw"), **args)
    with pytest.raises(PnLError):
        AmericanPolicy(method="binomial")
    with pytest.raises(PnLError):
        AmericanPolicy(method="lattice", steps=2)


def test_american_surface_samples():
    s = snapshot(american=True)
    band = pnl_at_horizon_samples(
        s,
        [100.0],
        horizons=(0.0,),
        market=replace(market(), volatility=None),
        volatility=vol(SurfaceVolSamples, distribution=JointLaw()),
        american=AmericanPolicy(method="baw"),
        **ARGS,
    )
    assert isinstance(band, SurfaceSensitivityBand)
    assert band.meta.basis == "model_american"


def test_position_greeks_for_american_legs():
    s = mixed_snapshot()
    m = VanillaMarketInputs(underlying=100.0, rate=0.03, volatility=0.2, dividend_yield=0.01)
    with pytest.raises(PnLError, match="AmericanPolicy"):
        position_greeks(s, m, **ARGS)
    g = position_greeks(s, m, american=AmericanPolicy(method="lattice"), **ARGS)
    assert g.meta.basis == "model_american"
    direct = american_greeks(
        "p",
        100.0,
        95.0,
        maturity(s),
        0.03,
        0.2,
        0.01,
        model="black_scholes_merton",
        method="lattice",
    )
    for name, value in direct.items():
        assert g.per_leg[name][0] == pytest.approx(
            float(s.position.legs[0].signed_size) * value, rel=1e-12
        )
    european = position_greeks(
        replace(s, position=Position.from_legs((s.position.legs[1],))), m, **ARGS
    )
    for name in direct:
        assert g.per_leg[name][1] == pytest.approx(european.per_leg[name][0], rel=1e-12)
    assert loads(g.to_json()).meta.basis == "model_american"
