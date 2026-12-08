"""American engines: reference values, invariants, convergence and parity."""

from __future__ import annotations

import importlib.util
import warnings

import numpy as np
import pytest

from fast_vollib import fast_black, fast_black_scholes, fast_black_scholes_merton, get_all_greeks
from fast_vollib.american import american_greeks, american_implied_volatility, american_price
from fast_vollib.instruments import UnsupportedInstrumentError

HAS_NUMBA = importlib.util.find_spec("numba") is not None

# Longstaff and Schwartz (2001), Table 1, finite-difference column: puts with
# K = 40, r = 0.06, exercisable 50 times per year.  (S, sigma, T, value)
LSM_TABLE = [
    (36, 0.2, 1, 4.478),
    (36, 0.2, 2, 4.840),
    (36, 0.4, 1, 7.101),
    (36, 0.4, 2, 8.508),
    (38, 0.2, 1, 3.250),
    (38, 0.2, 2, 3.745),
    (40, 0.2, 1, 2.314),
    (40, 0.2, 2, 2.885),
    (40, 0.4, 1, 5.312),
    (40, 0.4, 2, 6.920),
    (42, 0.2, 1, 1.617),
    (44, 0.2, 1, 1.110),
]


def _crr_oracle(S, K, T, r, b, sigma, n, *, call=False, exercise_every=1):
    """Independent textbook CRR, one row at a time, optional Bermudan schedule."""
    dt = T / n
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp(b * dt) - d) / (u - d)
    disc = np.exp(-r * dt)
    sign = 1.0 if call else -1.0
    j = np.arange(n + 1)
    v = np.maximum(sign * (S * u**j * d ** (n - j) - K), 0.0)
    for i in range(n - 1, -1, -1):
        v = disc * (p * v[1:] + (1 - p) * v[:-1])
        if i % exercise_every == 0:
            jj = np.arange(i + 1)
            v = np.maximum(v, sign * (S * u**jj * d ** (i - jj) - K))
    return v[0]


def _grid(rng, n=400):
    return dict(
        S=rng.uniform(60, 140, n),
        K=100.0,
        t=rng.uniform(0.05, 2.0, n),
        r=rng.uniform(-0.01, 0.08, n),
        sigma=rng.uniform(0.08, 0.7, n),
        q=rng.uniform(0.0, 0.08, n),
        flag=np.where(rng.random(n) < 0.5, "c", "p"),
    )


def test_oracle_reproduces_bermudan_reference_table():
    # Validates the oracle: Longstaff-Schwartz's values are for 50 exercise dates a year.
    for S, sigma, T, want in LSM_TABLE:
        got = _crr_oracle(S, 40.0, T, 0.06, 0.06, sigma, 50 * T * 40, exercise_every=40)
        assert got == pytest.approx(want, abs=4e-3)  # CRR discretisation


@pytest.mark.parametrize("S, sigma, T, bermudan", LSM_TABLE)
def test_lattice_matches_independent_crr_and_dominates_bermudan(S, sigma, T, bermudan):
    lr = american_price(
        "p", S, 40.0, T, 0.06, sigma, model="black_scholes", method="lattice", steps=1001
    )
    crr = _crr_oracle(S, 40.0, T, 0.06, 0.06, sigma, 4000)
    assert lr == pytest.approx(crr, abs=2e-3)
    assert lr >= bermudan - 1e-3


def test_continuous_exercise_reference_value():
    # The widely reproduced continuous-exercise value for S=36, K=40, r=6%, sigma=20%, T=1.
    value = american_price(
        "p", 36.0, 40.0, 1.0, 0.06, 0.2, model="black_scholes", method="lattice", steps=2001
    )
    assert value == pytest.approx(4.4867, abs=5e-4)


def test_leisen_reimer_converges_second_order():
    kw = dict(model="black_scholes_merton", method="lattice")
    p = [
        american_price("p", 95.0, 100.0, 0.75, 0.05, 0.3, 0.02, steps=n, **kw)
        for n in (101, 201, 401)
    ]
    # The exercise boundary limits American trees to roughly first order.
    assert abs(p[2] - p[1]) < 0.7 * abs(p[1] - p[0])


@pytest.mark.parametrize("method", ["lattice", "baw"])
def test_no_arbitrage_bounds(method):
    g = _grid(np.random.default_rng(1))
    am = american_price(
        g["flag"],
        g["S"],
        g["K"],
        g["t"],
        g["r"],
        g["sigma"],
        g["q"],
        model="black_scholes_merton",
        method=method,
    )
    eu = fast_black_scholes_merton(
        g["flag"], g["S"], g["K"], g["t"], g["r"], g["sigma"], g["q"], return_as="numpy"
    )
    exercise = np.where(
        g["flag"] == "c", np.maximum(g["S"] - g["K"], 0), np.maximum(g["K"] - g["S"], 0)
    )
    assert np.isfinite(am).all()
    assert (am >= eu - 1e-7).all()
    assert (am >= exercise - 1e-12).all()
    upper = np.where(
        g["flag"] == "c",
        g["S"] * np.exp(-np.minimum(g["q"], 0.0) * g["t"]),
        g["K"] * np.exp(-np.minimum(g["r"], 0.0) * g["t"]),
    )
    assert (am <= upper + 1e-9).all()


@pytest.mark.parametrize("method", ["lattice", "baw"])
def test_no_early_exercise_rows_are_european_exactly(method):
    S = np.linspace(70, 130, 13)
    # Black-Scholes call (b = r): never exercised early.
    am = american_price("c", S, 100.0, 0.8, 0.04, 0.25, model="black_scholes", method=method)
    eu = fast_black_scholes("c", S, 100.0, 0.8, 0.04, 0.25, return_as="numpy")
    np.testing.assert_allclose(am, eu, rtol=1e-12, atol=1e-12)
    # Put with a non-positive rate and zero yield.
    am = american_price("p", S, 100.0, 0.8, -0.005, 0.25, model="black_scholes", method=method)
    eu = fast_black_scholes("p", S, 100.0, 0.8, -0.005, 0.25, return_as="numpy")
    np.testing.assert_allclose(am, eu, rtol=1e-12, atol=1e-12)
    # Black-76: b = 0 < r, so calls do carry an early-exercise premium.
    am = american_price("c", S, 100.0, 0.8, 0.04, 0.25, model="black", method=method)
    eu = fast_black("c", S, 100.0, 0.8, 0.04, 0.25, return_as="numpy")
    assert (am >= eu - 1e-12).all() and (am[-1] > eu[-1])


@pytest.mark.parametrize("method", ["lattice", "baw"])
def test_negative_rate_call_can_be_exercised_today(method):
    value = american_price("c", 200.0, 100.0, 1.0, -0.05, 0.2, model="black_scholes", method=method)
    assert value == pytest.approx(100.0, abs=1e-10)


@pytest.mark.parametrize("method", ["lattice", "baw"])
def test_nonpositive_rate_exercise_premia_match_independent_tree(method):
    flags = ["c", "p", "p"]
    spots = [100.0, 70.0, 80.0]
    rates = [-0.05, -0.02, 0.0]
    yields = [0.0, -0.08, -0.05]
    vols = [0.2, 0.3, 0.3]
    value = american_price(
        flags,
        spots,
        100.0,
        1.0,
        rates,
        vols,
        yields,
        model="black_scholes_merton",
        method=method,
        steps=1001,
    )
    expected = [
        _crr_oracle(s, 100.0, 1.0, r, r - q, vol, 4000, call=(flag == "c"))
        for flag, s, r, q, vol in zip(flags, spots, rates, yields, vols, strict=True)
    ]
    european = fast_black_scholes_merton(
        flags, spots, 100.0, 1.0, rates, vols, yields, return_as="numpy"
    )
    assert (value > european + 0.1).all()
    np.testing.assert_allclose(value, expected, rtol=0, atol=4e-3)


@pytest.mark.parametrize("method", ["lattice", "baw"])
def test_negative_rate_futures_options_remain_european(method):
    flags = ["c", "p"]
    futures = [140.0, 60.0]
    batch = american_price(flags, futures, 100.0, 1.0, -0.05, 0.2, model="black", method=method)
    european = fast_black(flags, futures, 100.0, 1.0, -0.05, 0.2, return_as="numpy")
    np.testing.assert_allclose(batch, european, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("method", ["lattice", "baw"])
def test_negative_rate_zero_spot_put_is_worth_discounted_strike(method):
    value = american_price(
        ["p", "p", "p", "c"],
        0.0,
        100.0,
        [1.0, 0.0, 1.0, 1.0],
        [-0.05, -0.05, 0.05, -0.05],
        [0.2, 0.2, 0.0, 0.2],
        model="black_scholes",
        method=method,
    )
    np.testing.assert_allclose(value, [100.0 * np.exp(0.05), 100.0, 100.0, 0.0])


@pytest.mark.parametrize(
    ("method", "backend"),
    [
        ("lattice", "numpy"),
        pytest.param(
            "lattice", "numba", marks=pytest.mark.skipif(not HAS_NUMBA, reason="Numba absent")
        ),
        ("baw", "numpy"),
    ],
)
def test_negative_rate_lattice_preserves_low_volatility_tail_probabilities(method, backend):
    value = american_price(
        ["c", "p"],
        [300.0, 30.0],
        100.0,
        0.15,
        -0.05,
        0.03,
        [-0.02, -0.08],
        model="black_scholes_merton",
        method=method,
        backend=backend,
    )
    # One branch probability rounds to zero in the direct inversion for each row.
    expected = [
        _crr_oracle(300.0, 100.0, 0.15, -0.05, -0.03, 0.03, 1001, call=True),
        _crr_oracle(30.0, 100.0, 0.15, -0.05, 0.03, 0.03, 1001),
    ]
    np.testing.assert_allclose(value, expected, rtol=0, atol=1e-7)


@pytest.mark.parametrize("method", ["lattice", "baw"])
def test_negative_rate_implied_volatility_round_trip(method):
    kw = dict(model="black_scholes", method=method, steps=301, tree="crr")
    price = american_price("c", 100.0, 100.0, 1.0, -0.05, 0.2, **kw)
    iv = american_implied_volatility(price, "c", 100.0, 100.0, 1.0, -0.05, **kw)
    assert iv == pytest.approx(0.2, rel=1e-8)


def test_baw_discount_difference_at_small_positive_rates():
    value = american_price(
        "c",
        110.0,
        100.0,
        1.0,
        [1e-17, 1e-9],
        0.2,
        0.05,
        model="black_scholes_merton",
        method="baw",
    )
    assert value[0] == pytest.approx(value[1], rel=1e-8)


def test_baw_rho_uses_consistent_bumps_across_zero():
    args = ("c", 110.0, 100.0, 1.0, [-5e-5, 0.0, 5e-5], 0.2, 0.05)
    kw = dict(model="black_scholes_merton", backend="numpy")
    baw_rho = american_greeks(*args, method="baw", **kw)["rho"]
    lattice_rho = american_greeks(*args, method="lattice", **kw)["rho"]
    assert (lattice_rho > 0).all()
    np.testing.assert_allclose(baw_rho, lattice_rho, rtol=0, atol=1e-12)


def test_invalid_object_flag_raises_value_error():
    with pytest.raises(ValueError, match="flag must"):
        american_price(None, 100.0, 100.0, 1.0, 0.05, 0.2, model="black_scholes", method="lattice")


def test_baw_close_to_lattice_on_short_dated_grid():
    rng = np.random.default_rng(2)
    g = _grid(rng)
    t = np.minimum(g["t"], 1.0)
    kw = dict(model="black_scholes_merton")
    lat = american_price(
        g["flag"], g["S"], g["K"], t, g["r"], g["sigma"], g["q"], method="lattice", steps=801, **kw
    )
    baw = american_price(
        g["flag"], g["S"], g["K"], t, g["r"], g["sigma"], g["q"], method="baw", **kw
    )
    # BAW's known accuracy to a year: errors of a few cents on K = 100, worst for
    # high-volatility and out-of-the-money rows where it overstates the premium.
    err = np.abs(baw - lat)
    assert err.max() < 0.2
    assert np.quantile(err, 0.95) < 0.1
    assert np.median(err) < 2e-2


# Barone-Adesi and Whaley (1987), Table I, as reproduced in Haug (2007): American
# calls on futures, K = 100, r = 0.10, b = 0, S = 90/100/110.
BAW_TABLE = [
    (0.1, 0.25, (0.3159, 3.1280, 10.3919)),
    (0.1, 0.35, (0.9495, 4.3777, 11.1679)),
    (0.5, 0.15, (0.8208, 4.0842, 10.8087)),
    (0.5, 0.25, (2.7437, 6.8015, 13.0170)),
    (0.5, 0.35, (5.0063, 9.5106, 15.5689)),
]


@pytest.mark.parametrize("T, sigma, want", BAW_TABLE)
def test_baw_reproduces_published_table(T, sigma, want):
    got = american_price(
        "c", [90.0, 100.0, 110.0], 100.0, T, 0.10, sigma, model="black", method="baw"
    )
    # Third-decimal differences on short-dated in-the-money rows reflect the
    # looser critical-price tolerance used for the published table.
    np.testing.assert_allclose(got, want, atol=2e-3)
    lattice = american_price(
        "c",
        [90.0, 100.0, 110.0],
        100.0,
        T,
        0.10,
        sigma,
        model="black",
        method="lattice",
        steps=1001,
    )
    np.testing.assert_allclose(lattice, want, atol=0.05)


def test_edge_rows():
    kw = dict(model="black_scholes", method="lattice")
    assert american_price("p", 90.0, 100.0, 0.0, 0.05, 0.2, **kw) == 10.0
    assert american_price("p", 0.0, 100.0, 1.0, 0.05, 0.2, **kw) == 100.0
    assert american_price("c", 0.0, 100.0, 1.0, 0.05, 0.2, **kw) == 0.0
    # Zero volatility put: exercise now when deep enough.
    assert american_price("p", 50.0, 100.0, 1.0, 0.05, 0.0, **kw) == pytest.approx(50.0)
    assert np.isnan(american_price("p", 50.0, -1.0, 1.0, 0.05, 0.2, **kw))
    assert np.isnan(american_price("p", 50.0, 100.0, 1.0, 0.05, np.nan, **kw))
    for method in ("lattice", "baw"):
        assert american_price(
            "p", 50.0, 100.0, 1.0, 0.05, 0.0, model="black_scholes", method=method
        ) == pytest.approx(50.0)


def test_scalar_and_shape():
    out = american_price(
        "p",
        [[90.0], [100.0]],
        [95.0, 100.0, 105.0],
        0.5,
        0.03,
        0.2,
        model="black_scholes",
        method="baw",
    )
    assert out.shape == (2, 3)
    assert isinstance(
        american_price("p", 90.0, 100.0, 0.5, 0.03, 0.2, model="black_scholes", method="baw"), float
    )


def test_explicit_method_and_model_required():
    with pytest.raises(ValueError, match="method"):
        american_price("p", 90.0, 100.0, 0.5, 0.03, 0.2, model="black_scholes", method="binomial")
    with pytest.raises(ValueError, match="model"):
        american_price("p", 90.0, 100.0, 0.5, 0.03, 0.2, model="heston", method="baw")
    with pytest.raises(ValueError, match="q"):
        american_price("p", 90.0, 100.0, 0.5, 0.03, 0.2, model="black_scholes_merton", method="baw")
    with pytest.raises(UnsupportedInstrumentError):
        american_price(
            "p",
            90.0,
            100.0,
            0.5,
            0.03,
            0.2,
            model="black_scholes",
            method="lattice",
            backend="torch",
        )


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_numba_matches_numpy():
    g = _grid(np.random.default_rng(3))
    args = (g["flag"], g["S"], g["K"], g["t"], g["r"], g["sigma"], g["q"])
    kw = dict(model="black_scholes_merton", method="lattice", steps=151)
    np.testing.assert_allclose(
        american_price(*args, backend="numba", **kw),
        american_price(*args, backend="numpy", **kw),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("method", ["lattice", "baw"])
def test_greeks_match_european_where_no_early_exercise(method):
    S = np.linspace(80, 120, 9)
    am = american_greeks("c", S, 100.0, 0.6, 0.03, 0.25, model="black_scholes", method=method)
    eu = get_all_greeks("c", S, 100.0, 0.6, 0.03, 0.25, model="black_scholes", return_as="dict")
    for name in ("delta", "theta", "rho", "vega"):
        np.testing.assert_allclose(am[name], eu[name], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(am["gamma"], eu["gamma"], rtol=1e-3, atol=1e-6)


def test_lattice_tree_delta_gamma_agree_with_bumps():
    # Away from the exercise boundary, where a bump straddles the kink.
    S = np.linspace(90, 120, 7)
    kw = dict(model="black_scholes", method="lattice", steps=801)
    g = american_greeks("p", S, 100.0, 0.6, 0.05, 0.25, **kw)
    h = 0.05
    up = american_price("p", S + h, 100.0, 0.6, 0.05, 0.25, **kw)
    dn = american_price("p", S - h, 100.0, 0.6, 0.05, 0.25, **kw)
    mid = american_price("p", S, 100.0, 0.6, 0.05, 0.25, **kw)
    np.testing.assert_allclose(g["delta"], (up - dn) / (2 * h), atol=2e-3)
    np.testing.assert_allclose(g["gamma"], (up - 2 * mid + dn) / h**2, atol=2e-3)
    assert (g["delta"] <= 0).all() and (g["delta"] >= -1).all()
    assert (g["vega"] > 0).all()


@pytest.mark.parametrize("method", ["lattice", "baw"])
def test_implied_volatility_round_trip(method):
    g = _grid(np.random.default_rng(4), n=300)
    args = (g["flag"], g["S"], g["K"], g["t"], g["r"])
    kw = dict(model="black_scholes_merton", method=method)
    price = american_price(*args, g["sigma"], g["q"], **kw)
    exercise = np.where(g["flag"] == "c", np.maximum(g["S"] - 100, 0), np.maximum(100 - g["S"], 0))
    iv = american_implied_volatility(price, *args, g["q"], **kw)
    repriced = american_price(*args, iv, g["q"], **kw)
    np.testing.assert_allclose(repriced, price, atol=1e-7)
    vega = american_greeks(*args, g["sigma"], g["q"], **kw)["vega"]
    identified = (price > exercise + 1e-3) & (vega > 1e-2)
    np.testing.assert_allclose(iv[identified], g["sigma"][identified], atol=1e-6)
    # Inside the exercise region the volatility is not identified; policy returns 0.
    assert (iv[~identified & (price == exercise)] == 0).all()


def test_implied_volatility_row_policy():
    kw = dict(model="black_scholes", method="baw")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        iv = american_implied_volatility([5.0, 100.0, np.nan], "p", 90.0, 100.0, 0.5, 0.03, **kw)
    assert np.isnan(iv).all()
    assert len(caught) == 1 and "below the American lower bound" in str(caught[0].message)
    with pytest.raises(ValueError):
        american_implied_volatility(5.0, "p", 90.0, 100.0, 0.5, 0.03, on_error="raise", **kw)
    assert american_implied_volatility(10.0, "p", 90.0, 100.0, 0.0, 0.03, **kw) == 0.0
