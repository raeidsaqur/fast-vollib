import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from fast_vollib.processes import ForwardVarianceCurve, LognormalMixture, RoughBergomi
from fast_vollib.processes.rbergomi import _joint_covariance
from fast_vollib.simulation import SimulationValidationError, simulate


@pytest.mark.parametrize("H", [0.02, 0.12, 0.45])
def test_volterra_covariance(H):
    t = np.array([0.025, 0.1, 0.251])
    cov = _joint_covariance(t, H)
    for i, s in enumerate(t):
        for j, u in enumerate(t):
            end = min(s, u)
            wz = quad(lambda x: (u - x) ** (H - 0.5), 0, end)[0] * np.sqrt(2 * H)
            zz = (
                s ** (2 * H)
                if s == u
                else 2 * H * quad(lambda x: (s - x) ** (H - 0.5) * (u - x) ** (H - 0.5), 0, end)[0]
            )
            np.testing.assert_allclose([cov[i, 3 + j], cov[3 + i, 3 + j]], [wz, zz], rtol=1e-9)


def test_forward_variance_at_inserted_jump_and_pairing():
    curve = ForwardVarianceCurve((0.1, 1.0), (0.04, 0.09))
    model = RoughBergomi(0.12, 0.0, -0.6, curve)
    s = simulate(
        "X",
        model,
        initial_state={"spot": 1.0, "variance": 0.04},
        time_grid=[0.0, 0.05, 0.25],
        rng=47,
        n_paths=32,
        antithetic=True,
    )
    np.testing.assert_allclose(np.log(s.spot[:16, -1] * s.spot[16:, -1]), -0.0175, atol=1e-14)
    np.testing.assert_equal(s.state("variance")[0], [0.04, 0.04, 0.09])
    with pytest.raises(SimulationValidationError):
        RoughBergomi.risk_neutral(rate=0.0, H=0.12, eta=1.0, rho=0.5, xi0=0.04)


def test_rough_log_variance_and_replay():
    model = RoughBergomi(0.1, 1.5, -0.7, 0.04)
    kw = dict(
        initial_state={"spot": 100.0, "variance": 0.04},
        time_grid=[0.0, 0.06, 0.25],
        n_paths=32768,
        rng=23,
        antithetic=True,
    )
    scenario = simulate("X", model, **kw)
    np.testing.assert_array_equal(scenario.states, simulate("X", model, **kw).states)
    v = np.log(scenario.state("variance")[:, -1] / 0.04)
    expected = 1.5**2 * 0.25**0.2
    assert abs(v.mean() + expected / 2) < 1e-12
    assert abs(v.var() / expected - 1) < 0.06


def test_mixture_cdf_and_discount_free_europeans():
    vols = np.array([0.1, 0.4])
    model = LognormalMixture(tuple(vols), (0.5, 0.5))
    times = np.linspace(0, 0.25, 51)
    s = simulate("X", model, initial_state=100.0, time_grid=times, n_paths=24000, rng=647)
    for maturity in [0.05, 0.1, 0.25]:
        spot = s.spot[:, round(maturity / 0.005)]
        for strike in (85, 100, 115):
            v = vols * np.sqrt(maturity)
            d = np.log(100 / strike) / v + 0.5 * v
            assert abs(np.mean(spot <= strike) - ndtr(v - d).mean()) < 0.016
            put = np.maximum(strike - spot, 0.0)
            target = (strike * ndtr(v - d) - 100 * ndtr(-d)).mean()
            assert abs(put.mean() - target) < 0.035 + 4 * put.std() / np.sqrt(len(spot))


def test_mixture_projection_changes_conditional_transitions():
    # A large early move reveals the persistent component of a whole-path pool.
    times = np.linspace(0, 1, 65)
    levels = np.repeat([0.1, 0.4], 16000)[:, None]
    returns = (
        np.random.default_rng(903).normal(size=(len(levels), 64)) * levels / 8 - levels**2 / 128
    )
    pooled = np.pad(np.cumsum(returns, axis=1), ((0, 0), (1, 0)))
    projected = np.log(
        simulate(
            "X",
            LognormalMixture((0.1, 0.4), (0.5, 0.5)),
            initial_state=1.0,
            time_grid=times,
            n_paths=len(levels),
            rng=904,
        ).spot
    )

    def next_variance(paths):
        realized = np.mean(np.diff(paths[:, :33], axis=1) ** 2, axis=1) * 64
        mask = (realized > 0.09) & (np.abs(paths[:, 32]) < 0.06)
        assert mask.sum() > 200
        return np.mean(np.diff(paths[mask, 32:], axis=1) ** 2) * 64

    assert next_variance(pooled) > next_variance(projected) + 0.025
