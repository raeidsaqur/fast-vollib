import numpy as np
import pytest

from fast_vollib.processes import ForwardVarianceCurve, RoughBergomi
from fast_vollib.surface.errors import MissingMarketStateError
from fast_vollib.surface.fitting import RoughBergomiIVSurface
from fast_vollib.surface.market import SurfaceMarket
from fast_vollib.surface.points import SurfacePoints


def test_flat_smile_and_row_order():
    surface = RoughBergomiIVSurface(RoughBergomi(0.1, 0.0, -0.7, 0.04), seed=31, n_paths=8192)
    points = SurfacePoints([0.03, -0.03, 0.0], [0.25, 0.25, 0.5])
    market = SurfaceMarket.flat(forward=103.0, rate=0.04, carry=0.02)
    with pytest.raises(MissingMarketStateError):
        surface.evaluate(points)
    iv = surface.evaluate(points, market=market).iv
    np.testing.assert_allclose(iv, 0.2, atol=0.009)
    np.testing.assert_equal(
        surface.evaluate(SurfacePoints(points.k[::-1], points.T[::-1]), market=market).iv, iv[::-1]
    )


def test_atm_initializer_recovers_integrated_variance():
    curve = ForwardVarianceCurve.from_atm_iv([0.1, 0.25], [0.2, np.sqrt(0.0175 / 0.25)])
    np.testing.assert_allclose(curve.levels, [0.04, 0.09])


def test_calibration_on_independently_sampled_smile():
    from fast_vollib.surface.fitting import RoughBergomiCalibrator
    from fast_vollib.surface.observations import SurfaceObservations

    model = RoughBergomi(0.12, 1.5, -0.75, 0.04)
    maturities = np.repeat([0.12, 0.3], 5)
    k = np.tile([-0.06, -0.03, 0, 0.03, 0.06], 2)
    market = SurfaceMarket.flat(forward=1.0)
    true_surface = RoughBergomiIVSurface(model, seed=11, n_paths=16384, steps_per_year=80)
    observed = true_surface.evaluate(SurfacePoints(k, maturities), market=market).iv
    fit = RoughBergomiCalibrator(
        0.04, n_paths=4096, seed=31, steps_per_year=80
    ).fit_with_diagnostics(SurfaceObservations(k, maturities, observed))
    assert fit.status > 0
    assert fit.observations == 10
    heldout = SurfacePoints(np.tile([-0.045, 0.015, 0.045], 2), np.repeat([0.16, 0.26], 3))
    target = true_surface.evaluate(heldout, market=market).iv
    fitted = fit.surface.evaluate(heldout, market=market).iv
    assert np.linalg.norm(fitted - target) < np.linalg.norm(np.mean(observed) - target)


def test_fit_reuses_covariance_across_jacobian_columns(monkeypatch):
    import fast_vollib.processes.rbergomi as module
    from fast_vollib.surface.fitting import RoughBergomiCalibrator
    from fast_vollib.surface.observations import SurfaceObservations

    calls = []
    original = module._joint_covariance

    def count(t, h):
        calls.append((tuple(t), h))
        return original(t, h)

    monkeypatch.setattr(module, "_joint_covariance", count)
    q = SurfaceObservations([-0.03, 0.03] * 2, [0.15, 0.15, 0.3, 0.3], [0.21, 0.19] * 2)
    RoughBergomiCalibrator(0.04, n_paths=64, max_nfev=1).fit_with_diagnostics(q)
    # Base and perturbed H per maturity in the fit; independent validation
    # prepares its own factors. Changes to rho and eta reuse the base factors.
    assert len(calls) == 6
