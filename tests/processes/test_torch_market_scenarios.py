"""Device, gradient and common-noise contracts for the float64 processes."""

import numpy as np
import pytest

from fast_vollib.processes import GBM, ForwardVarianceCurve, LognormalMixture, RoughBergomi
from fast_vollib.processes.rbergomi import _joint_covariance, _torch_covariance
from fast_vollib.simulation import pool_scenarios, simulate
from fast_vollib.surface.fitting import RoughBergomiIVSurface

torch = pytest.importorskip("torch")
devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("H", [0.01, 0.12, 0.49])
def test_covariance_and_common_noise(device, H):
    grid = np.array([0.0, 0.01, 0.025, 0.0250000000001, 0.25])
    t = torch.tensor(grid[1:], device=device)
    cov = _torch_covariance(t, H)
    np.testing.assert_allclose(cov.cpu(), _joint_covariance(grid[1:], H), rtol=1e-10, atol=1e-13)
    # Use a well-conditioned irregular grid for comparing factorizations.
    grid = np.delete(grid, 3)
    model = RoughBergomi(H, 1.2, -0.65, ForwardVarianceCurve((0.15, 1.0), (0.04, 0.08)))
    host = model._prepare(grid)
    native = model._prepare(torch.tensor(grid, device=device))
    rng = np.random.default_rng(42)
    n = len(host.grid) - 1
    z, w = rng.normal(size=(64, n)), rng.normal(size=(64, 2 * n))
    ref = host._evolve(model, 1.0, z, w, False)
    gaussian = [torch.tensor(x, device=device) for x in (z, w)]
    sample = native._evolve(model, 1.0, *gaussian, False)
    np.testing.assert_allclose(sample.cpu(), ref, rtol=5e-9, atol=1e-10)
    terminal = native._evolve(model, 1.0, *gaussian, True)
    torch.testing.assert_close(sample[:, -1, 0], terminal)


@pytest.mark.parametrize("device", devices)
def test_torch_pool_and_process_inputs(device):
    grid = torch.linspace(0, 0.25, 6, dtype=torch.float64, device=device)
    gbm = simulate("X", GBM(0.0, 0.2), initial_state=1.0, time_grid=grid, n_paths=12, rng=20)
    mixture = LognormalMixture((0.1, 0.4), (0.3, 0.7))

    def sample():
        gen = torch.Generator(device=device).manual_seed(20)
        return simulate(
            "X", mixture, initial_state=1.0, time_grid=grid, n_paths=12, rng=gen, antithetic=True
        )

    sources = {"gbm": gbm, "mixture": sample()}
    assert torch.equal(sources["mixture"].states, sample().states)
    pooled = pool_scenarios(sources, counts={"gbm": 5, "mixture": 4}, rng=21)
    assert pooled.scenario.states.device == grid.device
    for row, (label, index) in zip(pooled.scenario.states, pooled.provenance):
        torch.testing.assert_close(row, sources[label].states[index])


@pytest.mark.parametrize("device", devices)
def test_surface_gradients(device):
    params = torch.tensor(
        [0.12, 1.2, -0.65, 0.04], device=device, dtype=torch.float64, requires_grad=True
    )
    k = params.new_tensor([-0.02, 0.0, 0.02])

    def values(p):
        process = RoughBergomi(*p[:3], ForwardVarianceCurve((0.05, 1.0), (p[3], 0.05)))
        surf = RoughBergomiIVSurface(process, n_paths=512, steps_per_year=40)
        put, se, iv = surf.torch_slice(k, 0.15)
        assert iv.device == k.device and torch.all(iv.isfinite()) and torch.all(se >= 0)
        return iv.sum()

    for _ in range(2):
        (grad,) = torch.autograd.grad(values(params), params)
        with torch.no_grad():
            for i in range(4):
                delta = torch.zeros_like(params)
                delta[i] = 1e-6
                fd = (values(params + delta) - values(params - delta)) / (2e-6)
                torch.testing.assert_close(grad[i], fd, rtol=2e-4, atol=1e-6)


def test_bounded_torch_calibrator():
    from fast_vollib.surface.fitting import RoughBergomiCalibrator
    from fast_vollib.surface.market import SurfaceMarket
    from fast_vollib.surface.observations import SurfaceObservations
    from fast_vollib.surface.points import SurfacePoints

    k = np.tile([-0.04, 0.0, 0.04], 2)
    t = np.repeat([0.1, 0.3], 3)
    market = SurfaceMarket.flat(forward=105.0, rate=0.04)
    target = RoughBergomiIVSurface(
        RoughBergomi(0.18, 1.25, -0.73, 0.04), n_paths=512, steps_per_year=32, torch_device="cpu"
    )
    q = SurfaceObservations(k, t, target.evaluate(SurfacePoints(k, t), market=market).iv)
    results = [
        RoughBergomiCalibrator(
            0.04, 512, 32, torch_device="cpu", optimizer=opt
        ).fit_with_diagnostics(q)
        for opt in ("scipy", "torch")
    ]
    for f in results:
        assert f.status > 0 and f.objective < 1e-7 and np.isfinite(f.validation_rmse)
    assert abs(results[0].validation_rmse - results[1].validation_rmse) < 0.0002
