"""Contract, spectral reference and native differentiation checks for the grid operator."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from fast_vollib.surface import (
    GridIVSurface,
    SurfaceGridSpec,
    SurfaceObservations,
    SurfacePoints,
    SurfaceValidationError,
    materialize_surface,
)
from fast_vollib.surface.neural import IVFNOEstimator, IVFNONetwork
from fast_vollib.surface.neural.fno import _SpectralMix

DOMAIN = (-0.25, 0.25, 0.25, 1.0)
DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def network(**kwargs):
    cfg = dict(n_k=7, n_t=5, width=4, depth=1, modes_k=2, modes_t=2, padding=1)
    return IVFNONetwork(**(cfg | kwargs))


@pytest.mark.parametrize("device", DEVICES)
def test_sparse_binning_keeps_counts_and_breaks_midpoint_ties_downwards(device):
    net = network(n_k=3, n_t=4).to(device)
    # Midpoints along both axes land in (0,0); each row carries different IV.
    triples = torch.tensor(
        [
            [-0.125, 0.375, 0.125],
            [-0.25, 0.25, 0.375],
            [0.25, 1.0, 0.25],
            [0.0, 0.5, float("nan")],
            [0.0, 1.5, 0.21],
            [0.0, 0.5, 0.0],
        ],
        device=device,
    )
    data = net.project(triples, DOMAIN)
    torch.testing.assert_close(data, net.project(triples.flip(0), DOMAIN), rtol=0, atol=0)
    assert data.shape == (5, 3, 4)
    expected = torch.zeros_like(data[:3])
    expected[:, 0, 0] = triples.new_tensor([0.5, 1.0, 2.0])
    expected[:, -1, -1] = triples.new_tensor([0.5, 1.0, 1.0])
    torch.testing.assert_close(data[:3], expected)
    torch.testing.assert_close(data[3, :, 1], triples.new_tensor([-1, 0, 1]))
    torch.testing.assert_close(data[4, 1, :], torch.linspace(-1, 1, 4, device=device))


@pytest.mark.parametrize("device", DEVICES)
def test_constant_signed_modes_and_high_frequency_truncation(device):
    nk, nt = 9, 7
    k = np.arange(nk)[:, None] / nk
    t = np.arange(nt)[None, :] / nt
    plus = np.cos(2 * np.pi * (k + t))
    minus = np.sin(2 * np.pi * (-k + t))
    high = np.sin(2 * np.pi * (3 * k + 2 * t))
    layer = _SpectralMix(1, 2, 2).to(device)
    with torch.no_grad():
        layer.weights.zero_()
        layer.weights[0, 0, 0, 0, 0, 0] = 2.0
        layer.weights[0, 0, 0, 1, 1, 0] = -1.0
        layer.weights[1, 0, 0, -1, 1, 1] = 1.0
    original = torch.tensor(1.0 + plus + minus + high, device=device, dtype=torch.float32)
    # Multiplication by +i turns the negative-k sine into +cos at that mode.
    expected = 2.0 - plus + np.cos(2 * np.pi * (-k + t))
    np.testing.assert_allclose(layer(original[None]).detach().cpu()[0], expected, atol=1e-6)


@pytest.mark.parametrize("pad", [0, 2])
def test_padding_controls_periodic_wraparound(pad):
    # Translate the last row of a nonperiodic field by one on the extended
    # mesh. A guard of zeros absorbs the pulse before it reaches the other edge.
    nk, nt = 8, 4
    n_pad = nk + 2 * pad
    layer = _SpectralMix(1, n_pad // 2, 1)
    phase = torch.exp(-2j * torch.pi * torch.fft.fftfreq(n_pad))
    with torch.no_grad():
        for index, band in enumerate(phase.chunk(2)):
            layer.weights[index, 0, 0, :, 0] = torch.view_as_real(band)
    pulse = torch.zeros(1, nk, nt)
    pulse[:, -1, :] = 1.0
    # Padding along k suffices for this field, which is constant along T.
    output = layer(torch.nn.functional.pad(pulse, (0, 0, pad, pad)))[0, pad : pad + nk]
    expected = torch.zeros_like(output)
    if pad == 0:
        expected[0, :] = 1.0
    torch.testing.assert_close(output, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_condition_once_matches_native_interpolation_and_preserves_query_rows(device):
    torch.manual_seed(84)
    net = network()
    estimator = IVFNOEstimator(net, domain=DOMAIN, device=device)
    triples = torch.tensor(
        [[-0.2, 0.3, 0.14], [0.04, 0.75, 0.35], [0.1, 0.5, 0.22]], dtype=torch.float32
    )
    context = SurfaceObservations(*triples.numpy().T)
    surface = estimator.condition(context)
    assert isinstance(surface, GridIVSurface)
    query = SurfacePoints(
        k=[0.091, -0.13, 0.091, 0.25, -0.25, np.nextafter(0.25, 1.0), 0.0],
        T=[0.6, 0.4, 0.6, 1.0, 0.25, 0.5, np.nextafter(1.0, 2.0)],
        point_id=["a", "b", "c", "d", "e", "f", "g"],
    )
    prediction = surface.evaluate(query)
    assert prediction.points is query
    np.testing.assert_array_equal(prediction.valid, [True] * 5 + [False] * 2)
    assert np.isnan(prediction.iv[-2:]).all()
    qry = torch.from_numpy(np.c_[query.k, query.T][:5]).to(device=device, dtype=torch.float32)
    actual = net.to(device).predict(triples.to(device), qry, DOMAIN).detach().cpu().numpy()
    np.testing.assert_allclose(actual, prediction.iv[:5], rtol=2e-6)
    assert prediction.iv[0] == prediction.iv[2]

    grid = SurfaceGridSpec(k=np.linspace(*DOMAIN[:2], 7), T=np.linspace(*DOMAIN[2:], 5))
    assert surface.native_mask_for(grid).all()
    np.testing.assert_allclose(materialize_surface(surface, grid).iv, surface.surface.iv)


@pytest.mark.parametrize("device", DEVICES)
def test_training_gradients_reach_spectral_weights(device):
    torch.manual_seed(17)
    net = network().to(device)
    triples = torch.tensor([[0.01, 0.5, 0.3], [-0.1, 0.4, 0.2]], device=device)
    query = torch.tensor([[0.06, 0.68], [0.11, 0.31]], device=device, requires_grad=True)
    net.predict(triples, query, DOMAIN).sum().backward()
    grad = net.spectral[0].weights.grad
    assert torch.isfinite(grad).all() and grad.abs().max() > 1e-8
    assert torch.isfinite(query.grad).all()
    # Fixed directional derivative in the largest-response spectral coefficient.
    block = net.spectral[0].weights
    index = np.unravel_index(grad.abs().argmax().item(), tuple(grad.shape))
    with torch.no_grad():
        original = block[index].clone()
        eps = 0.01
        block[index] = original + eps
        high = net.predict(triples, query, DOMAIN).sum()
        block[index] = original - eps
        low = net.predict(triples, query, DOMAIN).sum()
        block[index] = original
    torch.testing.assert_close((high - low) / (2 * eps), grad[index], atol=2e-5, rtol=0.02)


def test_invalid_grid_checkpoint_geometry():
    with pytest.raises(SurfaceValidationError, match="bandwidth"):
        network(modes_k=12)
    with pytest.raises(SurfaceValidationError, match="n_t"):
        network(n_t=1)
    with pytest.raises(SurfaceValidationError, match="scale"):
        network(iv_scale=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_tensor_queries_reuse_cached_lattice_and_preserve_gradients(device, dtype, monkeypatch):
    torch.manual_seed(123)
    estimator = IVFNOEstimator(network(), domain=DOMAIN, device=device)
    context = SurfaceObservations(k=[-0.1, 0.17], T=[0.3, 0.75], iv=[0.3, 0.2])
    surface = estimator.condition(context)

    def unexpected(*args, **kwargs):
        pytest.fail("The tensor reader reran the network or copied data to the host.")

    coords = [[0.1, 0.6], [-0.09, 0.82], [0.1, 0.6]]
    points = SurfacePoints(k=np.array(coords)[:, 0], T=np.array(coords)[:, 1])
    expected = surface.evaluate(points)
    # The host reader provides an independent reference for coordinate derivatives.
    eps = 1e-5
    reference = []
    for step in np.eye(2) * eps:
        plus = surface.evaluate(SurfacePoints(*(coords + step).T)).iv
        minus = surface.evaluate(SurfacePoints(*(coords - step).T)).iv
        reference.append((plus - minus) / (2 * eps))
    query = torch.tensor(
        coords + [[0.5, 0.5], [float("nan"), 0.5]], device=device, dtype=dtype, requires_grad=True
    )
    with monkeypatch.context() as m:
        m.setattr(IVFNONetwork, "forward", unexpected)
        m.setattr(torch.Tensor, "cpu", unexpected)
        m.setattr(torch.Tensor, "numpy", unexpected)
        actual = surface.evaluate_tensor(query)
        assert actual.dtype == torch.float32 and actual.device == query.device
        assert surface.evaluate_tensor(query[:0]).shape == (0,)
        torch.nan_to_num(actual).sum().backward()
    np.testing.assert_allclose(actual[:3].detach().cpu(), expected.iv, atol=2e-7)
    assert torch.isnan(actual[3:]).all()
    np.testing.assert_allclose(query.grad[:3].cpu(), np.array(reference).T, atol=5e-6)
    assert torch.count_nonzero(query.grad[3:]) == 0


@pytest.mark.parametrize("device", DEVICES)
def test_tensor_reader_preserves_host_missing_stencils_and_float64_boundaries(device, monkeypatch):
    domain = (-0.2, 0.4, 0.1, 1.0)
    estimator = IVFNOEstimator(network(n_k=4, n_t=4), domain=domain, device=device)
    lattice = torch.tensor(
        [
            [0.2, 0.3, 0.4, 0.5],
            [0.4, 0.5, 0.6, 0.7],
            [float("nan"), -1.0, 0.4, 0.5],
            [0.5, 0.4, 0.3, 0.2],
        ],
        device=device,
    )
    monkeypatch.setattr(IVFNONetwork, "forward", lambda *args: lattice)
    surface = estimator.condition(SurfaceObservations(k=[0.1], T=[0.5], iv=[0.3]))
    k, t = np.linspace(*domain[:2], 4), np.linspace(*domain[2:], 4)
    # Exact strike knots ignore missing adjacent strikes. Both maturity columns
    # participate in the blend, including the previous column at an exact T knot.
    rows = np.array(
        [
            [k[1], t[0]],
            [np.nextafter(k[1], np.inf), t[0]],
            [k[2], t[2]],
            [k[2], np.nextafter(t[2], np.inf)],
            [k[3], t[0]],
            [np.nextafter(k[3], np.inf), t[3]],
            [k[3], t[3]],
        ]
    )
    host = surface.evaluate(SurfacePoints(*rows.T))
    np.testing.assert_array_equal(host.valid, [True, False, False, True, True, False, True])
    native = surface.evaluate_tensor(torch.from_numpy(rows).to(device))
    np.testing.assert_array_equal(torch.isfinite(native).cpu(), host.valid)
    np.testing.assert_allclose(native.cpu(), host.iv, equal_nan=True, atol=2e-7)


@pytest.mark.parametrize("device", DEVICES)
def test_training_queries_include_fp32_endpoints_of_decimal_grid(device, monkeypatch):
    domain = (-0.09, 0.09, 0.125, 0.75)
    net = network().to(device)
    triples = torch.tensor([[0.0, 0.3, 0.2]], device=device)
    query = torch.tensor([[-0.09, 0.125], [0.09, 0.75]], device=device, requires_grad=True)

    def unexpected(*args, **kwargs):
        pytest.fail("The native training reader used NumPy or transferred tensors to the host.")

    with monkeypatch.context() as m:
        m.setattr(np, "asarray", unexpected)
        m.setattr(torch.Tensor, "cpu", unexpected)
        m.setattr(torch.Tensor, "numpy", unexpected)
        m.setattr(torch.Tensor, "tolist", unexpected)
        m.setattr(torch.Tensor, "item", unexpected)
        iv = net.predict(triples, query, domain)
    lattice = net(triples, domain)
    torch.testing.assert_close(iv, torch.stack((lattice[0, 0], lattice[-1, -1])))
    iv.sum().backward()
    assert torch.isfinite(query.grad).all()
    # A strictly larger representable training coordinate is still outside.
    outside = query.detach().clone()
    outside[1, 0] = torch.nextafter(outside[1, 0], outside.new_tensor(float("inf")))
    assert torch.isnan(net.predict(triples, outside[1:], domain)).all()
    # The public conditioned reader checks the exact manifest rectangle.
    surface = IVFNOEstimator(net, device=device, domain=domain).condition(
        SurfaceObservations(k=[0.0], T=[0.3], iv=[0.2])
    )
    assert torch.isnan(surface.evaluate_tensor(query)).all()
