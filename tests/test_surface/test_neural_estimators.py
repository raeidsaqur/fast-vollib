"""Shared behavioral fixtures for every neural surface, including installed macOS CPU builds."""

import hashlib
import io
import json
import sys
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.special import ndtr

from fast_vollib.surface import (
    ConditionalSurfaceEstimator,
    DefiniteIVSurface,
    SurfaceAlgorithmUnavailableError,
    SurfaceGridSpec,
    SurfaceMarket,
    SurfaceObservations,
    SurfacePoints,
    SurfaceValidationError,
    TensorIVSurface,
    build_algorithm,
    evaluate_prediction,
    list_algorithms,
    materialize_surface,
)

torch = pytest.importorskip("torch")

from fast_vollib.surface.neural import (
    HyperIVEstimator,
    HyperIVNetwork,
    IVFNOEstimator,
    IVFNONetwork,
    OpDSGNOEstimator,
    OpDSGNONetwork,
)

MODELS = (
    (HyperIVEstimator, HyperIVNetwork, {"hidden_dim": 8, "num_layers": 1}),
    (OpDSGNOEstimator, OpDSGNONetwork, {"gno_channels": 4, "fnn_hidden_channels": 8}),
    (
        IVFNOEstimator,
        IVFNONetwork,
        {"n_k": 9, "n_t": 7, "width": 4, "depth": 1, "modes_k": 2, "modes_t": 2},
    ),
)
DOMAIN = (-0.25, 0.25, 0.05, 1.0)
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def context():
    return SurfaceObservations(
        k=[-0.08, 0, 0.04, 0.04, 0.5, 0.03, 0.01],
        T=[0.25, 0.25, 0.5, 0.5, 0.25, 0.5, 0.5],
        iv=[0.23, 0.2, 0.19, 0.18, 0.2, np.nan, 0],
        point_id=np.arange(7),
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("est_cls,net_cls,config", MODELS)
def test_same_public_consumer(est_cls, net_cls, config, device, tmp_path):
    torch.manual_seed(45)
    model = net_cls(**config)
    estimator = est_cls(model, device=device, domain=DOMAIN)
    assert isinstance(estimator, ConditionalSurfaceEstimator)
    obs = context()
    surf, counts = estimator.condition_with_counts(obs)
    assert isinstance(surf, DefiniteIVSurface)
    assert (counts.retained, counts.outside_domain, counts.missing_or_zero) == (4, 1, 2)
    query = SurfacePoints(k=[0.04, 0, 0.04, 0.8], T=[0.5, 0.25, 0.5, 0.25], point_id=[11, 7, 42, 3])
    pred = surf.evaluate(query)
    assert pred.points is query
    assert pred.valid.tolist() == [True, True, True, False]
    assert pred.iv[0] == pred.iv[2]
    assert np.isnan(pred.iv[-1])
    assert pred.sd is None and pred.quantiles is None
    held = SurfaceObservations.from_points(query, [0.2] * 4)
    market = SurfaceMarket.flat(forward=115.0, rate=0.04)
    grid = SurfaceGridSpec(k=[-0.08, 0, 0.08], T=[0.25, 0.5], market=market)
    mesh = materialize_surface(surf, grid)
    score = evaluate_prediction(pred, held, market=market, grid=grid, materialized=mesh)
    assert (score.target_count, score.valid_count, score.invalid_count) == (4, 3, 1)
    assert np.isfinite(score.price_rmse)
    # Convert an exchange-quoted put into the evaluator's forward-normalized call.
    supported = query.subset([0, 1, 2])
    vols = pred.iv[:3]
    total_vol = vols * np.sqrt(supported.T)
    d1 = -supported.k / total_vol + total_vol / 2
    d2 = d1 - total_vol
    forward = 115.0
    strikes = forward * np.exp(supported.k)
    discount = np.exp(-0.04 * supported.T)
    cash_put = discount * (strikes * ndtr(-d2) - forward * ndtr(-d1))
    normalized_call = (cash_put + discount * (forward - strikes)) / (forward * discount)
    quoted = SurfaceObservations.from_points(supported, vols, price=normalized_call)
    repricing = evaluate_prediction(surf.evaluate(supported), quoted, market=market)
    assert repricing.price_rmse < 1e-5
    assert score.verification.value == "empirical_finite_grid"
    assert surf.evaluate(SurfacePoints([], [])).n == 0
    estimator.condition(obs.subset([0, 1]))
    np.testing.assert_allclose(pred.iv, surf.evaluate(query).iv, equal_nan=True)
    with pytest.raises(SurfaceValidationError):
        estimator.condition(obs.subset([4, 5, 6]))
    with pytest.raises(SurfaceValidationError):
        estimator.condition(
            SurfaceObservations([0, 0], [0.25, 0.25], [0.2, 0.2], surface_id=["a", "b"])
        )
    path = tmp_path / "smile.fv"
    estimator.save_checkpoint(path)
    rng_state = torch.get_rng_state()
    restored = est_cls.from_checkpoint(path, device="cpu")
    assert torch.equal(torch.get_rng_state(), rng_state)
    np.testing.assert_allclose(
        pred.iv, restored.condition(obs).evaluate(query).iv, rtol=1e-4, atol=1e-5, equal_nan=True
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
@pytest.mark.parametrize("est_cls,net_cls,config", MODELS)
def test_conditioned_tensor_queries(est_cls, net_cls, config, dtype, device):
    torch.manual_seed(45)
    obs = context()
    with torch.inference_mode():
        estimator = est_cls(net_cls(**config), device=device, domain=DOMAIN)
        surface = estimator.condition(obs)
    assert isinstance(surface, TensorIVSurface)
    # The transpose supplies a noncontiguous strided view in the public (N, 2) layout.
    query = torch.tensor(
        [
            [0.03, -0.02, 0.03, 0.25, np.nextafter(0.25, np.inf), 0.23, 0.8, np.nan, 0, 0],
            [0.45, 0.27, 0.45, 0.25, 0.25, 0.08, 0.25, 0.25, np.inf, -0.1],
        ],
        dtype=dtype,
        device=device,
    ).T.requires_grad_()
    assert not query.is_contiguous()
    iv = surface.evaluate_tensor(query)
    assert iv.device == query.device and iv.dtype == torch.float32 and iv.shape == (len(query),)
    # SurfacePoints requires finite coordinates and positive T, so compare the
    # first seven rows through that API and check malformed tensor rows separately.
    coords = query[:7].detach().cpu().numpy()
    host = surface.evaluate(SurfacePoints(k=coords[:, 0], T=coords[:, 1]))
    np.testing.assert_array_equal(torch.isfinite(iv[:7]).cpu().numpy(), host.valid)
    np.testing.assert_allclose(iv[:7].detach().cpu().numpy(), host.iv, rtol=1e-5, atol=1e-6)
    assert torch.isnan(iv[7:]).all() and iv[0] == iv[2]
    assert torch.isfinite(iv[3]) and torch.isfinite(iv[4]).item() == (dtype == torch.float32)
    assert torch.isfinite(iv[5]).item() == (est_cls is not OpDSGNOEstimator)
    # An invalid query in the same batch must not poison valid coordinate derivatives.
    grad = torch.autograd.grad(iv[torch.isfinite(iv)].sum(), query)[0]
    assert grad.device == query.device and grad.dtype == dtype
    assert torch.isfinite(grad).all() and grad[:3].abs().sum() > 0
    assert torch.count_nonzero(grad[~torch.isfinite(iv)]) == 0
    assert all(p.grad is None for p in estimator.network.parameters())
    estimator.condition(obs.subset([0, 1]))
    torch.testing.assert_close(surface.evaluate_tensor(query.detach()), iv.detach(), equal_nan=True)
    empty = surface.evaluate_tensor(query.detach()[:0])
    assert empty.shape == (0,) and empty.dtype == torch.float32 and empty.device == query.device


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("est_cls,net_cls,config", MODELS)
def test_conditioned_tensor_query_validation(est_cls, net_cls, config, device):
    surface = est_cls(net_cls(**config), device=device, domain=DOMAIN).condition(context())
    sample = torch.ones(2, 2, device=device)
    for invalid in (
        np.ones((2, 2)),
        sample[0],
        sample[:, :1],
        sample.unsqueeze(0),
        sample.to(torch.int64),
        sample.to(torch.float16),
        sample.to_sparse(),
        torch.empty(2, 2, device="meta"),
    ):
        with pytest.raises(SurfaceValidationError):
            surface.evaluate_tensor(invalid)
    if torch.cuda.is_available():
        other_device = "cpu" if device == "cuda" else "cuda"
        with pytest.raises(SurfaceValidationError):
            surface.evaluate_tensor(sample.to(other_device))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("est_cls,net_cls,config", MODELS)
def test_counts_use_model_precision(est_cls, net_cls, config, device):
    estimator = est_cls(net_cls(**config), device=device, domain=DOMAIN)
    obs = SurfaceObservations(
        k=[0, 0.01, 0.02, np.nextafter(DOMAIN[1], np.inf), 0.5],
        T=[0.25] * 5,
        iv=[0.2, 1e-50, 1e80, 0.2, 1e-50],
    )
    fitted, counts = estimator.condition_with_counts(obs)
    assert (counts.retained, counts.outside_domain, counts.missing_or_zero) == (1, 1, 3)
    target = obs.points.subset([0])
    expected = estimator.condition(obs.subset([0])).evaluate(target).iv
    np.testing.assert_allclose(fitted.evaluate(target).iv, expected)
    with pytest.raises(SurfaceValidationError, match="no usable positive IV"):
        estimator.condition_with_counts(obs.subset([1, 2, 3, 4]))


@pytest.mark.parametrize("device", DEVICES)
def test_gno_counts_match_native_transformed_boundary(device):
    # Use direct Torch evaluation for the reference because sqrt and division
    # can differ by one ULP across devices at an inclusive z boundary.
    t = np.linspace(0.13, 0.79, 64, dtype=np.float32)
    edge = np.float32(0.31) * np.sqrt(t)
    k = np.concatenate((np.nextafter(edge, -np.inf), edge, np.nextafter(edge, np.inf)))
    t = np.tile(t, 3)
    obs = SurfaceObservations(k=k, T=t, iv=np.full(k.size, 0.2))
    triples = torch.tensor(np.column_stack((k, t, obs.iv)), dtype=torch.float32, device=device)
    native = triples[:, 0] / triples[:, 1].sqrt() <= 0.31
    expected = native.cpu().numpy()
    assert expected.any() and (~expected).any()
    estimator = OpDSGNOEstimator(
        OpDSGNONetwork(z_lim=(-1.0, 0.31), gno_channels=2, fnn_hidden_channels=4),
        domain=(-1, 1, 0.1, 1),
        device=device,
    )
    fitted, counts = estimator.condition_with_counts(obs)
    assert (counts.retained, counts.outside_domain) == (expected.sum(), (~expected).sum())
    query = SurfacePoints(k=[0.1], T=[0.5])
    np.testing.assert_allclose(
        fitted.evaluate(query).iv,
        estimator.condition(obs.subset(expected)).evaluate(query).iv,
    )
    with pytest.raises(SurfaceValidationError, match="no usable positive IV"):
        estimator.condition_with_counts(obs.subset(~expected))


def test_checkpoint_errors_and_capabilities(tmp_path):
    entries = {e.spec.public_id: e for e in list_algorithms(family="conditional")}
    for cls, _, _ in MODELS:
        entry = entries[cls.model_id]
        assert entry.spec.requires_training and entry.unavailable_code == "checkpoint"
        with pytest.raises(SurfaceAlgorithmUnavailableError):
            build_algorithm(cls.model_id)
        with pytest.raises(SurfaceValidationError):
            cls.from_checkpoint(tmp_path / "absent")
    path = tmp_path / "a.fv"
    HyperIVEstimator(HyperIVNetwork(hidden_dim=8), domain=DOMAIN).save_checkpoint(path)
    with pytest.raises(SurfaceValidationError, match="incompatible model"):
        OpDSGNOEstimator.from_checkpoint(path)
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        weights = archive.read("weights.pt")

    def rewrite(changes, data):
        with ZipFile(path, "w") as z:
            z.writestr("manifest.json", json.dumps({**manifest, **changes}))
            z.writestr("weights.pt", data)

    rewrite({}, weights + b"extra")
    with pytest.raises(SurfaceValidationError, match="digest"):
        HyperIVEstimator.from_checkpoint(path)
    rewrite({"features": ["strike", "days", "percent"]}, weights)
    with pytest.raises(SurfaceValidationError, match="units"):
        HyperIVEstimator.from_checkpoint(path)
    state = torch.load(io.BytesIO(weights), weights_only=True)
    name = next(iter(state))
    original = state[name]
    for invalid, error in (
        (original.reshape(-1)[:1], "shape"),
        (original.to_sparse(), "dense"),
        (torch.full_like(original, torch.nan), "finite"),
    ):
        state[name] = invalid
        buffer = io.BytesIO()
        torch.save(state, buffer)
        data = buffer.getvalue()
        rewrite({"sha256": hashlib.sha256(data).hexdigest()}, data)
        with pytest.raises(SurfaceValidationError, match=error):
            HyperIVEstimator.from_checkpoint(path)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS CPU wheel smoke test")
@pytest.mark.parametrize("est_cls,net_cls,config", MODELS)
def test_macos_cpu_checkpoint_without_accelerator(est_cls, net_cls, config, tmp_path):
    est = est_cls(net_cls(**config), domain=DOMAIN)
    path = tmp_path / "installed.fv"
    est.save_checkpoint(path)
    obs = context().subset([0, 1, 2])
    surface = est_cls.from_checkpoint(path).condition(obs)
    pred = surface.evaluate(obs.points)
    query = torch.tensor(np.column_stack((obs.k, obs.T)), device="cpu")
    native = surface.evaluate_tensor(query)
    assert native.device == query.device and native.dtype == torch.float32
    np.testing.assert_allclose(native.cpu().numpy(), pred.iv, rtol=1e-5, atol=1e-6)
    assert pred.iv.dtype == np.float64
    assert pred.valid.all()
    assert not pred.iv.flags.writeable
