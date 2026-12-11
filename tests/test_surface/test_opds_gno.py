"""OpDS reference values, graph neighborhoods, masks and query independence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from fast_vollib.surface import SurfaceObservations, SurfacePoints
from fast_vollib.surface.neural.gno import (
    OpDSGNOEstimator,
    OpDSGNONetwork,
    _neighbors,
    _positions,
    opds_loss,
)

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
FIXTURE = Path(__file__).parents[1] / "fixtures" / "surface" / "opds_gno.json"


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def reference():
    # The pinned PyG implementation produced these values using a synthetic state.
    # Holding the native transformed positions separately tests rounding at the boundary.
    return json.loads(FIXTURE.read_text())


@pytest.mark.parametrize("device", DEVICES)
def test_reference_forward_edges_loss_and_gradients(reference, device):
    model = OpDSGNONetwork(**reference["config"], ordering="author")
    state = {
        key: torch.tensor(value, dtype=torch.float32) for key, value in reference["state"].items()
    }
    assert (
        hashlib.sha256(b"".join(w.numpy().tobytes() for _, w in sorted(state.items()))).hexdigest()
        == reference["state_sha256"]
    )
    model.load_author_state_dict({"model": state})
    model.to(device)

    def tensor(key):
        return torch.tensor(reference[key], device=device, dtype=torch.float32)

    context = tensor("context")
    query = tensor("query").requires_grad_()
    native = tensor("query_pos")
    graph = model.encode(context)
    torch.testing.assert_close(_positions(query), native, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(graph.positions, tensor("source_pos"), atol=1e-7, rtol=1e-7)
    targets = torch.cat((graph.positions, native))
    neighbors, present = _neighbors(graph.positions, targets, model.radius, model.cap)
    edges = torch.stack((neighbors[present], torch.where(present)[0]))
    assert edges.cpu().tolist() == reference["edges"]
    atol, rtol = (1e-5, 1e-4) if device == "cuda" else (1e-6, 1e-5)
    torch.testing.assert_close(graph.fitted, tensor("fit"), atol=atol, rtol=rtol)
    torch.testing.assert_close(
        model.query_native(graph, native), tensor("prediction"), atol=atol, rtol=rtol
    )
    pred = model(context, query)
    torch.testing.assert_close(pred, tensor("prediction"), atol=atol, rtol=rtol)
    (grad,) = torch.autograd.grad(pred.sum(), query)
    torch.testing.assert_close(grad, tensor("query_grad"), atol=atol, rtol=rtol)
    terms = opds_loss(model, context, butterfly_steps=(0.25, 0.5), calendar_steps=(0.25, 0.5))
    for name, expected in reference["loss"].items():
        assert terms[name].item() == pytest.approx(expected, abs=atol, rel=rtol)
    (loss_grad,) = torch.autograd.grad(sum(terms.values()), model.layers[0].lift[0].weight)
    torch.testing.assert_close(loss_grad, tensor("loss_grad"), atol=atol, rtol=rtol)


@pytest.mark.parametrize(("n", "expected"), [(34, 34), (35, 18), (36, 18)])
def test_soft_cap_at_ties_and_inclusive_radius(n, expected):
    pos = torch.stack((torch.full((n,), 0.5), torch.arange(n)), dim=1)
    targets = torch.tensor([[0.75, 0.1], [0.75001, 0.0]])
    ids, mask = _neighbors(pos, targets, 0.25, 35)
    assert mask.sum(1).tolist() == [expected, 0]
    assert ids[0, mask[0]].tolist() == list(range(0, n, n // 35 + 1))
    # All source rows have the same rho. When subsampling skips the source
    # target's own index, the optional loop inserts it exactly once.
    ids, mask = _neighbors(pos, pos[1:2], 0.25, 35, torch.tensor([1]))
    assert int((ids[mask] == 1).sum()) == 1


def test_reference_checkpoint_compatibility(reference):
    author = OpDSGNONetwork(**reference["config"], ordering="author")
    bare = {
        key.removeprefix("gno."): torch.tensor(value) for key, value in reference["state"].items()
    }
    author.load_author_state_dict(bare)
    with pytest.raises(ValueError, match="ordering"):
        OpDSGNONetwork(**reference["config"]).load_author_state_dict(bare)
    with pytest.raises(ValueError, match="Duplicate"):
        author.load_author_state_dict(
            {**bare, "gno." + next(iter(bare)): next(iter(bare.values()))}
        )
    corrupted = {k: torch.zeros_like(v) for k, v in bare.items()}
    last = next(reversed(corrupted))
    corrupted[last] = corrupted[last].reshape(-1)[:0]
    original = {k: v.clone() for k, v in author.state_dict().items()}
    with pytest.raises(ValueError, match="Incompatible"):
        author.load_author_state_dict(corrupted)
    assert all(torch.equal(v, original[k]) for k, v in author.state_dict().items())
    bare.pop(next(iter(bare)))
    with pytest.raises(ValueError, match="Missing or unexpected"):
        author.load_author_state_dict(bare)


@pytest.mark.parametrize("device", DEVICES)
def test_conditioned_support_and_row_identity(device):
    torch.manual_seed(110)
    net = OpDSGNONetwork(
        rho_lim=(0.25, 0.75),
        z_lim=(-0.5, 0.5),
        radius=0.125,
        subsample_size=2,
        gno_channels=3,
        fnn_hidden_channels=4,
        num_hidden_layers=1,
    )
    estimator = OpDSGNOEstimator(net, domain=(-1.0, 1.0, 0.01, 2.0), device=device)
    ctx = SurfaceObservations(
        k=[-0.1, 0.02, 0.02, 0.03, 0.3, 0.0],
        T=[0.25] * 6,
        iv=[0.2, 0.21, 0.25, 0.23, 0.21, 0.0],
        point_id=list(range(6)),
    )
    surf, counts = estimator.condition_with_counts(ctx)
    assert (counts.retained, counts.outside_domain, counts.missing_or_zero) == (4, 1, 1)
    # Two supported rectangle/radius boundaries, one disconnected maturity,
    # one unsupported z at a connected expiry, and repeated coordinates.
    points = SurfacePoints(
        k=[0.1875, -0.25, 0.0, 0.251, 0.02, 0.02],
        T=[0.375**2, 0.25, 0.25**2, 0.25, 0.25, 0.25],
        point_id=["a", "b", "c", "d", "e", "f"],
    )
    pred = surf.evaluate(points)
    assert pred.points is points and pred.valid.tolist() == [True, True, False, False, True, True]
    assert np.isnan(pred.iv[~pred.valid]).all()
    assert pred.iv[-1] == pred.iv[-2]
    reordered = estimator.condition(ctx.subset(np.array([4, 3, 2, 1, 0, 5])))
    np.testing.assert_allclose(reordered.evaluate(points).iv, pred.iv, equal_nan=True)
    isolated = surf.evaluate(points.subset(np.array([0, 1])))
    np.testing.assert_allclose(isolated.iv, pred.iv[:2], rtol=1e-5, atol=1e-6)
