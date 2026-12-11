"""Offline HyperIV architecture, objective and surface-contract fixtures."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from fast_vollib.surface import (
    SurfaceMarket,
    SurfaceObservations,
    SurfacePoints,
    SurfaceValidationError,
    arbitrage_penalty,
    evaluate_prediction,
)
from fast_vollib.surface.neural.hyperiv import (
    HyperIVEstimator,
    HyperIVNetwork,
    hyperiv_regularizers,
    select_hyperiv_anchors,
)

FIXTURE = json.loads((Path(__file__).parents[1] / "fixtures/neural_iv/hyperiv.json").read_text())
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def reference_network(device="cpu"):
    # The author encoder uses the same parameter names under its _hyper prefix.
    # Rebuild the small state used to record the upstream outputs in hyperiv.json.
    network = HyperIVNetwork(**FIXTURE["config"])
    rng = np.random.default_rng(FIXTURE["seed"])
    digest = hashlib.sha256()
    with torch.no_grad():
        for name, param in sorted(network.named_parameters()):
            values = rng.uniform(-0.25, 0.25, size=tuple(param.shape))
            if "norm" in name and name.endswith("weight"):
                values += 1.0
            if name == "fc2.bias":
                values *= 5.0
            data = values.astype("<f4")
            digest.update(data.tobytes())
            param.copy_(torch.from_numpy(data))
    assert digest.hexdigest() == FIXTURE["state_sha256"]
    return network.to(device)


@pytest.mark.parametrize("device", DEVICES)
def test_outputs_losses_and_gradients_match_pinned_author_implementation(device):
    network = reference_network(device)
    context = torch.tensor(FIXTURE["context"], device=device)
    points = torch.tensor(FIXTURE["points"], device=device)
    tolerance = dict(rtol=1e-4, atol=1e-5) if device == "cuda" else dict(rtol=1e-5, atol=1e-6)
    expected = torch.tensor(FIXTURE["iv"], device=device)
    torch.testing.assert_close(network(context, points), expected, **tolerance)
    torch.testing.assert_close(network(context.flip(0), points), expected, **tolerance)
    grid = FIXTURE["grid"]
    k = torch.linspace(grid["k_start"], grid["k_end"], grid["k_num"], device=device)
    T = torch.linspace(grid["t_start"], grid["t_end"], grid["t_num"], device=device)
    losses = hyperiv_regularizers(network, context, k, T)
    for key, value in losses.items():
        torch.testing.assert_close(
            value, context.new_tensor(FIXTURE["regularizers"][key]), **tolerance
        )
    grad = torch.autograd.grad(sum(losses.values()), network.fc2.bias)[0]
    direction = torch.linspace(-1, 1, grad.numel(), device=device)
    torch.testing.assert_close(
        grad @ direction, context.new_tensor(FIXTURE["bias_directional_derivative"]), **tolerance
    )

    # The shared discrete training penalty is evaluated separately from the
    # author's coordinate derivatives and density-mass integral.
    mesh = network(context, torch.cartesian_prod(k, T)).reshape(len(k), len(T))
    common = arbitrage_penalty(mesh, k, T, forward=1.0, r=0.0)
    gradient = torch.autograd.grad(common, network.fc2.bias)[0]
    assert torch.isfinite(common) and torch.isfinite(gradient).all()


@pytest.mark.parametrize("device", DEVICES)
def test_masked_batches_match_individual_contexts_and_keep_input_gradients(device):
    network = reference_network(device)
    context = torch.tensor(FIXTURE["context"], device=device)
    points = torch.tensor(FIXTURE["points"], device=device)
    padded = torch.stack([context, context.flip(0)])
    padded[0, 1:] = torch.nan
    padded.requires_grad_()
    present = torch.ones(padded.shape[:2], dtype=torch.bool, device=device)
    present[0, 1:] = False
    actual = network(padded, torch.stack([points, points]), present)
    expected = torch.stack([network(context[:1], points), network(context.flip(0), points)])
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    grad = torch.autograd.grad(actual.sum(), padded)[0]
    assert torch.isfinite(grad).all()
    assert torch.count_nonzero(grad[0, 1:]) == 0
    with pytest.raises(SurfaceValidationError, match="at least one"):
        network(padded, torch.stack([points, points]), present & False)


def test_public_surface_caches_decoder_and_preserves_predictions():
    estimator = HyperIVEstimator(reference_network(), domain=(-0.4, 0.4, 0.05, 1.0))
    k, T, iv = np.array(FIXTURE["context"]).T
    quotes = SurfaceObservations(k=k, T=T, iv=iv)
    calls = []
    hook = estimator.network.fc2.register_forward_hook(lambda *_: calls.append(1))
    original = estimator.condition(quotes)
    queries = SurfacePoints(
        k=[0.22, 0.22, 0.41, -0.13], T=[0.71, 0.71, 0.2, 0.12], point_id=list("abcd")
    )
    answer = original.evaluate(queries)
    estimator.condition(SurfaceObservations(k=k, T=T, iv=iv + 0.1))
    np.testing.assert_equal(answer.iv, original.evaluate(queries).iv)
    assert calls == [1, 1]
    assert answer.points is queries
    assert answer.valid.tolist() == [True, True, False, True]
    np.testing.assert_allclose(answer.iv[[0, 1, 3]], np.take(FIXTURE["iv"], [2, 2, 3]), atol=1e-6)
    targets = SurfaceObservations.from_points(queries, np.full(4, 0.3))
    evaluation = evaluate_prediction(answer, targets, market=SurfaceMarket.flat(forward=103.0))
    assert (evaluation.target_count, evaluation.valid_count, evaluation.invalid_count) == (4, 3, 1)
    hook.remove()


def test_anchor_selection_signed_delta_and_original_row_identity():
    # Invert the forward-delta coordinate using the library adapter. The far
    # call and missing-IV put must not displace a near 25-delta candidate.
    from fast_vollib.surface import points_from_forward_delta

    maturities = np.repeat(np.array([4.0, 8.0, 28.0, 92.0]) / 365, 5)
    deltas = np.tile([0.25, 0.5, -0.25, 0.09, -0.15], 4)
    sides = deltas > 0
    points = points_from_forward_delta(
        deltas, maturities, iv=0.23, is_call=sides, point_id=np.arange(20)
    )
    observed = np.full(20, 0.23)
    observed[4::5] = np.nan
    quotes = SurfaceObservations.from_points(points, observed, is_call=sides)
    anchors = select_hyperiv_anchors(quotes.subset(np.arange(20)[::-1]))
    assert anchors.point_id.tolist() == [6, 5, 7, 11, 10, 12, 16, 15, 17]
    with pytest.raises(SurfaceValidationError, match="three distinct"):
        select_hyperiv_anchors(quotes.subset(maturities < 0.07))
    with pytest.raises(SurfaceValidationError, match="two observed calls"):
        select_hyperiv_anchors(quotes.subset(deltas < 0))
    with pytest.raises(SurfaceValidationError, match="call/put"):
        select_hyperiv_anchors(SurfaceObservations.from_points(points, observed))


def test_offline_training_improves_held_out_smile():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        network = HyperIVNetwork(hidden_dim=8, num_heads=2, num_layers=1)
    k = torch.linspace(-0.25, 0.25, 17)
    coords = torch.stack([k, torch.full_like(k, 0.5)], dim=1)
    truth = 0.22 - 0.07 * k + 0.19 * k.square()
    context = torch.column_stack([coords[::4], truth[::4]])
    train, held = coords[::2], coords[1::2]
    with torch.no_grad():
        baseline = (network(context, held) - truth[1::2]).square().mean()
    optimizer = torch.optim.Adam(network.parameters(), lr=0.003)
    for _ in range(50):
        optimizer.zero_grad()
        (network(context, train) - truth[::2]).square().mean().backward()
        optimizer.step()
    with torch.no_grad():
        final = (network(context, held) - truth[1::2]).square().mean()
    assert final < baseline * 0.1
