"""Train three small IV smoothers on synthetic snapshots and compare on held-out quotes.

Run with fast-vollib[torch] installed:
    python examples/neural_iv_surfaces.py --device cpu
    python examples/neural_iv_surfaces.py --device cuda --rough --checkpoint-dir models

All three train on query IV MSE with an optional common finite-grid penalty.
Reported errors describe the synthetic experiment. Timing covers the host-facing
interface (including transfers), with first and warm calls after model training.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
from time import perf_counter

import numpy as np
import torch

from fast_vollib.processes import RoughBergomi
from fast_vollib.surface import (
    GridIVSurface,
    SurfaceGridSpec,
    SurfaceMarket,
    SurfaceObservations,
    SurfacePoints,
    arbitrage_penalty,
    evaluate_prediction,
    materialize_surface,
)
from fast_vollib.surface.fitting import (
    FlatIVSurface,
    FlatVolatilityCalibrator,
    PowerLawPhi,
    RoughBergomiIVSurface,
    SSVICalibrator,
    SSVISurface,
)
from fast_vollib.surface.neural import (
    HyperIVEstimator,
    HyperIVNetwork,
    IVFNOEstimator,
    IVFNONetwork,
    OpDSGNOEstimator,
    OpDSGNONetwork,
)

DOMAIN = (-0.09, 0.09, 0.125, 0.75)
K_AXIS = np.linspace(*DOMAIN[:2], 13)
EXPIRIES = np.array([0.125, 0.25, 0.5, 0.75])
MARKET = SurfaceMarket.flat(forward=100.0, rate=0.025)


def snapshot(index, seed, include_rough):
    """Generate a snapshot and disjoint context/target IDs, shared by every model."""
    rng = np.random.default_rng(seed)
    level = rng.uniform(0.17, 0.3)
    kind = index % (3 if include_rough else 2)
    meta = {"snapshot": index, "truth": ("flat", "ssvi", "rough_bergomi")[kind]}
    if kind == 0:
        surface = FlatIVSurface(level)
    elif kind == 1:
        surface = SSVISurface(
            maturities=tuple(EXPIRIES),
            theta=tuple(level**2 * EXPIRIES),
            rho=rng.uniform(-0.8, -0.25),
            phi=PowerLawPhi(eta=rng.uniform(0.3, 0.8), gamma=0.35),
        )
    else:
        surface = RoughBergomiIVSurface(
            RoughBergomi(0.12, 1.15, -0.6, level**2),
            n_paths=8192,
            steps_per_year=48,
            seed=int(rng.integers(2**31)),
        )
    points = SurfacePoints(
        k=np.tile(K_AXIS, len(EXPIRIES)),
        T=np.repeat(EXPIRIES, len(K_AXIS)),
        surface_id=index,
        point_id=np.arange(len(K_AXIS) * len(EXPIRIES)),
    )
    predicted = surface.evaluate(points, market=MARKET)
    if kind == 2:
        _, se = surface.normalized_puts(points.k, points.T)
        meta.update(mc_paths=surface.n_paths, median_normalized_put_se=float(np.median(se)))
    observed = SurfaceObservations.from_points(points, predicted.iv)
    context = np.zeros(points.n, dtype=bool)
    for t in EXPIRIES:
        usable = np.flatnonzero((points.T == t) & predicted.valid)
        if len(usable) < 4:
            raise ValueError("Synthetic maturity has fewer than four usable IVs.")
        context[rng.choice(usable, 3, replace=False)] = True
    return observed.subset(context), observed.subset(~context & predicted.valid), meta


def triples(rows, device):
    cols = np.column_stack((rows.k, rows.T, rows.iv))
    return torch.as_tensor(cols, device=device, dtype=torch.float32)


def fit_network(network, snapshots, device, epochs, penalty_weight):
    network.to(device).train()
    optimizer = torch.optim.Adam(network.parameters(), lr=0.003)
    training = [(triples(c, device), triples(q, device)) for c, q, _ in snapshots]
    k = torch.as_tensor(K_AXIS, device=device, dtype=torch.float32)
    t = torch.as_tensor(EXPIRIES, device=device, dtype=torch.float32)
    mesh = torch.cartesian_prod(k, t)
    for _ in range(epochs):
        for context, target in training:
            query = target[:, :2]
            points = torch.cat((query, mesh)) if penalty_weight else query
            if isinstance(network, IVFNONetwork):
                iv = network.predict(context, points, DOMAIN)
            else:
                iv = network(context, points)
            loss = (iv[: len(query)] - target[:, 2]).square().mean()
            if penalty_weight:
                grid_iv = iv[len(query) :].reshape(len(k), len(t))
                loss = loss + penalty_weight * arbitrage_penalty(grid_iv, k, t, 100.0, 0.025)
            if not torch.isfinite(loss):
                raise RuntimeError("Training loss left the finite domain of the synthetic fixture.")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return network.eval()


def time_call(function, *args, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    value = function(*args)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return value, 1000 * (perf_counter() - start)


def compare(methods, snapshot, repeats, device):
    context, target, info = snapshot
    results, predictions = {}, {}
    grid = SurfaceGridSpec(k=K_AXIS, T=EXPIRIES, market=MARKET)
    for name, condition in methods.items():
        cuda = device.type == "cuda" and name in ("hyperiv", "opds-gno", "iv-fno")
        timer_device = device if cuda else torch.device("cpu")
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
            allocated = torch.cuda.memory_allocated(device)
        surface, first_condition = time_call(condition, context, device=timer_device)
        prediction, first_query = time_call(surface.evaluate, target.points, device=timer_device)
        bind = [time_call(condition, context, device=timer_device)[1] for _ in range(repeats)]
        query = [
            time_call(surface.evaluate, target.points, device=timer_device)[1]
            for _ in range(repeats)
        ]
        peak = (torch.cuda.max_memory_allocated(device) - allocated) if cuda else None

        model_grid = (
            replace(grid, native_mask=surface.native_mask_for(grid))
            if isinstance(surface, GridIVSurface)
            else grid
        )
        evaluation = evaluate_prediction(
            prediction,
            target,
            market=MARKET,
            grid=model_grid,
            materialized=materialize_surface(surface, model_grid),
        )
        predictions[name] = prediction
        results[name] = dict(
            target_count=evaluation.target_count,
            valid_count=evaluation.valid_count,
            coverage=evaluation.coverage,
            iv_rmse=evaluation.iv_rmse,
            price_rmse=evaluation.price_rmse,
            finite_grid_pass=evaluation.arbitrage.passed,
            finite_grid_sas=evaluation.arbitrage.sas,
            first_condition_ms=first_condition,
            first_query_ms=first_query,
            warm_condition_ms=statistics.median(bind),
            warm_query_ms=statistics.median(query),
            peak_additional_cuda_bytes=peak,
        )
    shared = np.logical_and.reduce([p.valid for p in predictions.values()])
    common_truth = target.subset(shared)
    for name, pred in predictions.items():
        common = evaluate_prediction(pred.subset(shared), common_truth, market=MARKET)
        results[name].update(
            common_count=common.valid_count,
            common_iv_rmse=common.iv_rmse,
            common_price_rmse=common.price_rmse,
        )
    return {**info, "methods": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--train", type=int, default=9, help="Number of training snapshots.")
    parser.add_argument("--test", type=int, default=3, help="Number of independent test snapshots.")
    parser.add_argument("--repeats", type=int, default=3, help="Warm timing repetitions.")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--rough", action="store_true", help="Include rough Bergomi MC labels.")
    parser.add_argument("--penalty-weight", type=float, default=0.0)
    parser.add_argument("--checkpoint-dir", type=Path)
    args = parser.parse_args()
    if min(args.epochs, args.test, args.train, args.repeats) < 1 or not (
        0 <= args.penalty_weight < np.inf
    ):
        parser.error("Counts must be positive and penalty-weight must be finite and nonnegative.")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    seeds = np.random.SeedSequence(args.seed).spawn(args.train + args.test)
    snapshots = [snapshot(i, s, args.rough) for i, s in enumerate(seeds)]
    methods = {
        "flat": FlatVolatilityCalibrator().fit,
        "ssvi": SSVICalibrator(n_starts=1, max_iterations=150).fit,
    }
    models = [
        (HyperIVEstimator, HyperIVNetwork(hidden_dim=16, num_layers=1)),
        (
            OpDSGNOEstimator,
            OpDSGNONetwork(
                num_hidden_layers=1, gno_channels=4, fnn_hidden_channels=8, z_lim=(-1, 1), radius=1
            ),
        ),
        (IVFNOEstimator, IVFNONetwork(width=6, depth=2, n_k=13, n_t=9, modes_k=3, modes_t=3)),
    ]
    for estimator_type, network in models:
        fit_network(network, snapshots[: args.train], device, args.epochs, args.penalty_weight)
        estimator = estimator_type(network, domain=DOMAIN, device=device)
        if args.checkpoint_dir:
            args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            estimator.save_checkpoint(args.checkpoint_dir / f"{estimator.model_id}.zip")
        methods[estimator.model_id] = estimator.condition

    report = {
        "seed": args.seed,
        "device": args.device,
        "epochs": args.epochs,
        "train_snapshots": args.train,
        "regularizer_weight": args.penalty_weight,
        "held_out": [compare(methods, s, args.repeats, device) for s in snapshots[args.train :]],
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
