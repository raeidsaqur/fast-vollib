"""Operator Deep Smoothing on irregular IV quotes (Wiedemann, Jacquier and Gonon).

The source and query branches share the same integral kernels. All messages originate
at a source quote, so the source states can be computed once when conditioning.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import cast

import torch
from torch import Tensor, nn

from ..errors import SurfaceValidationError
from ._base import NeuralEstimator


def _positions(points: Tensor) -> Tensor:
    rho = points[:, 1].sqrt()
    return torch.stack((rho, points[:, 0] / rho), dim=1)


def _limits(values: Sequence[float], *, positive: bool = False) -> tuple[float, float]:
    if len(values) != 2:
        raise ValueError("Expected two domain boundaries.")
    a, b = map(float, values)
    if not (math.isfinite(a) and math.isfinite(b) and a < b) or (positive and a <= 0):
        raise ValueError("Expected finite increasing domain boundaries, with positive rho.")
    return a, b


def _neighbors(
    source: Tensor,
    targets: Tensor,
    radius: float,
    cap: int,
    self_index: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Padded indices and mask for radius-filtered, distance-ranked strided neighbors."""
    distances = (targets[:, :1] - source[:, 0]).abs()
    order = distances.argsort(dim=1, stable=True)
    counts = (distances <= radius).sum(dim=1, keepdim=True)
    stride = counts // cap + 1
    ranks = stride * torch.arange(min(cap, source.size(0)), device=source.device)
    selected = order.gather(1, ranks.clamp_max(source.size(0) - 1))
    present = ranks < counts
    if self_index is not None:
        missing = ~((selected == self_index[:, None]) & present).any(dim=1)
        selected = torch.cat((selected, self_index[:, None]), dim=1)
        present = torch.cat((present, missing[:, None]), dim=1)
    return selected, present


def _mlp(*sizes: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        if i:
            layers.append(nn.GELU())
        layers.append(nn.Linear(a, b))
    return nn.Sequential(*layers)


class _KernelLayer(nn.Module):
    def __init__(self, width: int, hidden: int, first: bool, last: bool) -> None:
        super().__init__()
        self.width = width
        self.lift = _mlp(1 if first else width, hidden, width)
        self.kernel = _mlp(5 + width, hidden, hidden, width * (width + 1))
        self.bias = nn.Parameter(torch.zeros(width))
        self.local = None if first else nn.Linear(width, width, bias=False)
        self.project = _mlp(width, hidden, 1) if last else nn.Identity()
        self.activation = nn.Softplus(beta=0.5) if last else nn.GELU()

    def forward(
        self,
        source_pos: Tensor,
        target_pos: Tensor,
        source_iv: Tensor,
        lifted_source: Tensor,
        lifted_target: Tensor,
        indices: Tensor,
        present: Tensor,
    ) -> Tensor:
        src = lifted_source[indices]
        target = target_pos[:, None, :].expand(-1, indices.size(1), -1)
        features = torch.cat((target, source_pos[indices], src, source_iv[indices]), dim=-1)
        coefficients = self.kernel(features).unflatten(-1, (self.width, self.width + 1))
        messages = (coefficients[..., :-1] @ src.unsqueeze(-1)).squeeze(-1) + coefficients[..., -1]
        total = messages.masked_fill(~present[..., None], 0).sum(dim=1)
        mean = total / present.sum(dim=1, keepdim=True).clamp_min(1)
        if self.local is not None:
            mean = mean + self.local(lifted_target)
        return self.activation(self.project(mean + self.bias))


@dataclass(frozen=True)
class _EncodedGraph:
    positions: Tensor
    iv: Tensor
    lifted: tuple[Tensor, ...]
    fitted: Tensor


class OpDSGNONetwork(nn.Module):
    """Graph operator mapping a single context (k, T, IV) to query IVs.

    The reference architecture uses three hidden GNO layers followed by an output
    layer. Set ordering to "author" when importing a state trained on its original
    snapshot order. The canonical mode resolves equal-distance ties by (T, k, IV).
    The model operates in (sqrt(T), k/sqrt(T)) inside the checkpoint rectangle.
    """

    def __init__(
        self,
        *,
        rho_lim: Sequence[float] = (0.01, 1.0),
        z_lim: Sequence[float] = (-1.5, 0.5),
        num_hidden_layers: int = 3,
        gno_channels: int = 16,
        fnn_hidden_channels: int = 64,
        radius: float = 0.3,
        subsample_size: int = 35,
        ordering: str = "canonical",
        include_self_loops: bool = False,
    ) -> None:
        super().__init__()
        self.rho_lim = _limits(rho_lim, positive=True)
        self.z_lim = _limits(z_lim)
        if type(num_hidden_layers) is not int or num_hidden_layers < 0:
            raise ValueError("num_hidden_layers must be a nonnegative integer.")
        if any(
            type(x) is not int or x < 1 for x in (gno_channels, fnn_hidden_channels, subsample_size)
        ):
            raise ValueError("Network widths and subsample_size must be positive integers.")
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("radius must be positive and finite.")
        if ordering not in ("canonical", "author") or type(include_self_loops) is not bool:
            raise ValueError("Use canonical or author ordering and a boolean include_self_loops.")
        self.radius = radius
        self.cap = subsample_size
        self.ordering = ordering
        self.include_self_loops = include_self_loops
        self.config = dict(
            rho_lim=list(self.rho_lim),
            z_lim=list(self.z_lim),
            num_hidden_layers=num_hidden_layers,
            gno_channels=gno_channels,
            fnn_hidden_channels=fnn_hidden_channels,
            radius=radius,
            subsample_size=subsample_size,
            ordering=ordering,
            include_self_loops=include_self_loops,
        )
        self.layers = nn.ModuleList(
            _KernelLayer(gno_channels, fnn_hidden_channels, n == 0, n == num_hidden_layers)
            for n in range(num_hidden_layers + 1)
        )

    def _inside(self, pos: Tensor) -> Tensor:
        rho, z = pos.unbind(dim=1)
        return (
            (self.rho_lim[0] <= rho)
            & (rho <= self.rho_lim[1])
            & (self.z_lim[0] <= z)
            & (z <= self.z_lim[1])
        )

    def encode(self, triples: Tensor) -> _EncodedGraph:
        """Prepare the reusable source branch. Training retains its autograd graph."""
        triples = triples[
            self._inside(_positions(triples)) & torch.isfinite(triples[:, 2]) & (triples[:, 2] > 0)
        ]
        if not len(triples):
            raise SurfaceValidationError("GNO needs a positive in-domain context IV.")
        return self._encode_usable(triples)

    def _encode_usable(self, triples: Tensor) -> _EncodedGraph:
        if self.ordering == "canonical":
            for col in (2, 0, 1):
                triples = triples[triples[:, col].argsort(stable=True)]
        pos, iv = _positions(triples), triples[:, 2:3]
        # Bound the peak distance matrix for large snapshots and reuse connectivity
        # across layers. The cap bounds message memory per target within each tile.
        tiles = []
        for offset in range(0, len(iv), 128):
            end = min(offset + 128, len(iv))
            loops = torch.arange(offset, end, device=iv.device) if self.include_self_loops else None
            tiles.append(_neighbors(pos, pos[offset:end], self.radius, self.cap, loops))
        values = iv
        states = []
        for module in self.layers:
            layer = cast(_KernelLayer, module)
            source = layer.lift(values)
            states.append(source)
            results = []
            for n, (indices, present) in enumerate(tiles):
                sl = slice(n * 128, (n + 1) * 128)
                results.append(layer(pos, pos[sl], iv, source, source[sl], indices, present))
            values = torch.cat(results)
        return _EncodedGraph(pos, iv, tuple(states), values[:, 0])

    def query_native(self, graph: _EncodedGraph, positions: Tensor, *, mask: bool = True) -> Tensor:
        """Query (rho,z) positions. Raw predictions are available for paper loss parity."""
        results = []
        for target in positions.split(128):
            indices, present = _neighbors(graph.positions, target, self.radius, self.cap)
            values = target.new_zeros((len(target), 1))
            for module, source in zip(self.layers, graph.lifted):
                layer = cast(_KernelLayer, module)
                values = layer(
                    graph.positions, target, graph.iv, source, layer.lift(values), indices, present
                )
            iv = values[:, 0]
            if mask:
                iv = iv.masked_fill(~(self._inside(target) & present.any(dim=1)), float("nan"))
            results.append(iv)
        return torch.cat(results)

    def forward(self, context: Tensor, query: Tensor) -> Tensor:
        """Annualized IV on canonical query rows (k,T), or NaN outside support."""
        return self.query_native(self.encode(context), _positions(query))

    def load_author_state_dict(self, state: Mapping) -> None:
        """Import a locally supplied pinned OpDS model, discarding optimizer state.

        Use author ordering with the original trained weights. Accept bare GNO
        keys, the smoother wrapper's gno prefix, or a training bundle's model field.
        """
        if self.ordering != "author":
            raise ValueError("Importing author weights requires ordering='author'.")
        state = state.get("model", state)
        translated = {}
        for key, value in state.items():
            parts = key.removeprefix("gno.").split(".")
            if len(parts) < 3 or parts[0] != "gno_layers":
                raise ValueError(f"Unrecognized OpDS weight {key!r}.")
            prefix = ".".join(("layers", parts[1]))
            body = ".".join(parts[2:])
            if body == "bias":
                dest = body
            elif body == "local.0.linear._linear.weight":
                dest = "local.weight"
            else:
                for old, new in (
                    ("transform.fnn.", "kernel"),
                    ("lifting.", "lift"),
                    ("projection.", "project"),
                ):
                    if body.startswith(old):
                        index, sep, param = body[len(old) :].partition(".linear._linear.")
                        if sep and index.isdigit() and param in ("weight", "bias"):
                            break
                else:
                    raise ValueError(f"Unrecognized OpDS weight {key!r}.")
                dest = f"{new}.{2 * int(index)}.{param}"
            target = f"{prefix}.{dest}"
            if target in translated:
                raise ValueError(f"Duplicate OpDS weight {target!r}.")
            translated[target] = value
        expected = self.state_dict()
        if translated.keys() != expected.keys():
            raise ValueError("Missing or unexpected keys in the OpDS architecture.")
        for key, original in expected.items():
            weight = translated[key]
            if (
                not isinstance(weight, Tensor)
                or weight.shape != original.shape
                or weight.dtype != original.dtype
                or weight.layout != torch.strided
            ):
                raise ValueError(f"Incompatible OpDS tensor for {key!r}.")
        self.load_state_dict(translated, strict=True)


class OpDSGNOEstimator(NeuralEstimator):
    """Condition a trained OpDS graph network on canonical surface observations."""

    model_id = "opds-gno"
    network_type = OpDSGNONetwork

    def _context_domain_mask(self, triples):
        return super()._context_domain_mask(triples) & self.network._inside(_positions(triples))

    def _condition(self, triples):
        graph = self.network._encode_usable(triples)
        return lambda query: self.network.query_native(graph, _positions(query))


def opds_loss(
    network: OpDSGNONetwork,
    context: Tensor,
    *,
    butterfly_steps: tuple[float, float] = (0.1, 0.01),
    calendar_steps: tuple[float, float] = (0.02, 0.1),
    butterfly_slack: float = 1e-3,
    calendar_slack: float = 1e-3,
) -> dict[str, Tensor]:
    """Five unweighted reference loss terms on one snapshot, on caller-selected grids.

    Steps are in (rho,z). Vega-weighted relative fitting error is scored at source
    nodes. Calendar differences compare the same log-strike across adjacent maturities.
    In the reference configuration weights for fit, butterfly, calendar, reg_z and
    reg_r are 1, 10, 10, 0.01 and 0.01. Training code owns any random context dropout.
    """
    graph = network.encode(context)
    rho, z = graph.positions.unbind(1)
    iv = graph.iv[:, 0]
    d1 = -z / iv + 0.5 * rho * iv
    # Vega per unit of discounted forward and absolute volatility. Its common
    # constant cancels in the normalization; log-space avoids deep-wing underflow.
    weight = (torch.softmax(rho.log() - 0.5 * d1.square(), dim=0) * len(rho)).clamp_min(1)

    def rms(values):
        return torch.linalg.vector_norm(values) / math.sqrt(values.numel())

    def axes(steps):
        if len(steps) != 2 or any(not math.isfinite(step) or step <= 0 for step in steps):
            raise ValueError("Grid steps must be finite and positive.")
        rr, zz = (
            torch.arange(*limits, step, device=iv.device, dtype=iv.dtype)
            for limits, step in zip((network.rho_lim, network.z_lim), steps)
        )
        if len(rr) < 2 or len(zz) < 2:
            raise ValueError("The loss needs at least two grid points on each axis.")
        return torch.meshgrid(rr, zz, indexing="ij")

    def sample(r, z):
        grid = torch.stack((r, z), dim=-1)
        return network.query_native(graph, grid.reshape(-1, 2), mask=False).reshape(r.shape)

    r, z = axes(butterfly_steps)
    s = sample(r, z)
    sr, sz = torch.gradient(s, spacing=(r[:, 0], z[0]), dim=(0, 1))
    srr = torch.gradient(sr, spacing=(r[:, 0],), dim=(0,))[0]
    szz = torch.gradient(sz, spacing=(z[0],), dim=(1,))[0]
    safe_iv = s.clamp_min(0.005)
    d1 = -z / safe_iv + 0.5 * r * safe_iv
    d2 = d1 - r * safe_iv
    indicator = (1 + sz * d1) * (1 + sz * d2) + s * szz

    r, z = axes(calendar_steps)
    low = sample(r[:-1], z[:-1])
    high = sample(r[1:], z[:-1] * r[:-1] / r[1:])
    calendar = high / low.clamp_min(0.001) - r[:-1] / r[1:]
    return {
        "fit": rms(weight.sqrt() * (graph.fitted - iv) / iv),
        "but": torch.relu(-indicator - butterfly_slack).mean(),
        "cal": torch.relu(-calendar - calendar_slack).mean(),
        "reg_z": rms(szz),
        "reg_r": rms(srr),
    }
