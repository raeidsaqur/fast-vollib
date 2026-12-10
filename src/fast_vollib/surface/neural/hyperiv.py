"""HyperIV (Yang et al., ICML 2025) for conditioning on a set of IV quotes.

Reference architecture and training objective: https://github.com/qmfin/hyperiv
"""

from __future__ import annotations

from collections.abc import Callable
import math

import numpy as np
from scipy.special import ndtr
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..errors import SurfaceValidationError
from ..observations import SurfaceObservations
from ._base import NeuralEstimator


class HyperIVNetwork(nn.Module):
    """A quote-set encoder that produces the weights of a 2–16–16–1 smile network.

    Unbatched context has shape (N, 3) in (k, T, IV) order. A batch can use
    (B, N, 3) and a boolean (B, N) context_mask with True for observed rows.
    Query coordinates follow the same batch convention and end in (k, T).
    """

    decoder_width = 16
    # Weight and bias sizes for each affine layer in decoder evaluation order.
    _sizes = (32, 16, 256, 16, 16, 1)

    def __init__(self, *, hidden_dim: int = 128, num_heads: int = 2, num_layers: int = 2):
        super().__init__()
        if not all(type(x) is int and x > 0 for x in (hidden_dim, num_heads, num_layers)):
            raise SurfaceValidationError(
                "Encoder widths, head count and layer count must be positive integers."
            )
        if hidden_dim % num_heads:
            raise SurfaceValidationError("hidden_dim must be divisible by num_heads.")
        self.config = {"hidden_dim": hidden_dim, "num_heads": num_heads, "num_layers": num_layers}
        self.fc1 = nn.Linear(3, hidden_dim)
        self.attention_layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                hidden_dim, num_heads, dim_feedforward=hidden_dim, dropout=0.0, batch_first=True
            )
            for _ in range(num_layers)
        )
        self.fc2 = nn.Linear(hidden_dim, sum(self._sizes))

    def encode(self, context: Tensor, context_mask: Tensor | None = None) -> Tensor:
        """Produce one packed decoder per snapshot; padding never enters the mean."""
        if context.ndim not in (2, 3) or context.shape[-1] != 3 or context.shape[-2] == 0:
            raise SurfaceValidationError(
                "Expected one or more (k, T, IV) context rows per snapshot."
            )
        if context_mask is not None and (
            context_mask.shape != context.shape[:-1]
            or context_mask.dtype != torch.bool
            or context_mask.device != context.device
            or not context_mask.any(dim=-1).all()
        ):
            raise SurfaceValidationError(
                "context_mask must mark at least one row of each snapshot on the context device."
            )
        unbatched = context.ndim == 2
        if unbatched:
            context = context.unsqueeze(0)
            if context_mask is not None:
                context_mask = context_mask.unsqueeze(0)
        padding = None if context_mask is None else ~context_mask
        if padding is not None:
            context = context.masked_fill(padding.unsqueeze(-1), 0)
        embedding = self.fc1(context)
        for layer in self.attention_layers:
            embedding = layer(embedding, src_key_padding_mask=padding)
        if context_mask is None:
            pooled = embedding.mean(dim=1)
        else:
            weighted = embedding.masked_fill(~context_mask.unsqueeze(-1), 0)
            pooled = weighted.sum(dim=1) / context_mask.sum(dim=1, keepdim=True)
        result = self.fc2(pooled)
        return result[0] if unbatched else result

    def decode(self, parameters: Tensor, points: Tensor) -> Tensor:
        """Evaluate the already generated decoder on new query coordinates."""
        if (
            parameters.ndim not in (1, 2)
            or points.ndim != parameters.ndim + 1
            or points.shape[-1] != 2
            or parameters.shape[-1] != sum(self._sizes)
            or points.shape[:-2] != parameters.shape[:-1]
        ):
            raise SurfaceValidationError(
                "Expected matching decoder and query batches with query rows (k, T)."
            )
        w1, b1, w2, b2, w3, b3 = parameters.split(self._sizes, dim=-1)
        prefix = parameters.shape[:-1]
        width = self.decoder_width
        x = (points @ w1.reshape(*prefix, width, 2).transpose(-2, -1) + b1.unsqueeze(-2)).tanh()
        x = (x @ w2.reshape(*prefix, width, width).transpose(-2, -1) + b2.unsqueeze(-2)).tanh()
        return F.softplus((x * w3.unsqueeze(-2)).sum(dim=-1) + b3)

    def forward(
        self, context: Tensor, points: Tensor, context_mask: Tensor | None = None
    ) -> Tensor:
        return self.decode(self.encode(context, context_mask), points)


class HyperIVEstimator(NeuralEstimator):
    """Apply a trained quote-set encoder once, then reuse its conditioned decoder."""

    model_id = "hyperiv"
    network_type = HyperIVNetwork

    def _condition(self, triples: Tensor) -> Callable[[Tensor], Tensor]:
        parameters = self.network.encode(triples)
        return lambda points: self.network.decode(parameters, points)


def select_hyperiv_anchors(quotes: SurfaceObservations) -> SurfaceObservations:
    """Select nine reference quotes as a sparse conditioning set.

    Select the nearest distinct year fractions to 7/365, 30/365 and 90/365.
    Per maturity select three distinct quotes nearest to signed, undiscounted
    Black forward deltas +0.50, +0.25 and -0.25, using the observed option side.
    A maturity tie favors the earlier expiry; tied quote distances favor lower
    k, then IV, then original row order. Missing or zero IV is ineligible.
    Return original rows with all IDs and fields; missing coverage raises.
    """
    if quotes.is_call is None:
        raise SurfaceValidationError("Anchor selection requires observed call/put sides.")
    if len(np.unique(quotes.surface_id)) != 1:
        raise SurfaceValidationError("Anchor selection requires a single snapshot.")
    observed = np.flatnonzero(np.isfinite(quotes.iv) & (quotes.iv > 0))
    expiries = np.unique(quotes.T[observed])
    if len(expiries) < 3:
        raise SurfaceValidationError(
            "Anchor selection requires three distinct observed maturities."
        )
    rows = []
    for target_days in (7, 30, 90):
        closest = np.argmin(np.abs(expiries - target_days / 365.0))
        maturity = expiries[closest]
        expiries = np.delete(expiries, closest)
        candidates = observed[quotes.T[observed] == maturity]
        total_vol = quotes.iv[candidates] * np.sqrt(maturity)
        d1 = -quotes.k[candidates] / total_vol + total_vol / 2
        direction = np.where(quotes.is_call[candidates], 1.0, -1.0)
        delta = direction * ndtr(direction * d1)
        eligible = np.ones(len(candidates), dtype=bool)
        for target in (0.5, 0.25, -0.25):
            ids = np.flatnonzero(eligible & ((direction > 0) == (target > 0)))
            if not len(ids):
                raise SurfaceValidationError(
                    "Each selected maturity needs two observed calls and one put."
                )
            indices = candidates[ids]
            order = np.lexsort(
                (indices, quotes.iv[indices], quotes.k[indices], np.abs(delta[ids] - target))
            )
            selected = ids[order[0]]
            rows.append(candidates[selected])
            eligible[selected] = False
    return quotes.subset(rows)


def hyperiv_regularizers(
    network: HyperIVNetwork, context: Tensor, k: Tensor, maturities: Tensor
) -> dict[str, Tensor]:
    """Return the paper's sampled calendar, butterfly and density-mass terms.

    The tensor computation retains gradients to the conditioning network. Add
    the terms to query IV MSE for the reference objective. A common discrete
    arbitrage score can be computed independently via surface.arbitrage_penalty.
    The two axes must share the context dtype and device.
    """
    if context.ndim != 2:
        raise SurfaceValidationError("Compute the HyperIV regularizers on one snapshot per call.")
    if any(
        axis.ndim != 1
        or axis.numel() == 0
        or axis.device != context.device
        or axis.dtype != context.dtype
        or not torch.isfinite(axis).all()
        or not (axis[1:] > axis[:-1]).all()
        for axis in (k, maturities)
    ):
        raise SurfaceValidationError(
            "Expected finite, increasing k and T axes on the context dtype and device."
        )
    if k.numel() < 2 or not (maturities > 0).all():
        raise SurfaceValidationError(
            "Density quadrature requires two or more k points and positive maturities."
        )
    coords = torch.cartesian_prod(k, maturities).requires_grad_(True)
    sigma = network(context, coords)
    ds = torch.autograd.grad(sigma.sum(), coords, create_graph=True)[0]
    dk, dt = ds.unbind(dim=-1)
    dkk = torch.autograd.grad(dk.sum(), coords, create_graph=True)[0][:, 0]
    x, t = coords.unbind(dim=-1)
    g = (1 - x * dk / sigma).square() - (0.5 * t * sigma * dk).square() + t * sigma * dkk
    total_vol = sigma * t.sqrt()
    d_minus = -x / total_vol - total_vol / 2
    density = g * (-d_minus.square() / 2).exp() / (math.sqrt(2 * math.pi) * total_vol)
    mass = torch.trapezoid(density.reshape(len(k), len(maturities)), k, dim=0)
    return {
        "calendar": F.relu(-(sigma + 2 * t * dt)).mean(),
        "butterfly": F.relu(-g).mean(),
        "density_mass": (mass - 1).square().mean(),
    }
