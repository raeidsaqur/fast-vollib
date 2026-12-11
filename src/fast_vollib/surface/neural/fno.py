"""Fourier neural operator on a uniform forward log-moneyness and maturity lattice.

The spectral layer follows Li et al., *Fourier Neural Operator for Parametric
Partial Differential Equations* (ICLR 2021). This IV estimator is a grid-based
alternative to the graph operator used in Operator Deep Smoothing.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..errors import SurfaceValidationError
from ..grid import IVSurface
from ..materialize import GridIVSurface
from ._base import NeuralEstimator, _tensor_query

Domain = tuple[float, float, float, float]


class _SpectralMix(nn.Module):
    """Learn channel mixing independently for each retained Fourier mode."""

    def __init__(self, width: int, modes_k: int, modes_t: int):
        super().__init__()
        # First axis distinguishes the two bands of signed k frequencies.
        # Store real and imaginary parts together to support real dtype conversion.
        shape = (2, width, width, modes_k, modes_t, 2)
        self.weights = nn.Parameter(torch.randn(shape) / math.sqrt(2 * width))

    def forward(self, field: Tensor) -> Tensor:
        spectrum = torch.fft.rfft2(field)
        result = torch.zeros_like(spectrum)
        weights = torch.view_as_complex(self.weights.contiguous())
        modes_k, modes_t = weights.shape[-2:]
        for index, band in enumerate((slice(0, modes_k), slice(-modes_k, None))):
            result[:, band, :modes_t] = torch.einsum(
                "ikt,iokt->okt", spectrum[:, band, :modes_t], weights[index]
            )
        return torch.fft.irfft2(result, s=field.shape[-2:])


class IVFNONetwork(nn.Module):
    """Torch IV network for one irregular snapshot per forward call.

    `forward(triples, domain)` produces a positive IV lattice of shape
    `(n_k, n_t)`. `triples` contains rows of (k, T, annualized IV).
    `domain` is (k_min, k_max, T_min, T_max), with positive maturities in years.
    `predict(triples, query, domain)` interpolates at query rows inside this
    domain and supports differentiation for offline training. Set the IV mean
    and scale from training data, and reuse both at inference.
    """

    def __init__(
        self,
        *,
        n_k: int = 33,
        n_t: int = 17,
        width: int = 16,
        depth: int = 3,
        modes_k: int = 6,
        modes_t: int = 5,
        padding: int = 4,
        iv_mean: float = 0.2,
        iv_scale: float = 0.1,
    ):
        super().__init__()
        for name, value, minimum in (
            ("n_k", n_k, 2),
            ("n_t", n_t, 2),
            ("width", width, 1),
            ("depth", depth, 1),
            ("modes_k", modes_k, 1),
            ("modes_t", modes_t, 1),
            ("padding", padding, 0),
        ):
            if type(value) is not int or value < minimum:
                raise SurfaceValidationError(f"{name} must be an integer >= {minimum}.")
        if 2 * modes_k > n_k + 2 * padding or modes_t > (n_t + 2 * padding) // 2 + 1:
            raise SurfaceValidationError("Fourier mode counts exceed the padded grid bandwidth.")
        if not math.isfinite(iv_mean) or not math.isfinite(iv_scale) or iv_scale <= 0:
            raise SurfaceValidationError("Expected finite IV mean and finite positive IV scale.")

        self.config = dict(
            n_k=n_k,
            n_t=n_t,
            width=width,
            depth=depth,
            modes_k=modes_k,
            modes_t=modes_t,
            padding=padding,
            iv_mean=iv_mean,
            iv_scale=iv_scale,
        )
        self.n_k, self.n_t, self.padding = n_k, n_t, padding
        self.iv_mean, self.iv_scale = iv_mean, iv_scale
        self.lift = nn.Conv2d(5, width, 1)
        self.spectral = nn.ModuleList(_SpectralMix(width, modes_k, modes_t) for _ in range(depth))
        self.local = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(depth))
        self.readout = nn.Sequential(nn.Conv2d(width, width, 1), nn.GELU(), nn.Conv2d(width, 1, 1))

    def project(self, triples: Tensor, domain: Domain) -> Tensor:
        """Bin observations into mean standardized IV, occupancy, count, k and T channels.

        The last two channels span [-1, 1] on the declared grid. An empty cell
        has zero in the first three channels. Ties between nodes go to the
        smaller index on each axis.
        """
        k_min, k_max, t_min, t_max = domain
        if not all(map(math.isfinite, domain)) or not (k_min < k_max and 0 < t_min < t_max):
            raise SurfaceValidationError("Expected finite ordered bounds with positive maturities.")
        if triples.ndim != 2 or triples.shape[1] != 3:
            raise SurfaceValidationError("Expected context rows of (k, T, IV).")
        k, t, iv = triples.unbind(dim=1)
        keep = (
            (k >= k_min)
            & (k <= k_max)
            & (t >= t_min)
            & (t <= t_max)
            & torch.isfinite(iv)
            & (iv > 0)
        )
        rows = triples[keep]
        if rows.shape[0] == 0:
            raise SurfaceValidationError("FNO requires a positive IV inside the grid domain.")
        k, t, iv = rows.unbind(dim=1)
        k_axis = torch.linspace(k_min, k_max, self.n_k, device=triples.device, dtype=triples.dtype)
        t_axis = torch.linspace(t_min, t_max, self.n_t, device=triples.device, dtype=triples.dtype)
        i = torch.bucketize(k.contiguous(), torch.lerp(k_axis[:-1], k_axis[1:], 0.5))
        j = torch.bucketize(t.contiguous(), torch.lerp(t_axis[:-1], t_axis[1:], 0.5))
        cell = i * self.n_t + j

        # A canonical reduction order also fixes floating-point roundoff when
        # callers permute quotes or several exchanges quote the same contract.
        by_iv = iv.argsort(stable=True)
        order = by_iv[cell[by_iv].argsort(stable=True)]
        boundaries = torch.arange(self.n_k * self.n_t + 1, device=cell.device)
        counts = torch.searchsorted(cell[order], boundaries).diff()
        sums = torch.segment_reduce(iv[order], "sum", lengths=counts)
        mean = sums / counts.clamp_min(1)
        occupied = counts > 0
        feature = torch.where(occupied, (mean - self.iv_mean) / self.iv_scale, 0.0)
        grid = (self.n_k, self.n_t)
        k_pos, t_pos = torch.meshgrid(
            torch.linspace(-1, 1, self.n_k, device=triples.device, dtype=triples.dtype),
            torch.linspace(-1, 1, self.n_t, device=triples.device, dtype=triples.dtype),
            indexing="ij",
        )
        return torch.stack(
            (feature.reshape(grid), occupied.reshape(grid), counts.reshape(grid), k_pos, t_pos)
        )

    def forward(self, triples: Tensor, domain: Domain) -> Tensor:
        field = self.lift(self.project(triples, domain))
        pad = self.padding
        if pad:
            field = F.pad(field, (pad, pad, pad, pad))
        for spectral, local in zip(self.spectral, self.local):
            field = F.gelu(spectral(field) + local(field))
        if pad:
            field = field[:, pad:-pad, pad:-pad]
        return F.softplus(self.readout(field).squeeze(0))

    def predict(self, triples: Tensor, query: Tensor, domain: Domain) -> Tensor:
        """Sample the learned lattice by bilinear interpolation of total variance."""
        lattice = self(triples, domain)
        # Training tensors carry model-precision endpoints. For example, the
        # FP32 value of 0.09 lies just above its FP64 manifest coordinate.
        return _VarianceLattice.from_iv(lattice, domain, axis_dtype=query.dtype).evaluate(query)


def _uniform_axis(
    first: float, last: float, size: int, device: torch.device, dtype: torch.dtype
) -> Tensor:
    # Match the FP64 numpy.linspace axes used by the host interpolator, including
    # its explicit last endpoint. A one-ULP shift can change a missing stencil.
    axis = torch.arange(size, device=device, dtype=dtype) * ((last - first) / (size - 1))
    axis = axis + first
    axis[-1] = last
    return axis.double()


@dataclass(frozen=True)
class _VarianceLattice:
    k: Tensor
    t: Tensor
    variance: Tensor
    dtype: torch.dtype

    @classmethod
    def from_iv(
        cls, iv: Tensor, domain: Domain, *, axis_dtype: torch.dtype = torch.float64
    ) -> _VarianceLattice:
        k = _uniform_axis(*domain[:2], iv.shape[0], iv.device, axis_dtype)
        t = _uniform_axis(*domain[2:], iv.shape[1], iv.device, axis_dtype)
        iv = torch.where(torch.isfinite(iv) & (iv > 0), iv, torch.nan)
        return cls(k, t, iv.double().square() * t, iv.dtype)

    def evaluate(self, query: Tensor) -> Tensor:
        limits = (self.k[0], self.k[-1], self.t[0], self.t[-1])
        safe, valid = _tensor_query(query, self.variance.device, limits)
        # Preserve the caller's FP64 coordinates around knots, where moving the
        # query across a missing neighbour can change whether it is answered.
        coords = torch.where(valid[:, None], query, safe).double()
        k, t = coords.unbind(dim=1)
        right = torch.searchsorted(self.k, k.contiguous(), right=True).clamp(1, len(self.k) - 1)
        upper = torch.searchsorted(self.t, t.contiguous()).clamp(1, len(self.t) - 1)
        left, lower = right - 1, upper - 1
        alpha = (k - self.k[left]) / (self.k[right] - self.k[left])
        beta = (t - self.t[lower]) / (self.t[upper] - self.t[lower])

        # np.interp reads the exact k knot even if its adjacent knot is absent.
        # The subsequent maturity blend requires both columns, even at weight 0 or 1.
        def column(index: Tensor) -> tuple[Tensor, Tensor]:
            lo, hi = self.variance[left, index], self.variance[right, index]
            finite_lo, finite_hi = torch.isfinite(lo), torch.isfinite(hi)
            supported = (finite_lo | (k == self.k[right])) & (finite_hi | (k == self.k[left]))
            # At an isolated valid node use a constant extension for the
            # coordinate derivative; do not give a missing IV a numerical slope.
            finite_value = torch.where(finite_lo, lo, hi).nan_to_num()
            left_value = torch.where(finite_lo, lo, finite_value)
            right_value = torch.where(finite_hi, hi, finite_value)
            return torch.lerp(left_value, right_value, alpha), supported

        low, has_low = column(lower)
        high, has_high = column(upper)
        valid = valid & has_low & has_high
        ratio = torch.where(valid, torch.lerp(low, high, beta) / t, 1.0)
        return torch.where(valid, ratio.sqrt(), torch.nan).to(self.dtype)


@dataclass(frozen=True, slots=True, kw_only=True)
class _FNOGridSurface(GridIVSurface):
    _grid: _VarianceLattice

    def evaluate_tensor(self, query: Tensor) -> Tensor:
        """Read cached total variance on-device with gradients in query coordinates."""
        return self._grid.evaluate(query)


class IVFNOEstimator(NeuralEstimator):
    """Condition once and read the learned lattice using fast-vollib grid semantics."""

    model_id = "iv-fno"
    network_type = IVFNONetwork

    def _condition_surface(self, triples: Tensor) -> _FNOGridSurface:
        lattice = self.network(triples, self.domain).detach()
        grid = _VarianceLattice.from_iv(lattice, self.domain)
        host_iv = lattice.cpu().double().numpy()
        k_min, k_max, t_min, t_max = self.domain
        k = np.linspace(k_min, k_max, lattice.shape[0])
        t = np.linspace(t_min, t_max, lattice.shape[1])
        iv = np.where(np.isfinite(host_iv) & (host_iv > 0), host_iv, np.nan)
        surface = IVSurface.from_logmoneyness(k, t, iv)
        return _FNOGridSurface(
            surface, policy="total_variance", extrapolation="invalid", _grid=grid
        )
