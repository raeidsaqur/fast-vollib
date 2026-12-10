"""Joint Gaussian sampler for rough Bergomi dynamics on irregular grids."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, ClassVar

import numpy as np
from scipy.special import hyp2f1

from .._random_api import namespace_of, random_stream, standard_normal
from .._simulation_errors import SimulationValidationError
from .gbm import _validate_parameter


@dataclass(frozen=True)
class ForwardVarianceCurve:
    """Right-continuous annual variance levels, constant beyond the last end time."""

    end_times: tuple[float, ...]
    levels: tuple[float, ...]

    def __post_init__(self) -> None:
        for name in ("end_times", "levels"):
            values = tuple(
                _validate_parameter(x, field=name, positive=True) for x in getattr(self, name)
            )
            if name == "end_times":
                values = tuple(float(v) for v in values)
            object.__setattr__(self, name, values)
        if (
            not self.levels
            or len(self.end_times) != len(self.levels)
            or np.any(np.diff(self.end_times) <= 0)
        ):
            raise SimulationValidationError(
                "Provide one increasing positive end time per variance level."
            )

    def __call__(self, times: Any) -> Any:
        if namespace_of(times) == "torch":
            import torch

            levels = torch.stack(
                [torch.as_tensor(v, device=times.device, dtype=times.dtype) for v in self.levels]
            )
            return levels[
                torch.searchsorted(times.new_tensor(self.end_times[:-1]), times, right=True)
            ]
        return np.asarray(self.levels)[np.searchsorted(self.end_times[:-1], times, side="right")]

    @classmethod
    def from_atm_iv(cls, times: Any, iv: Any) -> ForwardVarianceCurve:
        """Estimate interval variance from slopes of ATM total variance."""
        t, vol = np.asarray(times, dtype=float), np.asarray(iv, dtype=float)
        if (
            t.ndim != 1
            or vol.shape != t.shape
            or np.any(vol <= 0)
            or np.any(np.diff(np.r_[0, t]) <= 0)
        ):
            raise SimulationValidationError(
                "Expected positive ATM IVs at increasing positive maturities."
            )
        return cls(tuple(t), tuple(np.diff(np.r_[0, t * vol**2]) / np.diff(np.r_[0, t])))


def _joint_covariance(t: np.ndarray, H: float) -> np.ndarray:
    # Integrate the power kernels after scaling the integration variable by min(s,t).
    s = np.minimum.outer(t, t)
    gap = np.abs(np.subtract.outer(t, t))
    beta = H + 0.5
    zz = s ** (2 * H)
    off = gap > 0
    zz[off] = (
        2
        * H
        / beta
        * s[off] ** beta
        * gap[off] ** (beta - 1)
        * hyp2f1(1 - beta, beta, beta + 1, -s[off] / gap[off])
    )
    wz = np.sqrt(2 * H) / beta * (t**beta - (t - s) ** beta)
    return np.block([[s, wz], [wz.T, zz]])


def _numpy_grid(grid: Any) -> np.ndarray:
    if not isinstance(grid, np.ndarray) or grid.dtype != np.float64:
        raise SimulationValidationError("Sampling requires a NumPy float64 grid.")
    if (
        grid.ndim != 1
        or len(grid) < 2
        or grid[0] != 0
        or not np.isfinite(grid).all()
        or np.any(np.diff(grid) <= 0)
    ):
        raise SimulationValidationError("Expected an increasing finite grid starting at zero.")
    return grid


@dataclass(frozen=True)
class RoughBergomi:
    """Rough lognormal variance with a left-point log spot discretization."""

    H: float
    eta: float
    rho: float
    xi0: float | ForwardVarianceCurve
    drift: float = 0.0
    state_names: ClassVar = ("spot", "variance")

    def __post_init__(self) -> None:
        for name in ("H", "eta", "rho", "drift"):
            _validate_parameter(getattr(self, name), field=name)
        if not 0 < self.H < 0.5 or self.eta < 0 or not -1 < self.rho < 1:
            raise SimulationValidationError("Require 0 < H < 0.5, eta >= 0 and |rho| < 1.")
        if not isinstance(self.xi0, ForwardVarianceCurve):
            _validate_parameter(self.xi0, field="xi0", positive=True)

    @classmethod
    def risk_neutral(
        cls, *, rate: float, dividend_yield: float = 0.0, **kwargs: Any
    ) -> RoughBergomi:
        _validate_parameter(rate, field="rate")
        _validate_parameter(dividend_yield, field="dividend_yield")
        process = cls(drift=rate - dividend_yield, **kwargs)
        if process.eta and process.rho > 0:
            raise SimulationValidationError(
                "Risk-neutral rough Bergomi requires nonpositive correlation."
            )
        return process

    def params(self) -> dict[str, Any]:
        params: dict[str, Any] = dict(
            H=self.H, eta=self.eta, rho=self.rho, drift=self.drift, xi0=self.xi0
        )
        if isinstance(self.xi0, ForwardVarianceCurve):
            params.update(
                {
                    f"xi0_{i}": v
                    for i, v in enumerate(self.xi0.levels)
                    if namespace_of(v) is not None
                }
            )
        return params

    def sample(
        self,
        *,
        initial_state: Any,
        time_grid: Any,
        n_paths: int,
        rng: Any,
        antithetic: bool = False,
    ) -> Any:
        prepared = self._prepare(time_grid)
        spot = _validate_parameter(initial_state["spot"], field="spot", positive=True)
        variance = _validate_parameter(initial_state["variance"], field="variance", positive=True)
        if abs(variance - prepared.curve[0]) > 1e-12 * prepared.curve[0]:
            raise SimulationValidationError("Initial variance must equal xi0(0).")
        return prepared.draw(self, spot, n_paths, rng, antithetic)

    def _prepare(self, time_grid: Any) -> _PreparedPaths:
        if namespace_of(time_grid) == "torch":
            return _prepare_torch(self, time_grid)
        requested = _numpy_grid(time_grid)
        grid = requested
        if isinstance(self.xi0, ForwardVarianceCurve):
            jumps = np.asarray(self.xi0.end_times[:-1])
            # Use the curve date internally when an observation differs only
            # by arithmetic roundoff. Preserve the requested output labels.
            snapped = requested.copy()
            for jump in jumps[(jumps > 0) & (jumps <= requested[-1])]:
                near = np.flatnonzero(np.isclose(requested, jump, rtol=1e-12, atol=0))
                if len(near) == 1:
                    snapped[near[0]] = jump
            grid = np.union1d(snapped, jumps[jumps < snapped[-1]])
            positions = np.searchsorted(grid, snapped)
            curve = self.xi0(grid)
        else:
            curve = np.full_like(grid, self.xi0)
            positions = np.arange(len(grid))
        factor = None
        if self.eta:
            try:
                factor = np.linalg.cholesky(_joint_covariance(grid[1:], self.H))
            except np.linalg.LinAlgError as exc:
                raise SimulationValidationError(
                    "Gaussian covariance is unresolved on this grid."
                ) from exc
        return _PreparedPaths(grid, positions, curve, factor, np)


@dataclass(frozen=True)
class _PreparedPaths:
    grid: Any
    positions: Any
    curve: Any
    factor: Any
    xp: Any

    def draw(
        self,
        model: RoughBergomi,
        spot: Any,
        count: int,
        rng: Any,
        antithetic: bool,
        *,
        terminal: bool = False,
    ) -> Any:
        xp = self.xp
        native = xp is not np
        stream = random_stream(
            rng,
            namespace="torch" if native else "numpy",
            device=self.grid.device if native else None,
            dtype=self.grid.dtype,
        )
        steps = len(self.grid) - 1
        independent = standard_normal(stream, (count, steps), antithetic=antithetic)
        normals = None
        if self.factor is not None:
            normals = standard_normal(stream, (count, 2 * steps), antithetic=antithetic)
        states = self._evolve(model, spot, independent, normals, terminal)
        if not xp.all(xp.isfinite(states) & (states > 0)):
            raise SimulationValidationError("Path exceeded the float64 domain.")
        return states

    def _evolve(
        self, model: RoughBergomi, spot: Any, independent: Any, normals: Any, terminal: bool
    ) -> Any:
        xp = self.xp
        t = self.grid[1:]
        dt = t - self.grid[:-1]
        shock = independent * xp.sqrt(dt)
        curve = self.curve[None, :]
        variance = xp.broadcast_to(curve, (len(independent), len(self.grid)))
        if normals is not None:
            drivers = normals @ self.factor.T
            brownian, volterra = drivers[:, : len(t)], drivers[:, len(t) :]
            variance = xp.concatenate(
                (
                    variance[:, :1],
                    curve[:, 1:]
                    * xp.exp(model.eta * volterra - 0.5 * model.eta**2 * t ** (2 * model.H)),
                ),
                axis=1,
            )
            dw = xp.concatenate((brownian[:, :1], brownian[:, 1:] - brownian[:, :-1]), axis=1)
            shock = model.rho * dw + (1 - model.rho**2) ** 0.5 * shock
        left = variance[:, :-1]
        increments = (model.drift - 0.5 * left) * dt + xp.sqrt(left) * shock
        if terminal:
            states = spot * xp.exp(increments.sum(axis=1))
        else:
            log_spot = xp.concatenate(
                (xp.zeros_like(increments[:, :1]), xp.cumsum(increments, axis=1)), axis=1
            )
            states = xp.stack((spot * xp.exp(log_spot), variance), axis=-1)
            if len(self.grid) != len(self.positions):
                states = states[:, self.positions, :]
        return states


def _torch_covariance(t: Any, H: Any) -> Any:
    """Integrate the Volterra product on [0,min(s,t)] in two smooth coordinates."""
    import torch

    # Fixed Gauss-Legendre rule on [0,1]. Only its constant nodes and weights
    # originate on the host; the integral, H and grid stay on the device.
    nodes, weights = _legendre_rule()
    u, w = t.new_tensor(nodes), t.new_tensor(weights)
    beta = H + 0.5
    minimum = torch.minimum(t[:, None], t)
    blocks = []
    for row in range(0, len(t), 32):
        s = minimum[row : row + 32, :, None]
        gap = (t[row : row + 32, None] - t).abs().unsqueeze(-1)
        # Diagonal entries have an analytic value. Use a safe dummy gap
        # before branching so their unused quadrature derivatives stay finite.
        g = torch.where(gap == 0, s, gap)
        split = torch.minimum(s, g)
        # For x < split substitute x = split*u**8 to absorb x**(beta-1).
        low = 8 * split**beta * u ** (8 * beta - 1) * (g + split * u**8) ** (beta - 1)
        # Above split use log(x/split) to resolve arbitrarily close dates.
        width = torch.log(s / split)
        x = split * torch.exp(width * u)
        high = width * x**beta * (g + x) ** (beta - 1)
        zz = 2 * H * ((low + high) * w).sum(dim=-1)
        blocks.append(torch.where(gap.squeeze(-1) == 0, s.squeeze(-1) ** (2 * H), zz))
    zz = torch.cat(blocks)
    wz = (2 * H) ** 0.5 / beta * (t**beta - (t - minimum) ** beta)
    return torch.cat((torch.cat((minimum, wz), dim=1), torch.cat((wz.T, zz), dim=1)))


@lru_cache(maxsize=1)
def _legendre_rule() -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(48)
    return (x + 1) / 2, w / 2


def _check_torch_grid(requested: Any) -> None:
    import torch

    if (
        requested.dtype != torch.float64
        or requested.ndim != 1
        or len(requested) < 2
        or requested[0] != 0
        or not torch.all(torch.isfinite(requested))
        or not torch.all(requested[1:] > requested[:-1])
    ):
        raise SimulationValidationError(
            "Expected an increasing finite torch.float64 grid starting at zero."
        )


def _prepare_torch(model: RoughBergomi, requested: Any) -> _PreparedPaths:
    import torch

    _check_torch_grid(requested)
    grid = requested
    if isinstance(model.xi0, ForwardVarianceCurve):
        ends = requested.new_tensor(model.xi0.end_times[:-1])
        jumps = ends[ends <= requested[-1]]
        snapped = requested
        for jump in jumps.unbind():
            near = torch.isclose(requested, jump, rtol=1e-12, atol=0)
            snapped = torch.where(near & (near.sum() == 1), jump, snapped)
        grid = torch.unique(torch.cat((snapped, jumps)), sorted=True)
        positions = torch.searchsorted(grid, snapped)
        curve = model.xi0(grid)
    else:
        positions = torch.arange(len(grid), device=grid.device)
        curve = torch.ones_like(grid) * model.xi0
    factor = None
    if model.eta or getattr(model.eta, "requires_grad", False):
        factor, info = torch.linalg.cholesky_ex(_torch_covariance(grid[1:], model.H))
        if info.item():
            raise SimulationValidationError("Gaussian covariance is unresolved on this grid.")
    return _PreparedPaths(grid, positions, curve, factor, torch)
