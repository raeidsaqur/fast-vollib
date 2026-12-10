"""Local volatility with prescribed lognormal mixture marginals."""

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from scipy.special import softmax

from .._random_api import namespace_of, random_stream, standard_normal
from .._simulation_errors import SimulationValidationError
from .gbm import _validate_parameter
from .rbergomi import _numpy_grid


@dataclass(frozen=True)
class LognormalMixture:
    """Scalar Brigo–Mercurio diffusion under common proportional drift."""

    volatilities: tuple[float, ...]
    weights: tuple[float, ...]
    drift: float = 0.0
    state_names: ClassVar = ("spot",)

    def __post_init__(self) -> None:
        for name in ("volatilities", "weights"):
            object.__setattr__(
                self,
                name,
                tuple(
                    _validate_parameter(
                        x, field=name, positive=name == "volatilities", non_negative=True
                    )
                    for x in getattr(self, name)
                ),
            )
        _validate_parameter(self.drift, field="drift")
        if len(self.weights) != len(self.volatilities) or abs(sum(self.weights) - 1) > 1e-12:
            raise SimulationValidationError("Provide one weight per volatility, summing to one.")

    def params(self) -> dict[str, Any]:
        return {
            "drift": self.drift,
            "volatilities": self.volatilities,
            "weights": self.weights,
            **{
                f"volatility_{i}": v
                for i, v in enumerate(self.volatilities)
                if namespace_of(v) is not None
            },
            **{f"weight_{i}": v for i, v in enumerate(self.weights) if namespace_of(v) is not None},
        }

    def sample(
        self,
        *,
        initial_state: Any,
        time_grid: Any,
        n_paths: int,
        rng: Any,
        antithetic: bool = False,
    ) -> Any:
        native = namespace_of(time_grid) == "torch"
        spot = _validate_parameter(initial_state["spot"], field="spot", positive=True)
        if native:
            import torch

            from .rbergomi import _check_torch_grid

            _check_torch_grid(time_grid)
            grid = time_grid
            stream = random_stream(rng, namespace="torch", device=grid.device, dtype=grid.dtype)

            def vector(values: Any) -> Any:
                return torch.stack(
                    [torch.as_tensor(v, dtype=grid.dtype, device=grid.device) for v in values]
                )

            vols, weights = vector(self.volatilities), vector(self.weights)
            xp: Any = torch
        else:
            grid = _numpy_grid(time_grid)
            stream = random_stream(rng, namespace="numpy")
            vols, weights = np.array(self.volatilities), np.array(self.weights)
            xp = np
        active = weights > 0
        vols, weights = vols[active], weights[active]
        weights = weights / weights.sum()
        count = n_paths // 2 if antithetic else n_paths
        if native:
            first = vols[
                torch.multinomial(weights, count, replacement=True, generator=stream.handle)
            ]
        else:
            first = stream.handle.choice(vols, size=count, p=weights)
        sigma = xp.concatenate((first, first)) if antithetic else first
        shocks = standard_normal(stream, (n_paths, len(grid) - 1), antithetic=antithetic)
        history = [xp.zeros_like(sigma)]
        for j, dt in enumerate(grid[1:] - grid[:-1]):
            t = grid[j]
            current = history[-1]
            if j:
                z = (current[:, None] - (self.drift - 0.5 * vols**2) * t) / (vols * xp.sqrt(t))
                logits = xp.log(weights / vols) - 0.5 * z * z
                posterior = torch.softmax(logits, dim=1) if native else softmax(logits, axis=1)
                sigma = xp.sqrt(posterior @ (vols**2))
            history.append(
                current + (self.drift - 0.5 * sigma**2) * dt + sigma * xp.sqrt(dt) * shocks[:, j]
            )
        states = spot * xp.exp(xp.stack(history, axis=1)[:, :, None])
        if not xp.all(xp.isfinite(states) & (states > 0)):
            raise SimulationValidationError("Mixture path exceeded the float64 domain.")
        return states
