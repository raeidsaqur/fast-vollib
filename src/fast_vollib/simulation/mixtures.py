"""Seeded pooling of complete scenario paths with source row lineage."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from .._random_api import namespace_of, random_stream
from .._simulation_errors import SimulationValidationError
from .scenario import Scenario


@dataclass(frozen=True)
class PooledScenarios:
    scenario: Scenario
    provenance: tuple[tuple[str, int], ...]
    counts: Mapping[str, int]


def pool_scenarios(
    sources: Mapping[str, Scenario], *, rng: Any, counts: Mapping[str, int] | None = None
) -> PooledScenarios:
    """Select without replacement within each source and shuffle rows together."""
    if not sources or (counts is not None and sources.keys() != counts.keys()):
        raise SimulationValidationError("Expected named scenarios and matching count keys.")
    first = next(iter(sources.values()))
    native = namespace_of(first.states) == "torch"
    if native:
        import torch

        device = first.states.device
        generator = random_stream(rng, namespace="torch", device=device).handle
    else:
        generator = random_stream(rng, namespace="numpy").handle
    blocks = []
    lineage: list[tuple[str, int]] = []
    realized = {}
    for name, source in sources.items():
        if (
            not isinstance(name, str)
            or not name
            or source.underlier != first.underlier
            or source.state_names != first.state_names
            or namespace_of(source.states) != ("torch" if native else "numpy")
            or source.states.dtype != (torch.float64 if native else np.float64)
            or (native and source.states.device != device)
            or not (
                torch.equal(source.time_grid, first.time_grid)
                if native
                else np.array_equal(source.time_grid, first.time_grid)
            )
        ):
            raise SimulationValidationError(
                "Pooling requires named float64 scenarios with matching underlier, grid and states."
            )
        count = counts[name] if counts is not None else source.n_paths
        if (
            isinstance(count, bool)
            or not isinstance(count, (int, np.integer))
            or not 0 <= count <= source.n_paths
        ):
            raise SimulationValidationError(
                "Count must be an integer between zero and the source size."
            )
        if native:
            rows = (
                torch.arange(count, device=device)
                if count == source.n_paths
                else torch.randperm(source.n_paths, device=device, generator=generator)[:count]
            )
        else:
            rows = (
                np.arange(count)
                if count == source.n_paths
                else generator.choice(source.n_paths, count, replace=False)
            )
        blocks.append(source.states[rows])
        lineage.extend((name, int(i)) for i in rows.tolist())
        realized[name] = int(count)
    if not lineage:
        raise SimulationValidationError("Select at least one path.")
    order = (
        torch.randperm(len(lineage), device=device, generator=generator)
        if native
        else generator.permutation(len(lineage))
    )
    scenario = Scenario.from_states(
        first.underlier,
        time_grid=first.time_grid,
        state_names=first.state_names,
        states=(torch.cat(blocks) if native else np.concatenate(blocks))[order],
    )
    return PooledScenarios(
        scenario, tuple(lineage[i] for i in order.tolist()), MappingProxyType(realized)
    )
