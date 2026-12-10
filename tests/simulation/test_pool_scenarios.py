import numpy as np
import pytest

from fast_vollib.simulation import Scenario, SimulationValidationError, pool_scenarios


def test_pool_lineage_and_counts():
    sources = {
        k: Scenario.from_states(
            "X", time_grid=[0, 1], states=np.arange(12.0).reshape(6, 2, 1) + offset
        )
        for k, offset in [("a", 0), ("b", 20)]
    }
    pooled = pool_scenarios(sources, rng=43, counts={"a": 2, "b": 3})
    assert pooled.counts == {"a": 2, "b": 3}
    assert len(set(pooled.provenance)) == 5
    for row, (name, index) in zip(pooled.scenario.states, pooled.provenance):
        np.testing.assert_array_equal(row, sources[name].states[index])
    with pytest.raises(SimulationValidationError):
        pool_scenarios(sources, rng=0, counts={"a": 7, "b": 0})
