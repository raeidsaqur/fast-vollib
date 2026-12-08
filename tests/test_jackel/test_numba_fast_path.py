"""
The Numba Householder fast path must agree with the NumPy loop it accelerates.

The fused kernel evaluates the normalised Black price by the erfcx difference, which cancels outside
Jäckel's region 4 (deep out of the money at small total volatility). There the kernel's answer was
off by up to 5e-13 relative, and by how much depended on the platform's libm: the nightly sweep
failed on grid:c:849 under glibc 2.43 (Ubuntu 26.04) while passing under glibc 2.39. Those rows are
now re-solved by the NumPy loop, so both paths must agree to a few ulps on every platform.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("numba", reason="numba not installed; the fast path is not used")

import fast_vollib.jackel.jackel_iv as jk  # noqa: E402


def _deep_otm_quotes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Log-moneyness and total volatility spanning regions 1 to 4, with the deep tail dense.
    x = np.repeat(-np.geomspace(1e-3, 2.0, 40), 40)
    s = np.tile(np.geomspace(1e-3, 1.0, 40), 40)
    beta = jk.normalised_black_call(x, s)
    keep = (beta > 1e-300) & (beta < np.exp(0.5 * x))
    return beta[keep], x[keep], s[keep]


def test_fast_path_matches_numpy_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    beta, x, s = _deep_otm_quotes()
    outside = jk._outside_erfcx_region(x, s)
    # The sample must exercise the rows the kernel cannot price to full precision.
    assert outside.sum() > 100

    assert jk._NUMBA_AVAILABLE
    fast = jk.jackel_iv_normalized(beta, x)
    monkeypatch.setattr(jk, "_NUMBA_AVAILABLE", False)
    slow = jk.jackel_iv_normalized(beta, x)

    assert np.all(np.isfinite(fast)) and np.all(np.isfinite(slow))
    rel = np.abs(fast - slow) / slow
    assert rel.max() <= 1e-14, (x[rel.argmax()], s[rel.argmax()], rel.max())
    # And both recover the generating volatility in the deep tail.
    assert np.max(np.abs(slow[outside] - s[outside]) / s[outside]) <= 1e-12
