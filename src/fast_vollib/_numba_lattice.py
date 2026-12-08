"""Numba kernel for the American binomial lattice.

Kept in its own module so importing :mod:`fast_vollib.american` never imports
Numba; the kernel is compiled on first use and cached on disk.
"""

from __future__ import annotations

import math

import numba
import numpy as np


@numba.njit(parallel=True, cache=True, fastmath=False)
def american_lattice_rows(
    is_call, S, K, r, dt, u, d, p_up, p_down, n
):  # pragma: no cover - compiled
    rows = S.size
    price = np.empty(rows)
    nodes1 = np.empty((rows, 2))
    nodes2 = np.empty((rows, 3))
    for row in numba.prange(rows):
        sign = 1.0 if is_call[row] else -1.0
        strike = K[row]
        log_s = math.log(S[row])
        log_d = math.log(d[row])
        log_ud = math.log(u[row]) - log_d
        disc = math.exp(-r[row] * dt[row])
        pu = disc * p_up[row]
        pd = disc * p_down[row]
        values = np.empty(n + 1)
        for j in range(n + 1):
            values[j] = max(sign * (math.exp(log_s + n * log_d + j * log_ud) - strike), 0.0)
        for i in range(n - 1, -1, -1):
            base = log_s + i * log_d
            for j in range(i + 1):
                continuation = pu * values[j + 1] + pd * values[j]
                exercise = sign * (math.exp(base + j * log_ud) - strike)
                values[j] = continuation if continuation > exercise else exercise
            if i == 2:
                for j in range(3):
                    nodes2[row, j] = values[j]
            elif i == 1:
                nodes1[row, 0] = values[0]
                nodes1[row, 1] = values[1]
        price[row] = values[0]
    return price, nodes1, nodes2
