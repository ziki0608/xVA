"""Correlated multi-pair GBM simulation under the domestic risk-neutral measure.

With deterministic rates, the domestic risk-neutral drift of each FORDOM
spot is r_dom(t) - r_for(t), so the spot is a deterministic forward times a
lognormal martingale:

    S_i(t) = F_i(0, t) * exp(-0.5 * sigma_i^2 * t + sigma_i * W_i(t))

with corr(dW_i, dW_j) = rho_ij. This makes E[S_i(t)] = F_i(0, t) exact on
the grid (no discretisation bias).
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from .market import MarketData


def build_time_grid(trades, horizon_step: float = 1.0 / 52.0,
                    extra_times: Sequence[float] = ()) -> np.ndarray:
    """Union of a regular grid up to the last trade date and all trade dates."""
    last = max(tr.last_date for tr in trades)
    grid = np.arange(0.0, last + 1e-9, horizon_step)
    dates = [tr.last_date for tr in trades]
    for tr in trades:
        for attr in ("near_date", "far_date", "fixing", "settlement", "maturity"):
            if hasattr(tr, attr) and getattr(tr, attr) is not None:
                dates.append(float(getattr(tr, attr)))
    grid = np.unique(np.round(np.concatenate(
        [grid, np.asarray(dates), np.asarray(extra_times, dtype=float), [last]]), 10))
    return grid[grid <= last + 1e-9]


def simulate_fx_paths(market: MarketData, pairs: List[str],
                      time_grid: np.ndarray, n_paths: int,
                      seed: int = 42,
                      antithetic: bool = True) -> Dict[str, np.ndarray]:
    """Simulate spot paths for each pair.

    Returns {pair: array (n_paths, n_times)} with time_grid[0] == 0 giving
    today's spot exactly.
    """
    rng = np.random.default_rng(seed)
    n_t = len(time_grid)
    n_pairs = len(pairs)
    dt = np.diff(time_grid)

    corr = market.correlation_matrix(pairs)
    chol = np.linalg.cholesky(corr)

    half = (n_paths + 1) // 2 if antithetic else n_paths
    z = rng.standard_normal((half, n_t - 1, n_pairs))
    if antithetic:
        z = np.concatenate([z, -z], axis=0)[:n_paths]

    # correlate across pairs
    z = z @ chol.T                                   # (n_paths, n_t-1, n_pairs)

    out: Dict[str, np.ndarray] = {}
    for i, pair in enumerate(pairs):
        vc = market.fx_pairs[pair].vol_curve
        # forward std dev of the log-spot over each step: sqrt(w(t2) - w(t1))
        step_std = np.sqrt(vc.step_variance(time_grid[:-1], time_grid[1:]))
        dx = z[:, :, i] * step_std[None, :]
        x = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(dx, axis=1)], axis=1)
        fwd = market.fx_forward(pair, time_grid)          # (n_t,)
        drift = -0.5 * vc.total_variance(time_grid)       # -1/2 w(t)
        out[pair] = fwd[None, :] * np.exp(drift[None, :] + x)
    return out
