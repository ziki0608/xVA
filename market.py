"""Market data objects: discount curves, credit curves, FX market data.

Conventions
-----------
* All times are in year fractions (ACT/365 style floats).
* Discount curves use continuously-compounded zero rates with linear
  interpolation in the zero rate (flat extrapolation).
* Credit curves are piecewise-constant hazard-rate curves. A convenience
  constructor builds them from a flat CDS spread via lambda = s / (1 - R).
* FX pairs are quoted as FORDOM, "EURUSD" = number of USD (domestic/base
  currency) per 1 EUR (foreign currency). The engine's base currency is the
  domestic currency of every pair (typically USD).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Sequence

import numpy as np


# --------------------------------------------------------------------------- #
# Discount curve
# --------------------------------------------------------------------------- #
class DiscountCurve:
    """Deterministic zero curve, continuously compounded, linear in zero rate."""

    def __init__(self, times: Sequence[float], zero_rates: Sequence[float]):
        self.times = np.asarray(times, dtype=float)
        self.zeros = np.asarray(zero_rates, dtype=float)
        if self.times.ndim != 1 or self.times.shape != self.zeros.shape:
            raise ValueError("times and zero_rates must be 1-D and equal length")
        if np.any(np.diff(self.times) <= 0):
            raise ValueError("times must be strictly increasing")

    @classmethod
    def flat(cls, rate: float) -> "DiscountCurve":
        return cls([0.0001, 50.0], [rate, rate])

    def zero(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return np.interp(t, self.times, self.zeros)

    def df(self, t) -> np.ndarray:
        """Discount factor from 0 to t."""
        t = np.asarray(t, dtype=float)
        return np.exp(-self.zero(t) * t)

    def fwd_df(self, t, T) -> np.ndarray:
        """Forward discount factor between t and T (deterministic rates)."""
        return self.df(T) / self.df(t)


# --------------------------------------------------------------------------- #
# Credit curve
# --------------------------------------------------------------------------- #
class CreditCurve:
    """Piecewise-constant hazard rate curve."""

    def __init__(self, times: Sequence[float], hazards: Sequence[float],
                 recovery: float = 0.4):
        self.times = np.asarray(times, dtype=float)      # right edges of buckets
        self.hazards = np.asarray(hazards, dtype=float)  # hazard on (prev, t_i]
        self.recovery = float(recovery)
        if self.times.shape != self.hazards.shape:
            raise ValueError("times and hazards must have equal length")

    @classmethod
    def from_flat_spread(cls, spread: float, recovery: float = 0.4) -> "CreditCurve":
        """Standard credit-triangle approximation: lambda = s / (1 - R)."""
        lam = spread / (1.0 - recovery)
        return cls([50.0], [lam], recovery=recovery)

    def _cum_hazard(self, t) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, dtype=float))
        edges = np.concatenate([[0.0], self.times])
        out = np.zeros_like(t)
        for i, lam in enumerate(self.hazards):
            lo, hi = edges[i], edges[i + 1]
            out += lam * np.clip(t, lo, hi) - lam * lo * (t >= lo)
        # simpler & robust: integrate piecewise
        out = np.zeros_like(t)
        for i, lam in enumerate(self.hazards):
            lo, hi = edges[i], edges[i + 1]
            out += lam * np.clip(t - lo, 0.0, hi - lo)
        return out

    def survival(self, t) -> np.ndarray:
        """Q(tau > t)."""
        return np.exp(-self._cum_hazard(t))

    def default_prob(self, t1, t2) -> np.ndarray:
        """P(t1 < tau <= t2)."""
        return self.survival(t1) - self.survival(t2)


# --------------------------------------------------------------------------- #
# FX volatility term structure
# --------------------------------------------------------------------------- #
class FXVolCurve:
    """ATM implied volatility term structure for one pair.

    Built from pillar maturities and Black (lognormal) ATM implied vols,
    e.g. the Bloomberg 1W/1M/3M/6M/1Y/2Y ATM quotes. Internally the curve
    interpolates *total implied variance* w(T) = sigma_impl(T)^2 * T linearly
    between pillars (w(0) = 0), which keeps forward variances positive as
    long as the input quotes are calendar-arbitrage free; this is checked at
    construction. Beyond the last pillar the last interval's forward variance
    is extrapolated flat.

    The simulation only ever needs *forward variance* between two grid dates,
    ``step_variance(t1, t2) = w(t2) - w(t1)``, so any monotone total-variance
    curve plugs straight into the exact lognormal scheme.
    """

    def __init__(self, times: Sequence[float], vols: Sequence[float]):
        t = np.asarray(times, dtype=float)
        v = np.asarray(vols, dtype=float)
        if t.ndim != 1 or t.shape != v.shape or len(t) == 0:
            raise ValueError("times and vols must be 1-D and equal length")
        if np.any(np.diff(t) <= 0) or t[0] <= 0:
            raise ValueError("vol pillar times must be positive and increasing")
        w = v ** 2 * t
        if np.any(np.diff(np.concatenate([[0.0], w])) < 0):
            raise ValueError("total variance must be non-decreasing "
                             "(calendar arbitrage in ATM vol quotes)")
        self.times = np.concatenate([[0.0], t])
        self.w = np.concatenate([[0.0], w])
        # flat forward-variance extrapolation beyond the last pillar
        self._end_slope = ((self.w[-1] - self.w[-2])
                           / (self.times[-1] - self.times[-2]))

    @classmethod
    def flat(cls, vol: float) -> "FXVolCurve":
        return cls([50.0], [vol])

    def total_variance(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        w = np.interp(t, self.times, self.w)
        beyond = t > self.times[-1]
        if np.any(beyond):
            w = np.where(beyond,
                         self.w[-1] + self._end_slope * (t - self.times[-1]), w)
        return w

    def implied_vol(self, t) -> np.ndarray:
        """Black ATM implied vol to maturity t."""
        t = np.asarray(t, dtype=float)
        return np.sqrt(self.total_variance(t) / np.maximum(t, 1e-12))

    def step_variance(self, t1, t2) -> np.ndarray:
        """Forward variance w(t2) - w(t1) >= 0."""
        return self.total_variance(t2) - self.total_variance(t1)


# --------------------------------------------------------------------------- #
# FX pair + market container
# --------------------------------------------------------------------------- #
@dataclass
class FXPairData:
    """Market data for one FORDOM pair, e.g. 'EURUSD'.

    ``vol`` may be a scalar (flat lognormal vol, backward compatible) or an
    :class:`FXVolCurve` built from ATM pillar quotes.
    """
    pair: str            # e.g. "EURUSD"
    spot: float          # DOM per 1 FOR
    vol: object          # float or FXVolCurve
    foreign_ccy: str     # "EUR"

    def __post_init__(self):
        if isinstance(self.vol, FXVolCurve):
            self.vol_curve = self.vol
        else:
            self.vol_curve = FXVolCurve.flat(float(self.vol))

    @property
    def name(self) -> str:
        return self.pair


@dataclass
class MarketData:
    """Container for everything the engine needs.

    base_ccy      : domestic currency of all pairs and of all XVA numbers.
    curves        : {ccy: DiscountCurve}, must contain base_ccy and every
                    foreign currency referenced by fx_pairs.
    fx_pairs      : {pair_name: FXPairData}
    correlations  : {(pair_a, pair_b): rho} for the FX drivers (symmetric,
                    missing entries default to 0).
    cpty_credit   : counterparty credit curve (for CVA).
    own_credit    : own/bank credit curve (for DVA).
    funding_spread_borrow / _lend : flat funding spreads over the discount
                    (OIS) curve used for FCA / FBA.
    """
    base_ccy: str
    curves: Dict[str, DiscountCurve]
    fx_pairs: Dict[str, FXPairData]
    cpty_credit: CreditCurve
    own_credit: CreditCurve
    correlations: Dict[tuple, float] = field(default_factory=dict)
    funding_spread_borrow: float = 0.005
    funding_spread_lend: float = 0.005

    # ---- helpers ---------------------------------------------------------- #
    def base_curve(self) -> DiscountCurve:
        return self.curves[self.base_ccy]

    def foreign_curve(self, pair: str) -> DiscountCurve:
        return self.curves[self.fx_pairs[pair].foreign_ccy]

    def fx_forward(self, pair: str, T) -> np.ndarray:
        """F(0, T) via covered interest parity: F = S * DF_for / DF_dom."""
        p = self.fx_pairs[pair]
        return p.spot * self.foreign_curve(pair).df(T) / self.base_curve().df(T)

    def corr(self, a: str, b: str) -> float:
        if a == b:
            return 1.0
        return self.correlations.get((a, b), self.correlations.get((b, a), 0.0))

    def correlation_matrix(self, pairs: Sequence[str]) -> np.ndarray:
        n = len(pairs)
        m = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                m[i, j] = m[j, i] = self.corr(pairs[i], pairs[j])
        return m
