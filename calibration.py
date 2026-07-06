"""Historical calibration of FX correlations (and realized vols) from spot
time series, e.g. a 5-year daily Bloomberg export.

Expected input file (CSV or Excel)
----------------------------------
One date column (first column or named 'date', any parseable format) and one
column per pair with the price history, headers being Bloomberg-style pair
codes, e.g.::

    date,EURUSD,USDJPY,USDBRL
    2021-07-01,1.1852,111.11,5.0134
    ...

Columns quoted the opposite way round from the engine's FORDOM-vs-base
convention (``USDJPY`` vs the engine's ``JPYUSD``) are detected by name
reversal and inverted automatically -- inverting a price series flips the
sign of its log returns, so getting this right matters for correlations.

Estimators
----------
* Pearson correlation of daily (or weekly) log returns over the full sample.
* Optional EWMA (RiskMetrics-style) correlation with a chosen half-life,
  which weights recent co-movement more heavily.

Realized vols (annualised) are returned alongside as a sanity check against
the implied ATM quotes used in :class:`~xva_engine.market.FXVolCurve`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


TRADING_DAYS = 252


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_spot_history(path: str,
                      engine_pairs: List[str]) -> pd.DataFrame:
    """Load a spot-history file and return a DataFrame with one column per
    *engine* pair (FORDOM vs base), inverting Bloomberg columns as needed.

    engine_pairs : the pair names the engine uses, e.g.
                   ["EURUSD", "JPYUSD", "BRLUSD"].
    """
    if path.lower().endswith((".xlsx", ".xls")):
        raw = pd.read_excel(path)
    else:
        raw = pd.read_csv(path)

    # date index: use a column literally named date/Date, else the first column
    date_col = next((c for c in raw.columns if str(c).strip().lower() == "date"),
                    raw.columns[0])
    raw[date_col] = pd.to_datetime(raw[date_col])
    raw = raw.set_index(date_col).sort_index()

    cols = {str(c).strip().upper().replace(" CURNCY", ""): c for c in raw.columns}
    out = {}
    for pair in engine_pairs:
        p = pair.upper()
        rev = p[3:6] + p[0:3]                     # e.g. JPYUSD -> USDJPY
        if p in cols:
            out[pair] = raw[cols[p]].astype(float)
        elif rev in cols:
            out[pair] = 1.0 / raw[cols[rev]].astype(float)   # invert quote
        else:
            raise KeyError(f"no column found for pair {pair} "
                           f"(looked for '{p}' or '{rev}'); "
                           f"available: {list(cols)}")
    df = pd.DataFrame(out).dropna(how="any")
    if len(df) < 60:
        raise ValueError(f"only {len(df)} overlapping observations; "
                         "need a longer common history")
    return df


# --------------------------------------------------------------------------- #
# Estimation
# --------------------------------------------------------------------------- #
@dataclass
class CalibrationResult:
    correlations: Dict[Tuple[str, str], float]   # ready for MarketData
    corr_matrix: pd.DataFrame
    realized_vols: pd.Series                     # annualised
    n_obs: int
    frequency: str
    method: str

    def summary(self) -> str:
        lines = [f"correlation estimate: {self.method}, "
                 f"{self.n_obs} {self.frequency} returns",
                 "", self.corr_matrix.round(3).to_string(), "",
                 "annualised realized vols:",
                 self.realized_vols.mul(100).round(2).astype(str).add("%")
                 .to_string(), "",
                 "paste into MarketData(correlations=...):",
                 "{" + ", ".join(f"({a!r}, {b!r}): {v:.3f}"
                                 for (a, b), v in self.correlations.items())
                 + "}"]
        return "\n".join(lines)


def estimate_correlations(spots: pd.DataFrame,
                          frequency: str = "daily",
                          method: str = "pearson",
                          ewma_halflife_days: float = 126.0
                          ) -> CalibrationResult:
    """Estimate the FX driver correlation matrix from a spot history.

    frequency : 'daily' or 'weekly'. Weekly returns are more robust to
                asynchronous closes (relevant for EM pairs snapped in
                different time zones) at the cost of fewer observations.
    method    : 'pearson' (equal-weight, full sample) or 'ewma'
                (exponentially weighted, RiskMetrics-style).
    """
    px = spots.resample("W-WED").last().dropna() if frequency == "weekly" else spots
    rets = np.log(px).diff().dropna()
    ann = TRADING_DAYS if frequency == "daily" else 52

    if method == "pearson":
        corr = rets.corr()
        vols = rets.std(ddof=1) * np.sqrt(ann)
    elif method == "ewma":
        lam_hl = ewma_halflife_days if frequency == "daily" else ewma_halflife_days / 5
        w = 0.5 ** (np.arange(len(rets))[::-1] / lam_hl)
        w /= w.sum()
        x = rets.values - np.average(rets.values, axis=0, weights=w)
        cov = (x * w[:, None]).T @ x
        d = np.sqrt(np.diag(cov))
        corr = pd.DataFrame(cov / np.outer(d, d),
                            index=rets.columns, columns=rets.columns)
        vols = pd.Series(d * np.sqrt(ann * len(rets) / (1 / (w ** 2).sum())),
                         index=rets.columns)
        # effective-sample-size vol scaling above is approximate; report
        # equal-weight vol alongside intuition-friendly numbers instead:
        vols = rets.std(ddof=1) * np.sqrt(ann)
    else:
        raise ValueError("method must be 'pearson' or 'ewma'")

    # ensure the matrix is usable by the engine (PSD within tolerance)
    eig = np.linalg.eigvalsh(corr.values)
    if eig.min() < -1e-10:
        raise ValueError("estimated correlation matrix is not PSD; "
                         "check for data errors")

    pairs = list(spots.columns)
    corr_dict = {(pairs[i], pairs[j]): float(corr.iloc[i, j])
                 for i in range(len(pairs)) for j in range(i + 1, len(pairs))}
    return CalibrationResult(correlations=corr_dict, corr_matrix=corr,
                             realized_vols=vols, n_obs=len(rets),
                             frequency=frequency, method=method)
