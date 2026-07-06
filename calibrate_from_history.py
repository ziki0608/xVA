"""Calibrate FX correlations from a historical spot file and print inputs
ready to paste into the engine.

Usage:
    python calibrate_from_history.py                # uses the synthetic sample
    python calibrate_from_history.py my_export.csv  # your Bloomberg export

Expected file format (CSV or Excel): a date column plus one price column per
pair, headers as Bloomberg pair codes (either quote direction works --
'USDJPY' is inverted automatically to the engine's 'JPYUSD'):

    date,EURUSD,USDJPY,USDBRL
    2021-07-05,1.1865,110.97,5.2011
    ...

NOTE: data/spot_history_sample.csv is SYNTHETIC (generated below with target
correlations 0.45 / 0.25 / 0.15) so the workflow is runnable end-to-end.
Replace it with your real 5y export -- the code path is identical.
"""

import os
import sys

import numpy as np
import pandas as pd

from xva_engine import load_spot_history, estimate_correlations

ENGINE_PAIRS = ["EURUSD", "JPYUSD", "BRLUSD"]
SAMPLE = os.path.join("data", "spot_history_sample.csv")


def make_synthetic_sample(path: str, years: int = 5, seed: int = 11) -> None:
    """Bloomberg-style synthetic file: EURUSD, USDJPY, USDBRL daily closes."""
    rng = np.random.default_rng(seed)
    n = years * 252
    dates = pd.bdate_range(end="2026-07-01", periods=n)
    # target driver correlations (in ENGINE pair conventions) and daily vols
    target = np.array([[1.00, 0.45, 0.25],
                       [0.45, 1.00, 0.15],
                       [0.25, 0.15, 1.00]])
    vols = np.array([0.078, 0.102, 0.155]) / np.sqrt(252)
    rets = rng.multivariate_normal(np.zeros(3), target, size=n) * vols
    s0 = np.array([1.0800, 0.00670, 0.1850])          # engine-convention spots
    px = s0 * np.exp(np.cumsum(rets, axis=0))
    df = pd.DataFrame({"date": dates,
                       "EURUSD": px[:, 0],
                       "USDJPY": 1.0 / px[:, 1],      # quoted the Bloomberg way
                       "USDBRL": 1.0 / px[:, 2]})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6f")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else SAMPLE
    if path == SAMPLE and not os.path.exists(SAMPLE):
        make_synthetic_sample(SAMPLE)
        print(f"(no file given -- generated synthetic sample at {SAMPLE})\n")

    spots = load_spot_history(path, ENGINE_PAIRS)
    print(f"loaded {len(spots)} rows, {spots.index[0].date()} .. "
          f"{spots.index[-1].date()}\n")

    res = estimate_correlations(spots, frequency="daily", method="pearson")
    print(res.summary())

    print("\nfor comparison, EWMA (126d half-life):")
    print(estimate_correlations(spots, method="ewma").corr_matrix.round(3))
