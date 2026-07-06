"""Demo: XVA on a small FX portfolio (spot, forwards, swap, NDF).

Two netting sets against the same counterparty:
  * NS_CSA    - covered by a two-way VM CSA (thresholds + MTA, 10d MPoR)
  * NS_UNCOLL - uncollateralised

Base currency: USD. Pairs are FORDOM vs USD (EURUSD, JPYUSD, BRLUSD).
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from xva_engine import (
    DiscountCurve, CreditCurve, FXPairData, FXVolCurve, MarketData,
    FXSpot, FXForward, FXSwap, NDF, portfolio_pairs,
    build_time_grid, simulate_fx_paths,
    CSA, compute_netting_set_exposures, compute_xva_all,
)

# --------------------------------------------------------------------------- #
# 1. Market data
# --------------------------------------------------------------------------- #
curves = {
    "USD": DiscountCurve([0.25, 1, 2, 5], [0.043, 0.041, 0.039, 0.038]),
    "EUR": DiscountCurve([0.25, 1, 2, 5], [0.024, 0.023, 0.023, 0.024]),
    "JPY": DiscountCurve([0.25, 1, 2, 5], [0.004, 0.006, 0.008, 0.010]),
    "BRL": DiscountCurve([0.25, 1, 2, 5], [0.105, 0.100, 0.098, 0.095]),
}

# ATM implied vol term structures (pillars in years: 1M, 3M, 6M, 1Y, 2Y),
# e.g. from Bloomberg <pair>V1M/V3M/... quotes
vol_pillars = [1/12, 0.25, 0.5, 1.0, 2.0]
fx_pairs = {
    "EURUSD": FXPairData("EURUSD", spot=1.0800, foreign_ccy="EUR",
                         vol=FXVolCurve(vol_pillars,
                                        [0.068, 0.072, 0.076, 0.080, 0.083])),
    "JPYUSD": FXPairData("JPYUSD", spot=0.00670, foreign_ccy="JPY",
                         vol=FXVolCurve(vol_pillars,
                                        [0.118, 0.112, 0.108, 0.105, 0.103])),
    "BRLUSD": FXPairData("BRLUSD", spot=0.1850, foreign_ccy="BRL",
                         vol=FXVolCurve(vol_pillars,
                                        [0.185, 0.172, 0.165, 0.160, 0.158])),
}

market = MarketData(
    base_ccy="USD",
    curves=curves,
    fx_pairs=fx_pairs,
    # historically estimated (see calibrate_from_history.py); replace with
    # the output from your own 5y Bloomberg spot export
    correlations={("EURUSD", "JPYUSD"): 0.454,
                  ("EURUSD", "BRLUSD"): 0.269,
                  ("JPYUSD", "BRLUSD"): 0.166},
    cpty_credit=CreditCurve.from_flat_spread(0.0150, recovery=0.40),  # 150 bp
    own_credit=CreditCurve.from_flat_spread(0.0080, recovery=0.40),   # 80 bp
    funding_spread_borrow=0.0050,
    funding_spread_lend=0.0030,
)

# --------------------------------------------------------------------------- #
# 2. Portfolio
# --------------------------------------------------------------------------- #
trades = [
    # --- collateralised netting set ---------------------------------------- #
    FXSpot("SPOT-1", "NS_CSA", "EURUSD", notional_foreign=25e6, strike=1.0800),
    FXForward("FWD-1", "NS_CSA", "EURUSD", notional_foreign=50e6,
              strike=1.0950, maturity=1.0),
    FXForward("FWD-2", "NS_CSA", "JPYUSD", notional_foreign=-3.0e9,
              strike=0.00695, maturity=1.5),
    FXSwap("SWP-1", "NS_CSA", "EURUSD", notional_foreign=30e6,
           near_strike=1.0805, far_strike=1.0980,
           near_date=0.25, far_date=2.0),
    # --- uncollateralised netting set --------------------------------------- #
    NDF("NDF-1", "NS_UNCOLL", "BRLUSD", notional_foreign=100e6,
        strike=0.1800, fixing=0.5),
    FXForward("FWD-3", "NS_UNCOLL", "EURUSD", notional_foreign=20e6,
              strike=1.1000, maturity=2.0),
]

csa_terms = {
    "NS_CSA": CSA(threshold_cpty=1e6, threshold_own=1e6,
                  mta=250e3, mpor=10 / 365),
    # NS_UNCOLL: no entry -> uncollateralised
}

# --------------------------------------------------------------------------- #
# 3. Simulate, compute exposures and XVA
# --------------------------------------------------------------------------- #
pairs = portfolio_pairs(trades)
grid = build_time_grid(trades, horizon_step=1 / 52)
paths = simulate_fx_paths(market, pairs, grid, n_paths=50_000, seed=7)

exposures = compute_netting_set_exposures(market, trades, paths, grid,
                                          csa_by_netting_set=csa_terms,
                                          pfe_quantile=0.95)
results = compute_xva_all(market, exposures)

print(f"\nGrid: {len(grid)} dates to {grid[-1]:.2f}y | 50,000 paths | pairs: {pairs}\n")
header = f"{'Netting set':<12}{'CVA':>12}{'DVA':>12}{'FCA':>12}{'FBA':>12}{'FVA':>12}{'Total':>12}"
print(header)
print("-" * len(header))
tot = np.zeros(6)
for ns, r in results.items():
    row = [r.cva, r.dva, r.fca, r.fba, r.fva, r.total]
    tot += row
    print(f"{ns:<12}" + "".join(f"{x:>12,.0f}" for x in row))
print("-" * len(header))
print(f"{'TOTAL':<12}" + "".join(f"{x:>12,.0f}" for x in tot))
print("\n(all figures in USD; Total = CVA - DVA + FVA, a charge against MTM)")

# --------------------------------------------------------------------------- #
# 4. Plot exposure profiles
# --------------------------------------------------------------------------- #
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)
for ax, (ns, ex) in zip(axes, exposures.items()):
    ax.plot(ex.time_grid, ex.epe / 1e6, label="EPE", lw=1.8)
    ax.plot(ex.time_grid, ex.ene / 1e6, label="ENE", lw=1.8)
    ax.plot(ex.time_grid, ex.pfe / 1e6, label=f"PFE {ex.pfe_q:.0%}",
            lw=1.2, ls="--")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_title(f"{ns} ({'CSA' if ns in csa_terms else 'uncollateralised'})")
    ax.set_xlabel("time (years)")
    ax.set_ylabel("exposure (USD mm)")
    ax.legend()
    ax.grid(alpha=0.3)
fig.suptitle("Collateralised exposure profiles")
fig.tight_layout()
fig.savefig("exposure_profiles.png", dpi=140)
print("\nSaved plot: exposure_profiles.png")
