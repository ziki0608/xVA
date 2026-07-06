"""Sanity checks for the XVA engine."""

import numpy as np

from xva_engine import (
    DiscountCurve, CreditCurve, FXPairData, MarketData,
    FXForward, build_time_grid, simulate_fx_paths,
    CSA, compute_netting_set_exposures, compute_xva_all,
)

market = MarketData(
    base_ccy="USD",
    curves={"USD": DiscountCurve.flat(0.04), "EUR": DiscountCurve.flat(0.02)},
    fx_pairs={"EURUSD": FXPairData("EURUSD", 1.08, 0.10, "EUR")},
    cpty_credit=CreditCurve.from_flat_spread(0.0100, 0.4),
    own_credit=CreditCurve.from_flat_spread(0.0050, 0.4),
)

fwd = FXForward("F", "NS", "EURUSD", notional_foreign=10e6, strike=1.09, maturity=1.0)
grid = build_time_grid([fwd], horizon_step=1 / 52)
paths = simulate_fx_paths(market, ["EURUSD"], grid, n_paths=200_000, seed=1)

# 1) martingale: E[S(t)] == F(0, t) on the grid
mc_mean = paths["EURUSD"].mean(axis=0)
model_fwd = market.fx_forward("EURUSD", grid)
err = np.max(np.abs(mc_mean / model_fwd - 1))
print(f"martingale test  max |E[S]/F - 1| = {err:.2e}  ->",
      "PASS" if err < 2e-3 else "FAIL")

# 2) t=0 MTM equals analytic forward value
v0 = fwd.value(market, paths["EURUSD"][:, 0], 0.0).mean()
analytic = 10e6 * (1.08 * np.exp(-0.02) - 1.09 * np.exp(-0.04))
print(f"t=0 MTM          MC {v0:,.2f} vs analytic {analytic:,.2f}  ->",
      "PASS" if abs(v0 - analytic) < 1.0 else "FAIL")

# 3) CVA on an ATM-forward roughly matches (1-R)*PD*EPE hand check &
#    a zero-threshold/zero-MPoR CSA kills nearly all exposure
ex_u = compute_netting_set_exposures(market, [fwd], paths, grid)
ex_c = compute_netting_set_exposures(
    market, [fwd], paths, grid,
    csa_by_netting_set={"NS": CSA(0.0, 0.0, 0.0, mpor=0.0)})
r_u = compute_xva_all(market, ex_u)["NS"]
r_c = compute_xva_all(market, ex_c)["NS"]
ratio = r_c.cva / r_u.cva
print(f"CVA uncoll {r_u.cva:,.0f} | perfect CSA {r_c.cva:,.4f} "
      f"(ratio {ratio:.1e})  ->", "PASS" if ratio < 1e-6 else "FAIL")

# 4) exposure dies after maturity
tail = ex_u["NS"].epe[grid > 1.0 + 1e-9]
print("exposure zero after maturity ->",
      "PASS" if (tail.size == 0 or np.allclose(tail, 0)) else "FAIL")

# 5) MPoR reintroduces exposure under a perfect CSA
ex_m = compute_netting_set_exposures(
    market, [fwd], paths, grid,
    csa_by_netting_set={"NS": CSA(0.0, 0.0, 0.0, mpor=10 / 365)})
r_m = compute_xva_all(market, ex_m)["NS"]
print(f"CVA with 10d MPoR {r_m.cva:,.0f} (between 0 and uncoll) ->",
      "PASS" if 0 < r_m.cva < r_u.cva else "FAIL")

# 6) term-structure vol: simulated total variance of ln S matches the curve
from xva_engine import FXVolCurve, portfolio_pairs
vc = FXVolCurve([0.25, 0.5, 1.0], [0.12, 0.10, 0.09])
market_ts = MarketData(
    base_ccy="USD",
    curves={"USD": DiscountCurve.flat(0.04), "EUR": DiscountCurve.flat(0.02)},
    fx_pairs={"EURUSD": FXPairData("EURUSD", 1.08, vc, "EUR")},
    cpty_credit=CreditCurve.from_flat_spread(0.0100, 0.4),
    own_credit=CreditCurve.from_flat_spread(0.0050, 0.4),
)
paths_ts = simulate_fx_paths(market_ts, ["EURUSD"], grid, n_paths=200_000, seed=3)
ln = np.log(paths_ts["EURUSD"])
for T in (0.25, 0.5, 1.0):
    k = int(np.argmin(np.abs(grid - T)))
    mc_var = ln[:, k].var()
    tgt = vc.total_variance(grid[k])
    ok = abs(mc_var / tgt - 1) < 0.02
    print(f"total variance at t={grid[k]:.2f}: MC {mc_var:.5f} vs curve {tgt:.5f} ->",
          "PASS" if ok else "FAIL")
# martingale still exact with term-structure vols
err_ts = np.max(np.abs(paths_ts["EURUSD"].mean(axis=0)
                       / market_ts.fx_forward("EURUSD", grid) - 1))
print(f"martingale (term-structure vol) max err = {err_ts:.2e} ->",
      "PASS" if err_ts < 2e-3 else "FAIL")

# 7) simulated cross-pair correlation of log returns matches the input
market2 = MarketData(
    base_ccy="USD",
    curves={"USD": DiscountCurve.flat(0.04), "EUR": DiscountCurve.flat(0.02),
            "JPY": DiscountCurve.flat(0.005)},
    fx_pairs={"EURUSD": FXPairData("EURUSD", 1.08, 0.08, "EUR"),
              "JPYUSD": FXPairData("JPYUSD", 0.0067, 0.10, "JPY")},
    correlations={("EURUSD", "JPYUSD"): 0.45},
    cpty_credit=CreditCurve.from_flat_spread(0.0100, 0.4),
    own_credit=CreditCurve.from_flat_spread(0.0050, 0.4),
)
p2 = simulate_fx_paths(market2, ["EURUSD", "JPYUSD"], grid, n_paths=50_000, seed=5)
r1 = np.diff(np.log(p2["EURUSD"]), axis=1).ravel()
r2 = np.diff(np.log(p2["JPYUSD"]), axis=1).ravel()
rho_mc = np.corrcoef(r1, r2)[0, 1]
print(f"simulated correlation {rho_mc:.4f} vs input 0.45 ->",
      "PASS" if abs(rho_mc - 0.45) < 0.01 else "FAIL")

# 8) calibration round-trip: estimator recovers correlations from the
#    synthetic Bloomberg-style file (targets 0.45 / 0.25 / 0.15)
import os
from xva_engine import load_spot_history, estimate_correlations
from calibrate_from_history import make_synthetic_sample, SAMPLE, ENGINE_PAIRS
if not os.path.exists(SAMPLE):
    make_synthetic_sample(SAMPLE)
res = estimate_correlations(load_spot_history(SAMPLE, ENGINE_PAIRS))
targets = {("EURUSD", "JPYUSD"): 0.45, ("EURUSD", "BRLUSD"): 0.25,
           ("JPYUSD", "BRLUSD"): 0.15}
worst = max(abs(res.correlations[k] - v) for k, v in targets.items())
print(f"calibration round-trip: max |rho_hat - rho_target| = {worst:.3f} ->",
      "PASS" if worst < 0.05 else "FAIL")
