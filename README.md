# FX XVA Engine (Python)

A compact Monte Carlo XVA engine for FX **spots, forwards, FX swaps and NDFs**, computing **CVA, DVA and FVA (FCA/FBA)** with **netting sets and variation-margin CSA** support.

## Quick start

```bash
pip install numpy matplotlib
python demo.py     # sample portfolio, XVA table + exposure plot
python tests.py    # validation checks (martingale, analytic recon, CSA)
```

Minimal usage:

```python
from xva_engine import *

market = MarketData(
    base_ccy="USD",
    curves={"USD": DiscountCurve.flat(0.04), "EUR": DiscountCurve.flat(0.02)},
    fx_pairs={"EURUSD": FXPairData("EURUSD", spot=1.08, vol=0.09, foreign_ccy="EUR")},
    cpty_credit=CreditCurve.from_flat_spread(0.0150, recovery=0.4),
    own_credit=CreditCurve.from_flat_spread(0.0080, recovery=0.4),
    funding_spread_borrow=0.005, funding_spread_lend=0.003,
)
trades = [FXForward("F1", "NS1", "EURUSD", notional_foreign=50e6, strike=1.095, maturity=1.0)]

grid  = build_time_grid(trades, horizon_step=1/52)
paths = simulate_fx_paths(market, portfolio_pairs(trades), grid, n_paths=50_000)
expo  = compute_netting_set_exposures(market, trades, paths, grid,
            csa_by_netting_set={"NS1": CSA(threshold_cpty=1e6, threshold_own=1e6,
                                           mta=250e3, mpor=10/365)})
print(compute_xva_all(market, expo)["NS1"])
```

## Model

**Market simulation.** Each FORDOM spot follows GBM under the domestic (base-currency) risk-neutral measure with deterministic rates, so paths are generated exactly on the grid as `S(t) = F(0,t)·exp(−½σ²t + σW(t))`, where `F(0,t) = S₀·DF_for(t)/DF_dom(t)` (covered interest parity). Multiple pairs are simulated with a user-supplied correlation matrix (Cholesky), with antithetic variates.

**Valuation** (base currency, per path, at each grid date):

| Product | Value at t |
|---|---|
| Forward | `N·(S(t)·DF_for(t,T) − K·DF_dom(t,T))`, zero after T |
| Spot | Same formula with T = settlement (default T+2) |
| FX swap | Sum of two offsetting forwards (near + far leg) |
| NDF | Cash-settled: `N·DF_dom(t,T_set)·(F(t,T_fix) − K)`; payoff locked at fixing |

**Netting & collateral.** Trade values are summed per netting set. If a `CSA` is attached, a path-wise variation-margin balance is tracked with two-way **thresholds**, an **MTA** dead-band, and an **MPoR** lag (collateral at *t* reflects the portfolio value at *t − MPoR*). Collateralised exposure is `E(t) = max(V(t) − C(t), 0)`.

**XVA** (unilateral integrals over the grid, trapezoidal, on discounted post-collateral exposures):

- `CVA = (1−R_c) Σ EE*·ΔPD_cpty` (optionally weighted by own survival — first-to-default)
- `DVA = (1−R_b) Σ ENE*·ΔPD_own` (weighted by counterparty survival)
- `FCA = Σ s_borrow·EE*·Q_own·Q_cpty·Δt`, `FBA = Σ s_lend·ENE*·Q_own·Q_cpty·Δt`
- Reported `total = CVA − DVA + FCA − FBA` (a charge against risk-free MTM)

## Conventions

- All pairs are quoted FORDOM against the base currency (`EURUSD` = USD per EUR; use `JPYUSD`, `BRLUSD`, …). Notional signs: `+` = bank buys the foreign currency.
- Times are year fractions; amounts (thresholds, MTA, XVA) are in the base currency.
- Credit curves are piecewise-constant hazards; `from_flat_spread` uses λ ≈ s/(1−R).

## File map

```
xva_engine/market.py       curves, credit curves, FX vol term structures, market container
xva_engine/instruments.py  FXSpot, FXForward, FXSwap, NDF (pathwise valuation)
xva_engine/simulation.py   time grid + correlated GBM path generation
xva_engine/exposure.py     netting, CSA/VM collateral, EPE/ENE/PFE profiles
xva_engine/xva.py          CVA / DVA / FCA / FBA
xva_engine/calibration.py  historical correlation / realized-vol estimation
demo.py                    worked example (2 netting sets, plot)
calibrate_from_history.py  correlation calibration workflow (Bloomberg export)
tests.py                   validation suite
```

## Calibrating correlations from history

```bash
python calibrate_from_history.py my_bloomberg_export.csv
```

Expects a date column plus one price column per pair (either quote direction;
`USDJPY` is auto-inverted to the engine's `JPYUSD`). Prints the correlation
matrix (Pearson full-sample and EWMA), annualised realized vols, and a
`correlations={...}` dict ready to paste into `MarketData`. Vol term
structures are supplied via `FXVolCurve(pillars, atm_vols)` per pair.

## Limitations / next steps

- Deterministic rates: no rates–FX hybrid, so exposure on long-dated forwards ignores rates volatility (understates it); a Hull-White extension would slot into `simulation.py`.
- ATM vol term structure only (no smile — a local-vol extension would be needed), flat funding spreads, independent (deterministic) credit — no wrong-way risk.
- VM only: no initial margin, hence no MVA; KVA not included.
- NDF fixing between grid dates uses the nearest grid spot as the fixing proxy.
- This is a pricing/analytics prototype, not validated production software.
