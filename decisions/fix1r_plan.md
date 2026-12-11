# Plan Fix1-R: rebuilt price-guided zone agents, fresh-seed confirmation. Frozen before any fresh result. 2026-11-19.

## Why this exists
The 23-27 Oct code and raw data for Fix 1 (price-guided zone agents; fix1_results: 34% calls, 99.1% profit, +2.0% lost riders
on seeds 1300-1319) were lost when the work container was reset. Only the write-ups survive. This plan re-implements the same
design from its written specification and tests it again on seeds never used before. Whatever it gives is what we report;
the old numbers are not reused.

## What was rebuilt (code hashed below)
- `policies/mpc_lp_queue_v3.py`: the frozen queue LP v2, plus LP duals (vehicle value V per zone and plan step, waiting-rider
  value per OD and plan step). `tests/test_lp_queue_v3_duals.py`: identical to v2 when used; duals match +1 finite differences
  (exact on most checks; small gaps at degenerate vertices, as expected for LP subgradients).
- `policies/policies_v8.py` `PriceServeMA` ("psm"): final method (QueueAware-MPC + A, mode mean) as a hierarchy. Coordinator
  every K = 3 steps; between calls each zone serves its own riders by the LP's marginal trip value
  fare − β·dt + V(dest, k+dt) − V(own, k) − (1−p)·Wq(own→dest, k). Written spec (`kmode=plan`): serve while positive.
  Primary after the dev screen below (`kmode=order`): serve riders in decreasing trip value until cars run out. Then each
  zone repositions by its plan row scaled to its remaining idle cars. No zone-to-zone messages.
- One implementation difference from the lost version: the waiting-rider price is per OD pair (the LP's own dual), where the
  write-up describes a per-zone table. It is still local: zone i reads only its own rows.

## Dev screen (seeds 20-24 x 8 regimes) and the one design change it caused
Dev results vs central (unit = seed, n = 5; `statistics/fix1r_dev.json`, `raw_results/fix1r/dev*`):

| Variant (all: coordinator every 3rd step, 34% calls) | Profit | Lost riders |
|---|---|---|
| Written spec: serve only while trip value > 0 (`kmode=plan`) | −4.15% [−4.46, −3.83] | +23.3% |
| Same, without the waiting-rider price | −4.08% | +38.6% |
| Stale plan, highest fare first (`stale_K3`) | −1.51% [−1.65, −1.36] | +13.8% (matches the lost write-up: 98.5%, +13.8%) |
| **Rank by trip value, serve every rider the zone can (`kmode=order`)** | **−1.24% [−1.41, −1.08]** | **+1.7% [+0.4, +2.9]** |

Variants also screened on seeds 20-21 only: prices from the call step for all offsets (98.2%, +5.8%); plan service first,
then prices (98.5%, +5.3%).

- The written spec, rebuilt faithfully, does NOT reproduce the lost result. A diagnostic shows why: at the call step the price
  rule matches the LP's own service (L1 gap 0.12 vs greedy 0.49), but one and two steps later the stale prices make zones
  refuse riders the fresh LP would serve (171 vs 192 riders per step), worst in the collapse regime.
- Change (decided on dev seeds, before any fresh result): zones use the prices to decide WHICH riders to serve first, and
  serve every rider they have cars for. This is the primary policy `psm_K3` below.
- On dev it misses the profit bar (lower CI −1.41% < −1%). It is tested anyway with the original bars; no bar is relaxed.

## Fresh test
- Seeds 1400-1419 x 8 regimes (n = 20 seeds). Checked unused: no stored result CSV contains them; 1300-1349 were used by the
  lost runs and are avoided.
- Queue environment p = 0.3, Brooklyn, `experiments/run_v8.py` via `experiments/fix1r_driver.sh`.
- Policies (`configs/fix1r/fresh.json`): `final_qA` (central, every step), `psm_K3` (primary; `kmode=order`), `reactive` (rule-based),
  `stale_K3` (secondary: same call schedule, stale plan + highest-fare-first service; no bar).
- Unit = seed (mean over regimes). Two-sided 95% paired t-intervals. Analysis: `experiments/analyze_fix1r.py`.

## Pass bars (all four must pass)
| Bar | Condition |
|---|---|
| F1-1 | psm_K3 coordinator calls ≤ 50% of steps |
| F1-2 | psm_K3 profit vs central: lower CI ≥ −1% of central mean profit |
| F1-3 | psm_K3 lost riders vs central: **upper** CI ≤ +3% of central mean (stricter than the original, which used the mean) |
| F1-4 | psm_K3 profit vs reactive: lower CI > 0 |

## Reported without bars
Means per policy; stale_K3 vs central (the price of a stale plan at the same call rate); results by regime.
