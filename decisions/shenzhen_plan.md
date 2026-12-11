# Shenzhen: price-guided agents + full-system re-run (preregistered 20 Nov 2026)

## Why
The submitted abstract promises two Shenzhen milestones:
- 20 Nov: price-guided agents on Shenzhen;
- 1 Dec: Shenzhen re-run on the full system.

One run covers both. Four policies are run on the same episodes, so both comparisons are paired.
Whatever comes out is reported as is.

## What is already known about Shenzhen (not confirmatory)
- S3 (frozen simplex solver, seeds 700–709) FAILED: the queue LP timed out at 91% of steps.
- S3b (HiGHS interior point, 60 s limit, seeds 710–719) PASSED: lost riders −9.5%, profit +1.3%.
- `policies/mpc_lp_queue_v3.py` (used by `final_qA` and `psm_K3`) defaults to the S3b solver: highs-ipm, 60 s.
- Smoke test (dev seed 20, surge, one episode per policy; `raw_results/shenzhen_smoke/`): 4 episodes, 277 s on one core while 2 other jobs ran; 0 solver failures for every policy; decision latency p95 4.7 s (final_qA), 4.4 s (psm_K3), 0.33 s (q_cusum_smpc), well under the 180 s step; psm_K3 calls 17/50 = 34%; conservation error ≤ 3e-12. Outcome numbers from this one dev episode were seen and play no role in the test.

## Design (frozen)
- City: `shenzhen_downtown_west` (17 zones). Queue environment p = 0.3. 50 steps of 3 min. All 8 regimes.
- Runner: `experiments/run_v8.py` via `experiments/shenzhen_driver.sh` (= fix1r_driver.sh + `--city`).
- Policies (`configs/shenzhen/sz.json`, copied verbatim from the frozen Brooklyn configs):
  - `final_qA`: central planner, every step (the full system);
  - `psm_K3`: price-guided zone agents, coordinator every 3rd step, kmode = order (identical to Fix1-R);
  - `reactive`: reactive_fluid k = 3;
  - `q_cusum_smpc`: strong baseline, stochastic MPC with no rider queue model.
- No parameter is re-tuned for Shenzhen.
- Seeds: 1700–1719, n = 20, the same n as Fix1-R in Brooklyn (fresh; check in `decisions/fresh_seed_check_shenzhen.txt`).

- Run in chunks of ≤ 3 regimes (each < 2 h). Order: stationary surge collapse | drift shock_drift false_spike | wrong_forecast correlated.
- Solver failures (`solver_failures` in the meta files) are counted and reported for every policy.

## Statistics (frozen)
- Unit = seed (mean over the 8 regimes). Two-sided 95% paired t-intervals.
- Analysis: `experiments/analyze_shenzhen.py` = `analyze_fix1r.py` unchanged (Part A) + the
  `analyze_patience.py` statistics for final_qA vs q_cusum_smpc (Part B).

## Pre-stated bars (pass/fail, never relaxed)
Part A, price-guided agents (same bars as Fix1-R in Brooklyn):
- SZ-1: psm_K3 coordinator calls ≤ 50% of steps.
- SZ-2: psm_K3 profit vs central, lower CI ≥ −1% of central mean profit.
- SZ-3: psm_K3 lost riders vs central, upper CI ≤ +3% of central mean.
- SZ-4: psm_K3 profit vs reactive, lower CI > 0.

Part B, full system (same bar as S3/S3b):
- SZ-5: final_qA vs q_cusum_smpc, lost-rider upper CI < 0 AND profit lower CI ≥ −0.5% of baseline mean.

Sanity: max |queue conservation error| < 1e-6.

## Expectation stated in advance
Brooklyn gave SZ-2 a FAIL (lower CI −1.37%). Shenzhen may also fail SZ-2. It is reported either way.

## Integrity
This file, the config, the driver, the analysis scripts, the runner and the policy/LP code are SHA-256-hashed in
`decisions/shenzhen_plan.sha256` before the first fresh episode. Any later change is logged in logs/CHANGELOG.txt.
