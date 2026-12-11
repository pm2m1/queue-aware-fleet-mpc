# Patience sweep and full-system replication: rebuild plan (preregistered 20 Nov 2026)

## Why
The original patience sweep and the full-system replication (late Oct) were lost with the old workspace.
The submitted abstract quotes them:
- full-system replication: lost riders −16.3% (CI −17.3 to −15.4), profit +0.32%;
- patience sweep: lost-rider cut 13–21%, profit +1.06% to −0.47%, −0.72% if riders never wait.

This run rebuilds both on seeds never used before. Whatever comes out is reported as is. The abstract numbers are
NOT targets.

## Design (frozen)
- City: Brooklyn, 14 zones, 50 control steps of 3 min. Queue environment with FIFO cohorts, AMAX = 40.
- Policies (configs/patience/sweep.json):
  - `final_qA` (ours);
  - `q_cusum_smpc` (strong baseline, stochastic MPC with no rider queue model).
- The planner always assumes p_plan = 0.3. Any other true p is a deliberately wrong patience model.
- True abandonment rate p per step, run in this order:
  - 0.3 (mean patience 10 min; this point IS the full-system replication);
  - 1.0 (riders never wait);
  - 0.05 (60 min);
  - 0.8 (3.75 min);
  - 0.45 (6.7 min).
- Regimes, all 8: stationary, surge, collapse, drift, shock_drift, false_spike, wrong_forecast, correlated.
- Seeds: 1500–1509 (10 seeds). The fresh-seed check is in decisions/fresh_seed_check_patience.txt.
- Driver: experiments/patience_driver.sh. Analysis: experiments/analyze_patience.py.

## Statistics (frozen)
- Unit = seed (mean over the 8 regimes). Two-sided 95% paired t-intervals (n = 10).
- Relative numbers are divided by the baseline mean.
- Metrics:
  - lost riders = q_abandoned;
  - profit = revenue − passenger cost − rebalancing cost.
- No multiple-comparison correction: this is a descriptive sweep, not a new headline test.

## Pre-stated checks (judged and reported as pass/fail, never relaxed)
- P-1, at p = 0.3: lost-rider upper CI < 0 AND profit lower CI > −1%. This is the replication.
- P-2, at p ∈ {0.05, 0.45, 0.8}: lost-rider upper CI < 0. The gain survives a wrong patience model.
- P-3, at p = 1.0: profit lower CI ≥ −2%. This bounds the cost of planning for waiting riders who never wait.
- Sanity: max |queue conservation error| < 1e-6 in every episode.

## Integrity
- This file, the config, the driver and the analysis script are SHA-256-hashed in decisions/patience_plan.sha256
  before the first episode.
- Any later change is logged in logs/CHANGELOG.txt with a reason.
