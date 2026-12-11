# Equal-distribution baseline on the Minimum-Viable seeds (preregistered 20 Nov 2026)

## Why
Abstract §4 says the planning agent beats rule-based baselines "reactive and equal-distribution" on 20 fresh seeds.
The rebuilt fresh-seed test (fix1r, seeds 1400–1419) ran reactive only. Equal-distribution (ED) was beaten only in
stage-1 screening (dev seeds 20–24, no rider queue). This run closes that gap.

## Design (frozen)
- Brooklyn, queue environment p = 0.3, 50 steps of 3 min, all 8 regimes. Runner `experiments/run_v8.py` via
  `experiments/ed_driver.sh` (= fix1r_driver.sh).
- Runner: `experiments/run_ed.py` = run_v8 plus one extra policy kind (`ed_fluid`); nothing else changes.
- Policies (`configs/ed/ed.json`):
  - `ed_fluid` (PRIMARY, the bars use it): RL4AMOD EqualDistribution with the vehicle total = sum(floor(acc_i)). This is
    exactly the fix `reactive_fluid` already uses, so both rule-based baselines are treated the same.
  - `ed` (verbatim RL4AMOD logic, reported for transparency): in the queue environment its integer rebalancing LP is
    infeasible on some steps, and on those steps it does not rebalance. Failures are counted.
  - `reactive` = reactive_fluid k = 3, identical to fix1r, re-run only as a reproducibility check.
- Seeds 1400–1419 (n = 20), the SAME seeds as the stored fix1r fresh run, so ED is paired with the stored `final_qA`
  episodes (demand depends only on seed and regime).
- Honest note: these seeds are not unseen for central/reactive (their results are published). ED has no parameters,
  so there is nothing to tune and no selection risk; ED's own results are unseen.

## Pre-run change (before any episode on seeds 1400–1419)
The first hashed version of this plan used verbatim `ed` only. A dev-seed smoke test (seed 20, surge, one episode)
showed its rebalancing LP infeasible on 10/50 steps (no rebalancing on those steps), against 0 for `reactive_fluid`.
Beating a baseline that silently skips 20% of its moves is not a fair test, so `ed_fluid` was added as the primary
baseline and the plan re-hashed. Only failure counts from the smoke episode were looked at for this decision.

## Statistics (frozen)
- `experiments/analyze_ed.py`. Unit = seed (mean over 8 regimes). Two-sided 95% paired t-intervals (n = 20).
- Surge-only comparison: unit = seed, n = 20.

## Pre-stated bars (pass/fail, never relaxed)
- ED-1: final_qA vs ed_fluid, 8 regimes: profit lower CI > 0.
- ED-2: final_qA vs ed_fluid, 8 regimes: lost-rider upper CI < 0.
- ED-3: final_qA vs ed_fluid, surge: profit lower CI > 0.
- Sanity: re-run reactive reproduces the stored reactive on all 160 episodes (max |diff| < 1e-6); conservation < 1e-6.
- Rebalancing-LP failures are counted and reported for every policy. final_qA vs verbatim `ed` is reported, no bar.

## Integrity
This file, the config, driver, analysis scripts, runner and ED policy code are SHA-256-hashed in
`decisions/ed_plan.sha256` before the first episode.
