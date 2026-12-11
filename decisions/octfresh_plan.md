# Fresh-seed confirmation: recovered October price-guided agents (preregistered 21 Nov 2026)

## Why
The recovered October agents (octrec_recovery.md) reproduce October's 99.12% on October's own seeds 1300–1319. Those seeds
have now been used twice, so the claim needs one clean test on seeds never used before.

## Design (frozen)
- Brooklyn, queue p = 0.3, all 8 regimes, FRESH seeds 1900–1919 (n = 20; decisions/fresh_seed_check_octfresh.txt).
- Policies: `final_qA` (central), `psm_K3` (recovered October agents, configs/octrec/oct_test.json, unchanged), `reactive`.
- Runner experiments/run_oct.py via experiments/octfresh_driver.sh. One machine: Parth's Mac.

## Bars (the October Fix 1 bars, unchanged; experiments/analyze_fix1r.py)
- F1-1: coordinator calls ≤ 50% of steps.
- F1-2: profit vs central, lower 95% CI ≥ −1% of central mean.
- F1-3: lost riders vs central, upper 95% CI ≤ +3% of central mean.
- F1-4: profit vs reactive, lower 95% CI > 0.
All four must pass. Unit = seed (mean over 8 regimes), paired t-intervals. Whatever comes out is reported.

## Integrity
Hashed in decisions/octfresh_plan.sha256 before the first episode; the driver refuses to run on a mismatch.
