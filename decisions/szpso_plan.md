# Shenzhen test of the recovered October price-guided agents (preregistered 24 Nov 2026)

## Why
The 99.1% price-guided result (recovered October agents, kind `pso`) is confirmed in Brooklyn only. The Shenzhen price-guided
number (97.8%, SZ-2 FAIL, shenzhen_results.md) used the rebuilt agents (`psm`), a different implementation. The audit of
24 Nov asks which agent is the method; it is `pso` (matches the abstract formula), so it must be tested on Shenzhen too.

## Design (frozen)
- City shenzhen_downtown_west (17 zones, 1,819 vehicles), queue p = 0.3, all 8 regimes, FRESH seeds 2000–2019 (n = 20;
  decisions/fresh_seed_check_szpso.txt).
- Policies (configs/shenzhen/sz_pso.json): `final_qA` (central, identical to configs/shenzhen/sz.json), `psm_K3` = recovered
  October agents (spec identical to configs/octrec/oct_test.json, nothing re-tuned for Shenzhen), `reactive`.
- Runner experiments/run_oct.py --city shenzhen_downtown_west via experiments/szpso_driver.sh. One machine: Parth's Mac.
- Smoke test: one dev episode (seed 20, surge; pso + reactive) ran without error; its outcome is not used.

## Bars (the same four as Brooklyn Fix 1 and Shenzhen SZ-1..SZ-4; experiments/analyze_fix1r.py unchanged)
- calls ≤ 50% of steps; profit vs central lower 95% CI ≥ −1%; lost riders vs central upper 95% CI ≤ +3%; profit vs reactive lower CI > 0.
Unit = seed (mean over 8 regimes), paired t-intervals. All four must pass. Reported whatever comes out.

## Expectation stated in advance
Unknown. The rebuilt agents lost 2.25% profit on Shenzhen; the recovered ones may do better or not. Shenzhen demand is spread
over 16 of 17 zones (Brooklyn: 4 zones carry 96%), which makes local serving decisions matter more.

## Integrity
Hashed in decisions/szpso_plan.sha256, then committed and pushed to GitHub BEFORE the run (independent timestamp);
the driver refuses to run on a hash mismatch.
