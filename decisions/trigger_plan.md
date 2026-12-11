# Trigger test: does calling the coordinator AT A DETECTED SHIFT beat calling it on a timer? (preregistered 21 Nov 2026)

## Why
The event-triggered hybrid (zone agents serve locally and follow the last fleet plan; the coordinator re-plans when a
zone's shift detector alarms, or after 5 steps at the latest) keeps 99.2% of central profit with ~60% coordinator calls
(stored, `statistics/gaps_m1.json`). That does not show the TRIGGER matters: a timer calling at the same rate might do
as well. A judge can ask exactly this. This test answers it, whatever the answer is.

## Design (frozen)
- Brooklyn, queue environment p = 0.3, 50 steps of 3 min, all 8 regimes. Fresh seeds 1800–1819 (n = 20),
  `decisions/fresh_seed_check_trigger.txt`.
- Runner: `experiments/run_trigger.py` = run_v8 + one extra policy kind `ma_timer`. Driver: `experiments/trigger_driver.sh`.
- Policies:
  - `ma_event` = the stored event-triggered hybrid, spec copied verbatim from `configs/m1_test.json` (`C_ma_K5`);
  - `ma_timer` = `policies/policies_trigger.py::TimerMA`: identical code (same detectors, same plan, same local service,
    same plan-following), except the coordinator is called at evenly spaced steps with rate r and never on alarms.
    `tests/test_timer_equivalence.py` shows TimerMA(r = 1/5) reproduces MultiAgent(K = 5, no events) bit for bit;
  - `final_qA` = central planner (every step), reference only.
- Call budget matched by a frozen rule (phase 2 cannot be tuned): r = mean coordinator calls per step of `ma_event` over
  all 160 phase-1 episodes, rounded to 3 decimals (`experiments/trigger_make_timer.py`).
- Phase 1: `final_qA`, `ma_event`. Phase 2: `ma_timer`. Same seeds, so all three are paired.
- Machine: ONE machine for all three policies (planned: Parth's Apple Silicon Mac). Recorded in
  `raw_results/trigger/machine.txt`. Results are not mixed with episodes from any other machine.

## Statistics (frozen)
`experiments/analyze_trigger.py`. Unit = seed (mean over the 8 regimes). Two-sided 95% paired t-intervals, n = 20.

## Pre-stated bars (never relaxed)
- TR-1: event vs timer, lost riders: upper CI < 0 (event loses fewer riders).
- TR-2: event vs timer, profit: lower CI > 0 (event earns more).
- TR-3: no significant harm: NOT (lost-rider lower CI > 0) and NOT (profit upper CI < 0).
- Verdict "TRIGGER EARNS ITS PLACE" = (TR-1 or TR-2) and TR-3.
  "TIMER IS BETTER" = significant harm and neither TR-1 nor TR-2. Otherwise "NO CLEAR DIFFERENCE / MIXED".
- Sanity: call budgets within 0.02 per step (one call per episode); conservation < 1e-6; 160 episodes per policy.
- Reported without bars: shift regimes (surge, collapse, drift, shock_drift, correlated, wrong_forecast) vs quiet
  regimes (stationary, false_spike); per regime; both hybrids vs central; solver failures.

## Expectation stated in advance
The event version spends its budget where shifts are (stored: ~74% calls in shift regimes, ~20% in quiet ones); the
timer spends ~60% everywhere. So the event version should win in shift regimes and may lose in quiet ones. The overall
sign is not known. Whatever comes out is reported, and the pitch follows the result: if the verdict is not
"TRIGGER EARNS ITS PLACE", the finals pitch drops the claim that the trigger timing matters.

## Pipeline dry run (before freezing)
Full driver run on DEV seeds 20–21, 2 regimes (stationary, surge), in a scratch copy, to check the code end to end
(all scripts ran; budget check, conservation and analysis worked). Those dev outcomes were seen; nothing in the design or
the bars above was changed after seeing them. Dev seeds are never mixed with the fresh seeds.

## Integrity
This file and every file it relies on are SHA-256-hashed in `decisions/trigger_plan.sha256` before the first fresh
episode. The driver refuses to run if any hash does not match.
