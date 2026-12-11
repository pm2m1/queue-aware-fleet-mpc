# Deadline-style patience: rebuild plan (preregistered 20 Nov 2026)

## Why
The original deadline-patience test (late Oct) was lost with the old workspace. The submitted abstract quotes:
"Deadline-style patience: lost riders −20% to −22%, profit +0.9% to +1.3%."

This run rebuilds it on seeds never used before. Whatever comes out is reported as is; the abstract numbers are not targets.

## Environment change (experiments/run_v9.py)
`--queue-deadline D`: an unserved rider leaves for sure once their age reaches D−1 steps, and never before.
- A rider waits at most (D−1)×3 min.
- Hazard by age: h(a) = 1 if a ≥ D−1, else 0.
- The geometric rate is not used for abandonment when D > 0.

Verified before this plan was hashed (surge, seed 1500, both policies):
- D = 0 reproduces stored run_v8 p = 0.3 episodes exactly (max difference 0.0).
- D = 1 reproduces stored p = 1.0 episodes exactly (max difference 0.0).
- D = 3: conservation error 2e-13, p95 wait = 6 min, as designed.

## Design (frozen)
- City: Brooklyn, 8 regimes. Policies: `final_qA` vs `q_cusum_smpc` (configs/patience/sweep.json).
- The planner still assumes geometric patience with p_plan = 0.3 (mean 10 min). A hard deadline is a misspecified
  patience SHAPE.
- Deadlines D ∈ {2, 3, 4, 5}, i.e. max wait 3, 6, 9, 12 min. They bracket the planner's 10-min mean.
  Run order: 3, 5, 2, 4.
- Seeds: 1600–1609. The fresh-seed check is in decisions/fresh_seed_check_deadline.txt.
- Driver: experiments/deadline_driver.sh. Analysis: experiments/analyze_deadline.py, identical statistics to
  analyze_patience.py.

## Statistics (frozen)
- Unit = seed (mean over the 8 regimes). Two-sided 95% paired t-intervals (n = 10).
- Relative numbers are divided by the baseline mean.

## Pre-stated checks (pass/fail, never relaxed)
- DL-1, at every D: lost-rider upper CI < 0.
- DL-2, at every D: profit lower CI ≥ −1%.
- Sanity: max |queue conservation error| < 1e-6.
