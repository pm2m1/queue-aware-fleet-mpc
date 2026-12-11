# S3b preregistration: Shenzhen re-confirmation with solver fix (written 2026-10-20, BEFORE any seed 710-719 run)

## Why
The frozen S3 failed. QueueAware-MPC's queue LP hit the 10 s HiGHS time limit at 91% of Shenzhen steps and fell back to greedy matching without rebalancing.

## Post-hoc exploratory evidence (already seen; NOT confirmatory)
On seeds 700-701 with highs-ipm and a 60 s limit, profit was +1.3% (16/16 episodes better) and abandonment −9.1% (14/16).

## Fix (implementation only; the model, LP, config and all parameters are unchanged)
- HiGHS method: interior point (highs-ipm). Time limit: 60 s.
- Applies to the queue LP only. Reference q_cusum_smpc is unchanged.
- Runner: `experiments/run_confirm_s3b.py`.

## Test
- Policies: q_qmpc_wc4 vs q_cusum_smpc.
- Shenzhen downtown-west, queue env p=0.3.
- FRESH seeds 710-719 (never used) x 8 scenarios. Unit = seed; 95% CIs.

## PASS (same criteria as the frozen S3)
- Δ abandonment < 0, AND
- Δ profit ≥ −0.5% of the reference,
- with 0 solver failures for the candidate.

## Decision consequence (fixed now)
- **S3b PASS:** the decision becomes "A, with a disclosed implementation fix". The Brooklyn primary used simplex; the LP optimum value is solver-independent, so the method change is reported, not re-tested.
- **S3b FAIL:** the decision stays B (Brooklyn-only result).
