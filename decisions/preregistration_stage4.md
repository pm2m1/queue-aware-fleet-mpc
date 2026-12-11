# Stage-3 freeze and Stage-4 preregistration (written 2026-10-20 BEFORE any fresh-seed run)
Frozen code = the SHA-256 values in decisions/preregistration_stage4.sha256.
Seeds 20-24 (dev), 30-39 (validation) and 300-349 (earlier project) are history. All seeds below are fresh: never run with any policy.

## Selection (by the hashed Stage-2 rules)
- Idea 7: candidate = q_qmpc_wc4, the lowest abandonment among configs with mean profit ≥ q_cusum_smpc. Validation: −17.1% abandonment, +$283 [−27, 593].
- Idea 1 (lexi eps0.02): frontier gain +0.63pp < 2pp. FAILED validation, so not confirmed.
- Idea 5 (fairdebt_l60 vs sw7.5): worst-zone +1.66pp [1.16, 2.16] < 2pp. FAILED validation. Re-run on fresh seeds as a clearly-labelled SECONDARY for transparency only. It cannot change the decision.

## PRIMARY confirmatory comparison (one)
- Contrast: q_qmpc_wc4 vs q_cusum_smpc in the queue environment p=0.3.
- Setting: Brooklyn, fresh seeds 600-649 (50) x 8 scenarios. configs/confirm_queue.json.
- Unit: seed. Per-seed value = mean over the 8 scenarios. Paired t-intervals.
- Co-primary endpoints, both required (intersection-union). Each is reported at 97.5% two-sided (Bonferroni, at least as conservative as Holm, m=2):
  - P1 abandonment: relative change = mean(Δ abandoned)/mean(ref abandoned). PASS if the point estimate ≤ −5% AND the upper CI bound < 0.
  - P2 profit non-inferiority: PASS if the lower CI bound of Δ profit ≥ −0.5% x mean ref profit.
- Integrity gates: 0 solver failures, vehicle conservation < 1e-6, passenger conservation < 1e-6.
- Category F also requires (frozen thresholds) the same direction under robustness: S2 below.

## SECONDARY (reported with Holm across S1-S4; none can rescue a failed primary)
- S1 dominance vs the service-weighted baseline: q_qmpc_wc4 vs q_sw10 on the same primary runs. Claim "dominates" only if Δ profit > 0 AND Δ abandonment < 0, both CIs excluding 0.
- S2 robustness: queue env p=0.6, Brooklyn fresh seeds 650-659 x 8 scenarios. q_qmpc_wc4 (p_plan 0.3 = mis-specified) and q_qmpc_wc4_pplan06 vs q_cusum_smpc. Required direction: Δ abandonment < 0 and Δ profit ≥ −0.5%.
- S3 second city: Shenzhen downtown-west queue env p=0.3, fresh seeds 700-709 x 8 scenarios. Required: the same sign as the primary on both endpoints.
- S4 FairDebt: base env (no queue), Brooklyn fresh seeds 600-649 x 8 scenarios, fairdebt_l60 vs sw7.5. Worst-zone ≥ +2pp AND max deprivation ≤ −2pp AND profit ≥ −1%.
- Latency: isolated serial benchmark (raw_results/latency). Reported, not a pass/fail criterion for F.

## Decision rule (fixed now)
- Choose P7 with idea 7 only if the PRIMARY passes AND S2 and S3 hold in direction.
- If the primary passes but S2 or S3 fails, report it as environment-specific: decision B/C as defined in the brief.
- If the primary fails, no innovation survived, so the recommendation reverts to the earlier P3 SWITCH.
