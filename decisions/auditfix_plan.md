# Audit fixes: two abstract statements tested on fresh seeds (preregistered 24 Nov 2026)

## Why
Nirdesh's audit (24 Nov) and the point-by-point abstract check found two statements weaker than written
(submission/abstract_clarifications.md, items 1–2):
- A. §4 "Most of this gain is look-ahead MPC itself": on 5 dev seeds, plain look-ahead (the strong baseline) lost MORE
  riders than the reactive rule in a Brooklyn surge (+4.7% to +9.1%, 5/5 seeds) and in shock+drift (+7% to +20%).
- B. §6 "stale service, not stale repositioning, causes most multi-agent loss": the direct October diagnostic was lost.
  It is recovered (policies/policies_diag.py, October DiagMA verbatim from the chat on the rebuilt coordinator) and its
  dev-seed check (seeds 20–24, cloud x86, raw_results/auditdev/) reproduces October EXACTLY: pax_fresh 99.4% / +3.5%,
  reb_fresh 98.7% / +13.7%, stale 98.16% / +17.6% (October: 99.4 / +3.5, 98.7 / +13.7, 98.2 / +17.6).

## Design (frozen)
- Brooklyn, queue p = 0.3, all 8 regimes, FRESH seeds 2100–2119 (n = 20; decisions/fresh_seed_check_auditfix.txt).
- Policies (configs/auditfix/auditfix.json): reactive, q_cusum_smpc (strong baseline), final_qA (central),
  stale_K5 (coordinator every 5 steps, greedy service + stale plan), diag_pax_fresh_K5, diag_reb_fresh_K5 (diagnostics,
  LP solved every step; not deployable). All specs copied from frozen configs; nothing tuned.
- Runner experiments/run_audit.py (run_v8 + kind "dma") via experiments/auditfix_driver.sh. One machine: Parth's Mac.

## Analysis (frozen): experiments/analyze_auditfix.py. Unit = seed; 95% paired t-intervals; ratio CIs by seed bootstrap.
Part A
- A1 (primary): surge, lost riders, q_cusum_smpc − reactive: CONFIRMED (look-ahead alone loses more riders) if lower CI > 0;
  REFUTED if upper CI < 0; else INCONCLUSIVE. A2: same for shock_drift.
- Reported: share of final_qA's gain over reactive already delivered by plain look-ahead, all 8 regimes and surge only,
  for profit and lost riders. "Most of the gain" holds for a metric only if the share's bootstrap lower CI > 50%.
Part B (all 8 regimes, vs central)
- B (primary): lost riders, diag_pax_fresh − diag_reb_fresh. Claim CONFIRMED if its upper CI < 0 AND pax_fresh closes
  > 50% of the stale-vs-central lost-rider gap (bootstrap lower CI) AND reb_fresh closes < 50% (upper CI).
  REFUTED if the difference's lower CI > 0. Otherwise NOT CONFIRMED.
Whatever comes out is reported in submission/abstract_clarifications.md and used as is in the midway report.

## Integrity
Hashed in decisions/auditfix_plan.sha256; committed and pushed to GitHub BEFORE the run; driver checks hashes on start.
