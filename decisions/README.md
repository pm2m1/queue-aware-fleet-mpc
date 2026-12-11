# Experiment plans

Each reported test has a plan written **before** it was run: hypothesis, controllers, seeds, regimes, analysis and the
pass bars. A `.sha256` file next to it records the hashes of the plan, the configs and the code it depends on at the
moment the plan was frozen. A `fresh_seed_check_*.txt` file shows that the test's seeds appear in no earlier result.

| Plan | Test | Result file |
|---|---|---|
| `preregistration_stage4.md`, `thresholds_frozen.md` | main 50-seed Brooklyn test (co-primary endpoints, secondaries S1–S4) | `statistics/confirm_results.json` |
| `preregistration_s3b.md` | Shenzhen re-run with the interior-point solver | `statistics/s3b_results.json` |
| `fix1r_plan.md` | price-guided agents (rebuilt variant) vs central and reactive, Brooklyn | `statistics/fix1r_fresh.json` |
| `octfresh_plan.md` | price-guided agents vs central, Brooklyn | `statistics/octfresh.json` |
| `szpso_plan.md` | price-guided agents vs central, Shenzhen | `statistics/szpso.json` |
| `shenzhen_plan.md` | full system and price-guided agents, Shenzhen | `statistics/shenzhen.json` |
| `trigger_plan.md` | event-triggered vs timer-triggered calls | `statistics/trigger.json` |
| `auditfix_plan.md` | where the gain comes from: look-ahead vs queue model, stale service vs stale repositioning | `statistics/auditfix.json` |
| `ed_plan.md` | full system vs equal distribution | `statistics/ed.json` |
| `patience_plan.md` | rider patience sweep | `statistics/patience_sweep.json` |
| `deadline_plan.md` | fixed-deadline patience | `statistics/deadline.json` |
| `gaps_plan.md` | 12-hour day and learned zone agents | `statistics/gaps_long.json`, `statistics/gaps_m1.json` |

The plans are kept exactly as written, including notes on what changed between tests; editing them would break the
hash records. To check the records, see [reproducing](../docs/reproduce.md#determinism-and-integrity).
