# Statistics

Computed results. Each file is written by one script from `raw_results/` (see [reproducing](../docs/reproduce.md)).
The tables in [docs/results.md](../docs/results.md) are read from these files.

| File | Test | Written by |
|---|---|---|
| `confirm_results.json`, `confirm_primary.csv`, `confirm_by_scenario.csv` | main 50-seed Brooklyn test and secondaries S1–S4 | `experiments/analyze_confirm.py` |
| `s3b_results.json` | Shenzhen re-run with the interior-point solver | `experiments/analyze_s3b.py` |
| `shenzhen.json` | full system and price-guided agents, Shenzhen | `experiments/analyze_shenzhen.py` |
| `fix1r_fresh.json` | price-guided agents (rebuilt variant) and reactive rule, Brooklyn | `experiments/analyze_fix1r.py` |
| `octfresh.json` | price-guided agents, Brooklyn | `experiments/analyze_octfresh.py` |
| `szpso.json` | price-guided agents, Shenzhen | `experiments/analyze_szpso.py` |
| `trigger.json` | event-triggered vs timer-triggered agents | `experiments/analyze_trigger.py` |
| `decision_times.json` | decision time per step | `experiments/decision_times.py` |
| `auditfix.json` | look-ahead vs queue model; stale service vs stale repositioning | `experiments/analyze_auditfix.py` |
| `ed.json` | equal distribution baseline | `experiments/analyze_ed.py` |
| `patience_sweep.json` | rider patience from 3 to 60 minutes | `experiments/analyze_patience.py` |
| `deadline.json` | fixed-deadline patience | `experiments/analyze_deadline.py` |
| `gaps_long.json`, `gaps_m1.json` | 12-hour day; learned zone agents | `experiments/analyze_gaps.py` |
| `by_regime.csv` | per-regime means used by the README figures | `experiments/summarize_by_regime.py` |

Controller names used inside the files: `final_qA` full system, `q_qmpc_wc4` queue-aware planner (main test),
`q_cusum_smpc` strong baseline, `reactive` reactive rule, `ed_fluid` equal distribution, `psm_K3` price-guided agents,
`ma_event` event-triggered agents, `ma_timer` timer-triggered agents, `zone_agents` learned zone agents.
