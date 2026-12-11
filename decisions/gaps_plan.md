# Gap tests: long horizon (L) and multi-agent (M1). Written 2026-10-22 BEFORE any result of these tests
The final method = QueueAware-MPC + A ("final_qA": lbl, mixed level, prior 0.5, IPM). Queue env p=0.3, Brooklyn.
Configs: `configs/gaps_v5.json`. Runner: `experiments/run_v4.py`. Seeds were checked unused before the runs.

## L. Long horizon
- **Environment:** 12-hour operating day built by tiling the real 19:00-22:00 OD pattern 4 times at demand levels 0.7/1.0/0.85/1.15 (city nyc_brooklyn_long12h, tf=240 steps).
- **Shifts:** scenario "long_mixed" contains a surge, a collapse, a false spike and a drift in one run (see run_v4.multiplier).
- **Seeds:** fresh 940-949.
- **Policies:** final_qA, q2, cusum_smpc, reactive.
- **PASS (all required):**
  - L1: final_qA vs cusum_smpc: Δ abandonment < 0 (95% CI upper < 0) AND Δ profit ≥ −0.5%.
  - L2: final_qA vs reactive: Δ profit > 0 (CI lower > 0).
  - L3 (no long-run decay): over the four 3-hour blocks, final_qA's profit advantage over cusum_smpc in the last block ≥ 50% of the first block's (or is positive whenever the first block's is positive), and 0 solver failures.
- **Reported, no bar:** block-wise curves, detector alarms over the day, latency.

## M1. Decentralized zone agents distilled from final_qA
- **Agents:** one per zone, with the same weights shared by all zones.
- **Observations:** local only.
  - idle vehicles;
  - own backlog by origin;
  - own last-3-step arrivals vs the historical profile;
  - own CUSUM level and P(shift);
  - own inbound vehicles over the next 4 steps;
  - own profile demand over the next 4 steps;
  - time of day.
- **Communication:** 3 rounds of message passing along the 56 directed topology edges (physical neighbours) per step.
- **Action:**
  - serve own waiting riders greedily (local);
  - send idle vehicles to zones via a softmax over destinations within 3 hops plus "stay".
- **Training:** behaviour cloning of final_qA's first-step rebalancing on training seeds 1000-1199 (8 scenarios), plus DAgger (teacher relabels states the student visits), at most 2 rounds. Model selection uses dev seeds 20-24 only.
- **Test:** fresh seeds 950-969 x 8 scenarios. Student vs teacher final_qA, vs reactive (rule-based), and vs C_ma_K5 (the earlier stale-plan agents).
- **PASS (all required):**
  - M1a: student profit ≥ 97% of the teacher's (CI lower bound of Δ ≥ −3% of teacher profit);
  - M1b: student Δ abandonment vs teacher ≤ +10%;
  - M1c: student beats reactive on profit (CI lower > 0);
  - M1d: student p95 decision latency < 100 ms (vs ~3 s for the teacher);
  - 0 central optimisation calls at run time.
- **Reported:** messages per step, a per-scenario table, and the gap vs C_ma_K5.

**If M1 fails:** report honestly. The abstract keeps "coordinator + zone agents" framing and lists M1 as the midway goal with its measured gap.
