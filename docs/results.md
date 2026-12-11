# Results

Every number here is read from a file in [`statistics/`](../statistics), named in the last column. Each test ran on
seeds never used during development; ranges are given so that the seed sets can be checked for overlap.
Percentages are relative to the reference controller's mean; brackets are confidence intervals over seeds.

"Ours" means one of two closely related controllers:
- **queue-aware planner**: the stochastic MPC with the rider-queue model (`q_qmpc_wc4`), used in the 50-seed main test;
- **full system**: the same planner plus the shift-confidence weight (`final_qA` in `configs/fix1r/fresh.json`), used in every later test.

## 1. Main test: Brooklyn, 50 seeds

Queue-aware planner vs the strong baseline (same detector and planner, no queue model). Seeds 600–649 × 8 regimes,
800 episodes, 0 solver failures. Co-primary endpoints with 97.5% intervals (Bonferroni).

| Endpoint | Result | Pass bar | |
|---|---|---|---|
| Riders lost | **−16.5%** [−16.8, −16.1] | ≤ −5% and upper bound < 0 | pass |
| Profit | **+0.30%**, +$372 per episode [+311, +433] | lower bound ≥ −0.5% | pass |
| Mean wait | −0.058 min [−0.061, −0.055] | descriptive | |
| Share of requests served | +2.4 points | descriptive | |
| Worst-zone service | +6.4 points | descriptive | |

Source: `confirm_results.json`, `confirm_primary.csv`.

**Secondary tests** (Holm-corrected):

| Test | Result | |
|---|---|---|
| S1 vs a service-weighted planner (bonus per served rider, no queue) | +$819 per episode [781, 857], −23 riders per episode [−25, −21], Holm p = 2.1e-25 | pass |
| S2 riders much less patient (`p = 0.6`), planner still assumes 0.3 | riders lost −14.3%, profit −0.34% (10 seeds) | pass |
| S3 Shenzhen, frozen solver settings, seeds 700–709 | LP timed out on 91% of steps; riders lost +275% | **fail** |
| S3b Shenzhen, HiGHS interior point, seeds 710–719 | riders lost −9.5% [−10.0, −8.9], profit +1.26% | pass |
| S4 FairDebt (fairness credits for under-served zones) | worst-zone service +1.38 points [1.08, 1.68]; bar was +2.0 | **fail** |

Source: `confirm_results.json`, `s3b_results.json`.

## 2. Full system

| Test | Seeds | Riders lost | Profit | Source |
|---|---|---:|---:|---|
| Brooklyn vs strong baseline (`p = 0.3`) | 1500–1509 | −16.9% [−17.8, −15.9] | +0.45% [0.37, 0.54] | `patience_sweep.json` |
| Shenzhen vs strong baseline | 1700–1719 | −8.6% [−9.3, −7.8] | +1.32% [1.26, 1.38] | `shenzhen.json` |
| Brooklyn vs reactive rule | 1400–1419 | −20.5% | +19.0%, +$19,999 per episode [18,821, 21,177] | `fix1r_fresh.json` |
| Shenzhen vs reactive rule | 1700–1719 | −41.6% | +14.8% | `shenzhen.json` |
| Brooklyn vs equal distribution | 1400–1419 | −43.4% [−44.0, −42.8] | +22.3% [21.9, 22.7] | `ed.json` |
| Brooklyn, 12-hour day vs strong baseline | 940–949 | −15.7% | +0.33% | `gaps_long.json` |

## 3. By regime

Mean over seeds within each regime. Source: `by_regime.csv` (from `experiments/summarize_by_regime.py`).

| Regime | Brooklyn vs strong (50 seeds) | Shenzhen vs strong (20) | Brooklyn vs reactive (20) | Shenzhen vs reactive (20) |
|---|---|---|---|---|
| No shift | −20.8% lost, −0.01% profit | −3.2%, +1.36% | −50.7%, +17.2% | −60.2%, +18.0% |
| Sudden surge | −19.0%, +1.34% | −9.3%, +0.90% | −11.4%, +22.0% | −30.7%, +10.9% |
| Demand collapse | −21.9%, +0.23% | +0.2%, +1.40% | −51.7%, +36.9% | −62.6%, +21.6% |
| Slow drift | −17.9%, +0.59% | −9.2%, +1.53% | −25.8%, +17.8% | −49.4%, +13.3% |
| Shock + drift | −20.6%, +0.06% | −12.6%, +1.59% | −9.7%, +16.9% | −37.3%, +12.0% |
| False spike | −14.6%, −0.67% | −1.7%, +1.20% | −33.9%, +16.4% | −42.8%, +16.7% |
| Wrong forecast | −14.6%, −0.50% | −5.0%, +1.31% | −44.4%, +15.9% | −57.2%, +17.0% |
| Citywide rise | −11.3%, +1.03% | −9.8%, +1.31% | −13.2%, +16.0% | −39.5%, +11.9% |

The Brooklyn "vs strong" column is the queue-aware planner from the main test; the other three are the full system.

## 4. Where the gain comes from

Seeds 2100–2119, Brooklyn. Source: `auditfix.json`.

| Question | Answer |
|---|---|
| Does look-ahead alone (strong baseline) beat the reactive rule on riders? | No. In a sudden surge it loses 10.1% **more** riders [8.9, 11.3] while earning 19.7% more [19.1, 20.3]; in shock + drift, 14.1% more riders lost, 16.4% more profit. |
| Share of our gain over reactive explained by look-ahead | 98% of the profit gain, 17% [12, 21] of the riders-lost gain. The queue model supplies the rest. |
| Between coordinator calls, what goes stale? | Re-solving only who gets served closes 80% [78, 82] of the riders-lost gap to central planning; re-solving only where empty cars go closes 22% [20, 24]. |

## 5. Decentralised modes: the price of autonomy

All against the central full system on the same seeds.

| Mode | City | Seeds | Coordinator calls | Profit vs central | Riders lost vs central | Source |
|---|---|---|---:|---:|---:|---|
| Price-guided agents | Brooklyn | 1900–1919 | 34% | **99.10%** [99.05, 99.15] | +2.3% [1.8, 2.8] | `octfresh.json` |
| Price-guided agents | Shenzhen | 2000–2019 | 34% | 98.18% [98.13, 98.23] | −7.7% [−8.9, −6.5] | `szpso.json` |
| Price-guided agents, rebuilt variant | Brooklyn | 1400–1419 | 34% | 98.72% [98.63, 98.81] | +2.2% | `fix1r_fresh.json` |
| Event-triggered agents | Brooklyn | 1800–1819 | 59.7% | 99.06% | +2.1% | `trigger.json` |
| Learned zone agents | Brooklyn | 950–969 | none | 97.75% | +23.4% | `gaps_m1.json` |

**Alarm vs timer** (`trigger.json`). Event-triggered calls were compared with a timer that calls at the same average
rate (58%): riders lost −4.8% [−5.7, −4.0]. In the six regimes with a shift, −7.5% riders and +0.69% profit; in the two
quiet regimes (no shift, false spike) the alarms are rare, the agents call the coordinator only about 22% of the time,
and they lose 19.8% more riders and 1.62% profit.

**Learned agents** (`gaps_m1.json`): 274 messages per step between neighbouring zones, p95 decision time 2 ms.

## 6. Robustness

**Rider patience** (`patience_sweep.json`, seeds 1500–1509). The planner always assumes `p = 0.3`; the environment's
real `p` varies.

| Real `p` per step | Mean patience | Riders lost | Profit |
|---:|---:|---:|---:|
| 0.05 | 60 min | −21.1% | +1.26% |
| 0.30 | 10 min | −16.9% | +0.45% |
| 0.45 | 6.7 min | −15.7% | +0.09% |
| 0.80 | 3.75 min | −13.8% | −0.47% |
| 1.00 | 3 min (nobody waits) | −13.0% | −0.70% |

**Fixed deadlines** instead of random abandonment (`deadline.json`, seeds 1600–1609): riders lost −18.7% (3-minute
deadline), −20.4% (6), −21.6% (9), −22.5% (12); profit +0.59% to +1.52%.

## 7. Decision time

Mean per 3-minute step, Brooklyn, measured on one laptop CPU over 7,840 steps each (`decision_times.json`):

| Controller | Mean | p95 (all steps) |
|---|---:|---:|
| Central full system | 550 ms | 741 ms |
| Event-triggered agents | 329 ms | 728 ms |
| Timer-triggered agents | 384 ms | 773 ms |

Shenzhen's larger LP takes a few seconds per step (p95 about 4.7 s in a smoke test), still far inside the
180-second step.

## What did not pass

Seven pre-specified checks failed. They are reported as they came out.

| Check | Bar | Result | Source |
|---|---|---|---|
| S3 Shenzhen, frozen solver | riders lost < 0, profit ≥ −0.5% | LP timed out on 91% of steps; riders lost +275%, profit −12.7%. Fixed in S3b with a different solver method. | `confirm_results.json` |
| S4 FairDebt | worst-zone service ≥ +2.0 points | +1.38 points [1.08, 1.68] | `confirm_results.json` |
| Price-guided agents, rebuilt variant (Brooklyn) | profit lower bound ≥ 99% of central | 98.72% [98.63, 98.81] | `fix1r_fresh.json` |
| Price-guided agents, Shenzhen | profit lower bound ≥ 99% of central | 98.18% (riders lost −7.7%) | `szpso.json`, `shenzhen.json` |
| Event-triggered vs timer, profit | profit lower bound > 0 | +0.13% [−0.01, +0.28] | `trigger.json` |
| Learned zone agents, riders | riders lost ≤ +10% vs central | +23.4% | `gaps_m1.json` |
| 12-hour day, no decay over the day | last 3-hour block keeps at least half of the first block's profit advantage | first block +$1,360, last block −$824 | `gaps_long.json` |
