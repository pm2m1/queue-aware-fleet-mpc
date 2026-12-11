# Method

Notation: zones `i, j = 1..n`, decision steps `t` of 3 minutes, 49 steps per episode. `λ_ij(t)` is the historical
demand profile from the city data, `D_ij(t)` the requests that actually arrive, `price_ij(t)` the fare, `dt_ij(t)` and
`rt_ij(t)` the trip and repositioning travel times in steps, `β` the operating cost per car-step.

## 1. Environment

**Demand regimes.** Real demand is `D_ij(t) ~ Poisson(m_i(t) · λ_ij(t))`, where the multiplier `m_i(t)` encodes the
regime. The demand stream depends only on the seed (`numpy.random.default_rng(10000 + seed)`), so every controller
faces the same requests.

| Regime | What changes (from minute 45 unless noted) |
|---|---|
| No shift | nothing; the forecast is right |
| Sudden surge | two busy zones jump to 3× and stay there |
| Demand collapse | the busiest zone drops to a quarter |
| Slow drift | demand in two busy zones climbs steadily from minute 15 toward 3× |
| Shock + drift | one zone jumps to 3× while another starts climbing |
| False spike | two zones spike to 4× for 6 minutes only |
| Wrong forecast | the operator's profile predicts a 3× surge that never comes |
| Citywide rise | the four busiest zones rise together to 1.8× |

**Rider queue.** Riders who are not served wait in a FIFO queue per origin and destination. After each step every
remaining rider gives up with probability `p` (default 0.3, so mean patience is 10 minutes); anyone still waiting after
40 steps is dropped. Served riders are taken oldest first. A rider who gives up is a **lost rider**.

**Profit** per step is fares of served trips minus `β` times trip and repositioning car-steps.

## 2. Zone agents: detecting a shift

Each zone sees its own request count `y_i(t)` and expected count `λ_i(t) = Σ_j λ_ij(t)`.

**Poisson CUSUM.** Two one-sided log-likelihood-ratio statistics test for a level of 1.5× (up) or 0.67× (down):

```
S⁺ ← max(0, S⁺ + y · ln 1.5  − 0.5  · λ)
S⁻ ← max(0, S⁻ + y · ln 0.67 + 0.33 · λ)
alarm when S⁺ > h or S⁻ > h,   h = 5
```

On an alarm the estimator restarts at the estimated change point and the zone's level becomes the Gamma-Poisson
posterior mean `θ = (a₀ + Σy) / (b₀ + Σλ)` over the steps since that point (`a₀ = b₀ = 4`).

**Confidence that the shift is real.** An alarm can be false (the false-spike regime is built to trigger them). After
an alarm the zone keeps two hypotheses, the new level `θ_new` and the old level `θ_old`, and tracks the log-odds

```
ℓ ← ℓ + y · ln(θ_new λ / θ_old λ) − (θ_new λ − θ_old λ),     ℓ₀ = ln(0.5 / 0.5) = 0
w = 1 / (1 + e^(−ℓ))
```

clipped to ±6, at which point the question is settled. If it settles as a false alarm the old level is restored.
The zone reports the forecast multiplier `w · θ_new + (1 − w) · θ_old`.

## 3. Coordinator: queue-aware stochastic MPC

**Scenarios.** Five demand paths over the next `H = 20` steps (60 minutes): for each scenario a zone factor
`θ_i · LogNormal(−σ²/2, σ)` with `σ = 0.1`, then Poisson draws around `θ_i · λ_ij(t+τ)`. The current step uses the
requests actually observed, including the backlog.

**Variables** for each scenario `s` and plan step `τ`: trips served `x_sτij`, empty cars moved `y_sτij`, cars available
`a_sτi` and riders waiting `q_sτij`. The first step (`τ = 0`) is shared by all scenarios, because it is the only step
that is actually executed.

**Linear program**

```
maximise   Σ_s w_s Σ_τ [ Σ_ij (price_ij − β dt_ij) x_sτij − Σ_ij β rt_ij y_sτij ]  −  c_wait Σ_s w_s Σ_τ Σ_ij q_sτij

subject to
  cars        Σ_j x_sτij + Σ_j y_sτij ≤ a_sτi
  balance     a_s,τ+1,i = a_sτi − Σ_j (x_sτij + y_sτij) + (trips and moves arriving in i at τ+1) + (committed arrivals)
  service     x_s0ij ≤ D_0ij                    (today: requests plus the current backlog)
              x_sτij ≤ D_sτij + q_sτij          (τ ≥ 1)
  backlog     q_s,τ+1,ij = (1 − p) · (q_sτij + D_sτij − x_sτij)
  all variables ≥ 0
```

with `w_s = 1/5`, `p = 0.3` and `c_wait = $4` per rider-step of waiting. Without the backlog rows and the waiting
cost this is the strong baseline's LP: the same detector, the same scenarios and horizon, but unserved riders vanish.

**Solver.** SciPy `linprog` with HiGHS interior point and a 60-second limit; the mean decision time is 550 ms per
step on a laptop CPU, against 180 seconds of simulated time per step. If the LP fails the step falls back to greedy matching with no repositioning, and the failure is logged.

## 4. Prices for the zone agents

The LP's dual values give two prices per plan step `k`:

- `V_k(i)`: profit gained if one more car were in zone `i` at step `k` (minus the dual of the car-balance row, summed over scenarios);
- `W_k(i)`: profit gained by one more rider waiting in zone `i`'s backlog after step `k` (minus the backlog-row dual).

`tests/test_lp_queue_v3_duals.py` checks both against finite differences of the LP optimum.

**Price-guided agents.** The coordinator runs every 3rd step. In between, `k` steps after the last solve, zone `i`
scores each destination `j` with waiting riders as

```
score(i → j) = price_ij − β dt_ij + V_{k+dt}(j) − V_k(i) + W_{k+1}(i)
```

and serves the best positive scores first with its idle cars, then follows its row of the last repositioning plan,
scaled to the cars it has left.

**Event-triggered agents.** Zones serve their own queues and follow the last fleet plan; the coordinator re-plans
when any zone's detector alarms or 5 steps have passed since the last plan.

**Learned zone agents.** Each zone runs a small neural policy on its own state (idle cars, waiting riders, recent
arrivals against the profile, its CUSUM level and shift confidence, cars inbound) plus summaries passed between
neighbouring zones (two rounds of message passing, then three hops of gossip). The policy is trained by behaviour
cloning on the central planner and refined with DAgger. There is no coordinator at run time.

## 5. Baselines

| Baseline | What it does |
|---|---|
| Reactive rule | sends idle cars in proportion to the requests seen in each zone over the last 3 steps; greedy matching |
| Equal distribution | RL4AMOD's built-in rule: spread idle cars equally across zones; greedy matching |
| Strong baseline | same CUSUM detector, same 5-scenario 60-minute stochastic MPC, no rider queue in the model |
| Service-weighted MPC | strong baseline with a bonus per served rider instead of a queue model |

## 6. Statistics

- Unit of analysis: the seed. For each seed the result is averaged over the 8 regimes, then paired differences
  (ours − reference) are taken across seeds.
- Intervals: Student-t on the paired differences. The two co-primary endpoints of the main test (riders lost, profit)
  use 97.5% intervals (Bonferroni); secondary tests are Holm-corrected.
- Profit non-inferiority margin for the main test: −0.5% of the reference profit.
- Every reported test uses seeds that were never used during development, and its plan and pass bars were hashed into
  `decisions/` before the run.
