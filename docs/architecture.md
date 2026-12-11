# Architecture

This page shows how the pieces fit: the simulation environment, the zone agents, the coordinator, the four ways
of running the coordinator, the live demo and the experiment pipeline. The maths behind each piece is in
[method.md](method.md).

## 1. System overview

Three boundaries matter. The **environment** (simulator, demand shifts, rider queue) is the world. The **zone agents**
see only their own zone. The **coordinator** sees the whole fleet but is the expensive part, so the decentralised
modes try to call it less often.

```mermaid
flowchart TB
    subgraph env["Environment"]
        direction LR
        trips[("RL4AMOD city files<br/>zones, travel times, fares,<br/>historical demand profile")]
        gen["Demand generator<br/>Poisson draws × regime multiplier<br/>seed-controlled: rng(10000 + seed)"]
        sim["Macroscopic simulator<br/>vehicle balance per zone,<br/>trips and empty moves"]
        queue["Rider queue<br/>FIFO by age, oldest served first<br/>abandon with prob. p per step"]
        trips --> gen --> queue
        queue <--> sim
    end

    subgraph agents["Zone agents (one per zone)"]
        direction LR
        cusum["Poisson CUSUM<br/>up and down alarms"]
        lbl["Shift confidence<br/>log-odds from likelihood ratio"]
        blend["Forecast multiplier<br/>w·new + (1−w)·old"]
        serve["Local service<br/>serve own queue by price score"]
        cusum --> lbl --> blend
        blend ~~~ serve
    end

    subgraph coordinator["Coordinator"]
        direction LR
        scen["Scenario sampler<br/>5 demand paths, 20 steps"]
        qlp["Queue-aware LP<br/>cars, trips, backlog per scenario<br/>first step shared"]
        solver["HiGHS interior point<br/>60 s limit, greedy fallback"]
        dual["Dual prices<br/>V(zone), W(waiting rider)"]
        scen --> qlp --> solver --> dual
    end

    env -- "requests seen this step,<br/>idle and arriving cars" --> agents
    agents -- "zone forecasts,<br/>alarm flags" --> coordinator
    coordinator -- "serve and reposition plan,<br/>prices between calls" --> agents
    agents -- "serve riders,<br/>send empty cars" --> env
    env --> log[("Per-step log<br/>profit, served, lost,<br/>waits, decision time")]
```

| Box | Code |
|---|---|
| Simulator bridge, demand injection, conservation fix | `simulator_patches/bridge.py` |
| Episode loop and rider queue | `experiments/run_v8.py` (`run_episode`) |
| Poisson CUSUM and BOCPD detectors | `detector/detectors.py` |
| Shift confidence (`LBL`), event-triggered agents (`MultiAgent`) | `policies/policies_v4.py` |
| Queue-aware LP with dual prices | `policies/mpc_lp_queue_v3.py` |
| Stochastic MPC without the queue (strong baseline) | `policies/policies_v2.py`, `policies/mpc_lp_v3.py` |
| Price-guided zone agents | `policies/policies_oct.py`, `policies/policies_v8.py` |
| Learned zone agents | `policies/policies_v5.py`, `experiments/train_zone_agents.py` |
| Reactive rule, greedy matching | `policies/policies.py` |

## 2. One 3-minute step

Every controller runs inside the same loop, so all of them face the identical demand trace for a given seed.

```mermaid
sequenceDiagram
    autonumber
    participant Sim as Simulator
    participant Q as Rider queue
    participant Z as Zone agents
    participant C as Coordinator (LP)
    Sim->>Q: new requests for step t
    Q->>Z: requests + backlog by origin and destination
    Z->>Z: update CUSUM and shift confidence
    alt coordinator called this step
        Z->>C: forecasts, idle cars, cars arriving, backlog
        C->>C: solve the 20-step LP over 5 scenarios
        C-->>Z: first-step plan and dual prices V, W
    else zones act alone
        Z->>Z: score trips with the last prices,<br/>follow the last repositioning plan
    end
    Z->>Sim: serve riders (pax step)
    Z->>Sim: send empty cars (rebalancing step)
    Sim->>Q: served riders leave the queue (oldest first)
    Q->>Q: each remaining rider gives up with probability p
    Sim-->>Sim: log profit, served, lost, decision time
```

## 3. A rider's life

```mermaid
stateDiagram-v2
    [*] --> Waiting: request arrives in zone i, bound for zone j
    Waiting --> Served: a car in zone i takes the trip
    Waiting --> Waiting: not served this step,<br/>stays with prob. 1 − p
    Waiting --> Lost: gives up with prob. p<br/>or after 40 steps
    Served --> [*]: fare earned,<br/>car arrives in j after the travel time
    Lost --> [*]: counted as a lost rider
```

With `p = 0.3` per 3-minute step the mean patience is 10 minutes. The planner uses the same `p` in its model; the
environment's real `p` is varied from 0.05 to 1.0 in the patience test to check that a wrong guess does not break it.

## 4. When the coordinator is called

```mermaid
flowchart TD
    start(["Step t begins"]) --> mode{"Mode"}
    mode -- "Central" --> callc["Call the coordinator"]
    mode -- "Price-guided" --> k3{"3 steps since<br/>the last call?"}
    k3 -- "yes" --> callc
    k3 -- "no" --> zonelocal["Zones act on the last prices"]
    mode -- "Event-triggered" --> alarm{"Any zone alarm<br/>or 5 steps since<br/>the last call?"}
    alarm -- "yes" --> callc
    alarm -- "no" --> zonelocal
    mode -- "Learned agents" --> nn["Each zone runs its trained policy<br/>on its own state + neighbour messages"]
    callc --> ok{"LP solved<br/>in time?"}
    ok -- "yes" --> act["Execute the first step of the plan"]
    ok -- "no" --> greedy["Greedy matching,<br/>no repositioning<br/>(failure is logged)"]
    zonelocal --> act
    nn --> act
    greedy --> act
```

The fallback matters. In the first Shenzhen test the planner's LP, solved with HiGHS simplex under a 10-second limit, timed out on 91% of steps (3,657 failures), so the planner fell back to greedy matching and lost badly. Switching to HiGHS interior point with a 60-second limit fixed it; the re-run on fresh seeds (S3b) and every later test log zero solver failures for our controllers.

## 5. Live demo

```mermaid
flowchart LR
    browser["Browser<br/>demo/index.html<br/>single page, no external requests"]
    server["demo/server.py<br/>standard-library HTTP server"]
    data[("demo/data/*.json<br/>recorded episodes:<br/>2 cities × 8 regimes × 5 controllers")]
    workers["5 worker processes<br/>one per controller"]
    stream["demo/sim_stream.py<br/>the run_v8 loop as a generator"]
    rl[("RL4AMOD")]

    browser -- "GET /" --> server
    browser -- "GET /data/brooklyn.json" --> server
    server --> data
    browser -- "GET /api/live?city&regime&seed" --> server
    server -- "spawn" --> workers --> stream --> rl
    workers -- "one frame per step" --> server
    server -- "server-sent events" --> browser
```

Recorded episodes come from `demo/precompute.py` with the same seeds as the stored experiments (Brooklyn 1400,
Shenzhen 1700); `demo/check_recorded.py` confirms all 40 recorded episodes that also exist in the stored results
match them exactly. Only one live run is allowed at a time; if the simulator is missing, replays still work.

## 6. Experiment pipeline

```mermaid
flowchart LR
    cfg["configs/*.json<br/>controller specs"] --> drv["experiments/*_driver.sh<br/>seeds, regimes, city"]
    plan["decisions/*_plan.md<br/>+ .sha256 records"] -.-> drv
    drv --> run["experiments/run_v8.py<br/>run_oct.py, run_trigger.py, ..."]
    run --> raw[("raw_results/<br/>per-step CSV +<br/>meta + manifest")]
    raw --> ana["experiments/analyze_*.py"]
    ana --> st[("statistics/*.json")]
    raw --> sum["summarize_by_regime.py"] --> st
    st --> fig["make_readme_figures.py"] --> img["docs/images/*.png"]
```

Each run writes a `_manifest.json` with SHA-256 prefixes of the code that produced it, and each analysis script is a
pure function of `raw_results/`, so `statistics/` can be regenerated and diffed at any time ([reproduce.md](reproduce.md)).
