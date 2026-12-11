"""Live demo engine: the real simulator, one step at a time.

`stream_episode` is the episode loop of experiments/run_v8.py (queue environment), copied line for line, turned into a
generator that yields one JSON-ready frame per 3-minute step. Nothing in the maths changes, so a demo episode gives
the same totals as the stored experiment episode with the same city, regime, seed and policy
(checked by demo/test_demo_matches_experiments.py).
"""
import os, sys, time, json
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
os.environ.setdefault("RL4AMOD_DIR", "/home/claude/work/RL4AMOD")
from simulator_patches.bridge import build_env, Arrays, draw_demand, install_demand, RL4AMOD
from policies.policies import greedy_match, Obs
import experiments.run_v8 as R
import experiments.run_oct  # noqa: F401  registers policy kind "pso" (recovered October price-guided agents) in R.make_v3
from experiments.run_v8 import multiplier, affected, zones_for, AMAX

CITIES = {"brooklyn": "nyc_brooklyn", "shenzhen": "shenzhen_downtown_west"}
REGIMES = ["stationary", "surge", "collapse", "drift", "shock_drift", "false_spike", "wrong_forecast", "correlated"]
QUEUE_P = 0.3


def load_policies():
    """The frozen experiment configs, unchanged (Brooklyn and Shenzhen use the same specs; configs/shenzhen/sz.json):
    reactive + final_qA: configs/fix1r/fresh.json; strong baseline: configs/patience/sweep.json;
    price-guided agents (recovered October, 99.1%): configs/octrec/oct_test.json "psm_K3" (kind pso);
    event-triggered agents: configs/trigger/phase1.json "ma_event"."""
    J = lambda f: json.load(open(os.path.join(ROOT, f)))
    f, p, o, t = J("configs/fix1r/fresh.json"), J("configs/patience/sweep.json"), J("configs/octrec/oct_test.json"), J("configs/trigger/phase1.json")
    return {"reactive": f["reactive"], "q_cusum_smpc": p["q_cusum_smpc"], "final_qA": f["final_qA"],
            "pso": o["psm_K3"], "ma_event": t["ma_event"]}


POLICY_LABELS = {"reactive": "Reactive rule", "q_cusum_smpc": "Strong baseline (look-ahead, no rider queue)",
                 "final_qA": "Our planner, central", "pso": "Price-guided zone agents",
                 "ma_event": "Event-triggered zone agents"}
POLICY_ORDER = ["reactive", "q_cusum_smpc", "final_qA", "pso", "ma_event"]


def city_layout(city):
    """2-D zone positions from travel times (classical MDS). The RL4AMOD city files hold no coordinates, only the
    zone graph and travel times, so the map is a travel-time map, not a geographic one."""
    d = json.load(open(os.path.join(RL4AMOD, "src/envs/data/macro", f"scenario_{CITIES.get(city, city)}.json")))
    n = int(d["nlat"]) * int(d["nlon"]); T = np.zeros((n, n)); C = np.zeros((n, n))
    for r in d["rebTime"]:
        T[r["origin"], r["destination"]] += r["reb_time"]; C[r["origin"], r["destination"]] += 1
    T = T / np.maximum(C, 1); T = (T + T.T) / 2; np.fill_diagonal(T, 0)
    J = np.eye(n) - 1.0 / n; B = -0.5 * J @ (T ** 2) @ J
    w, V = np.linalg.eigh(B); idx = np.argsort(w)[::-1][:2]
    X = V[:, idx] * np.sqrt(np.maximum(w[idx], 0)); X = (X - X.min(0)) / np.maximum(np.ptp(X, 0), 1e-9)
    dem = np.zeros(n)
    for r in d["demand"]: dem[r["origin"]] += r["demand"]
    edges = sorted({(min(e["i"], e["j"]), max(e["i"], e["j"])) for e in d["topology_graph"] if e["i"] != e["j"]})
    return dict(xy=X.round(4).tolist(), demand_share=(dem / dem.sum()).round(4).tolist(), edges=edges,
                note="Zones placed by travel time between them (the dataset has no map coordinates).")


def stream_episode(city, kind, seed, pname, spec=None, tstep=3, tf=50):
    """Yields ('init', info) once, then ('step', frame) for every step, then ('done', summary)."""
    cfg = dict(city=CITIES.get(city, city), tstep=tstep, tf=tf, queue_p=QUEUE_P)
    spec = spec or load_policies()[pname]
    cwd = os.getcwd(); os.chdir(RL4AMOD)
    try:
        # ---------------- run_v8.run_episode, verbatim from here (queue environment, no balking) ----------------
        env = build_env(cfg["city"], cfg["tstep"], cfg["tf"]); arr = Arrays(env); n = arr.n
        Z = zones_for(arr, cfg["tf"])
        m_real, m_prof = multiplier(kind, n, arr.Tm, Z, cfg.get("shock_mag", 1.0))
        D = draw_demand(arr, m_real, seed); prof = arr.lam * m_prof[:, :, None]
        env.reset_old()
        install_demand(env, arr, D)
        fleet0 = sum(env.acc[i][0] for i in range(n))
        pol = R.make_v3(spec, seed=1_000_000 + seed); A = affected(kind, Z)
        H = int(spec.get("H", 10)) if spec.get("kind") in ("mpc", "queue_mpc") else 10
        qp = cfg.get("queue_p")
        Q = np.zeros((AMAX + 1, n, n))
        wait_hist = np.zeros(AMAX + 1); abandoned = 0.0; arrivals = 0.0
        lat = []; done = False; reb_fail = 0; Yobs = D.sum(2).copy()
        cum = dict(profit=0.0, served=0.0, abandoned=0.0, arrivals=0.0)
        yield "init", dict(city=city, regime=kind, seed=seed, policy=pname, label=POLICY_LABELS.get(pname, pname), n=n,
                           fleet=float(fleet0), steps=int(cfg["tf"] / 1), tstep_min=tstep, affected=[int(z) for z in A],
                           shock_zones={k: [int(z) for z in v] for k, v in Z.items()},
                           multiplier=m_real[:cfg["tf"]].tolist())
        while not done:
            t = env.time
            Dobs_t = D[t]
            Yobs[t] = Dobs_t.sum(1)
            Deff = Dobs_t + Q.sum(0)
            for (i, j) in arr.od: env.demand[i, j][t] = Deff[i, j]
            acc = np.array([env.acc[i][t] for i in range(n)], float)
            dacc = np.array([[env.dacc[i][t + k] for i in range(n)] for k in range(max(H, 31) + 1)])
            o = Obs(t, acc, dacc, Deff, Yobs[:t + 1], prof, arr,
                    future=D[t:t + H] if spec.get("est") == "oracle" else None, true_cp=None)
            s0 = time.perf_counter()
            if pol.joint: pax, reb = pol.plan(env, o)
            else: pax = greedy_match(acc, Deff, arr.price[t]); reb = None
            env.pax_step(paxAction=[float(pax[i, j]) for (i, j) in env.edges], CPLEXPATH="None")
            rebA = pol.rebalance(env, o) if reb is None else [float(reb[i, j]) if i != j else 0.0 for (i, j) in env.edges]
            if rebA is None:
                rebA = [0.0] * len(env.edges); reb_fail += 1
            lat.append(time.perf_counter() - s0)
            served = np.zeros((n, n))
            for k, (i, j) in enumerate(env.edges):
                if env.paxAction[k] > 1e-3 and (i, j) in env.demand and t in env.demand[i, j]: served[i, j] = env.paxAction[k]
            rev = float((served * arr.price[t]).sum()); pc = float((served * arr.dt[t]).sum() * arr.beta)
            _, _, done, info = env.reb_step(rebA)
            rebflow = np.zeros((n, n))
            for k, (i, j) in enumerate(env.edges):
                if (i, j) in env.G.edges: rebflow[i, j] = env.rebAction[k]
            rc = float(info["rebalancing_cost"])
            idle_z = np.array([env.acc[i][t + 1] for i in range(n)], float)
            transit = sum(v for i in range(n) for tt, v in env.dacc[i].items() if tt >= t + 1)
            coh = np.concatenate([Q[1:][::-1], Dobs_t[None]], 0).copy()
            ages = np.concatenate([np.arange(AMAX, 0, -1), [0]])
            left = served.copy()
            for c in range(len(coh)):
                take = np.minimum(coh[c], left); coh[c] -= take; left -= take; wait_hist[ages[c]] += take.sum()
            rem = coh[::-1]
            arrivals += Dobs_t.sum()
            aband_z = qp * rem[:AMAX].sum(0).sum(1) + rem[AMAX].sum(1)       # by origin zone (sums to aband_t below)
            aband_t = float(qp * rem[:AMAX].sum() + rem[AMAX].sum())
            newQ = np.zeros((AMAX + 1, n, n)); newQ[1:] = (1 - qp) * rem[:AMAX]; Q = newQ
            abandoned += aband_t
            # ---------------- end of verbatim loop body; frame for the dashboard ----------------
            profit_t = rev - pc - rc
            cum["profit"] += profit_t; cum["served"] += float(served.sum()); cum["abandoned"] += aband_t
            cum["arrivals"] += float(Dobs_t.sum())
            flows = [(int(i), int(j), round(float(rebflow[i, j]), 2)) for i in range(n) for j in range(n)
                     if i != j and rebflow[i, j] > 0.5]
            flows.sort(key=lambda x: -x[2])
            yield "step", dict(
                t=int(t), minute=int(t * tstep),
                arrivals_z=Dobs_t.sum(1).round(2).tolist(), served_z=served.sum(1).round(2).tolist(),
                waiting_z=Q.sum(0).sum(1).round(2).tolist(), abandoned_z=np.asarray(aband_z).round(3).tolist(),
                idle_z=idle_z.round(1).tolist(), in_transit=round(float(transit), 1),
                reb_flows=flows[:25], reb_vehicles=round(float(rebflow.sum()), 1),
                profit_t=round(profit_t, 2), revenue_t=round(rev, 2), cost_t=round(pc + rc, 2),
                abandoned_t=round(aband_t, 3), served_t=round(float(served.sum()), 2), arrivals_t=round(float(Dobs_t.sum()), 2),
                cum_profit=round(cum["profit"], 2), cum_abandoned=round(cum["abandoned"], 3),
                cum_served=round(cum["served"], 2), cum_arrivals=round(cum["arrivals"], 2),
                decision_ms=round(1000 * lat[-1], 1), solver_failures=int(getattr(pol, "fail", 0) + reb_fail),
                called=(int(pol.rounds[-1]) if getattr(pol, "rounds", None) else (None if str(spec.get("kind", "")).startswith(("reactive", "ed")) else 1)),
                alarms=[int(z) for z in getattr(pol, "_new_alarm", [])])
        tot_served_q = wait_hist.sum(); cw = np.cumsum(wait_hist) / max(tot_served_q, 1e-9)
        yield "done", dict(profit=cum["profit"], abandoned=abandoned, arrivals=arrivals, served=float(tot_served_q),
                           final_backlog=float(Q.sum()), conservation_err=float(arrivals - tot_served_q - abandoned - Q.sum()),
                           wait_mean_min=float((wait_hist * np.arange(AMAX + 1)).sum() / max(tot_served_q, 1e-9) * tstep),
                           decision_p95_ms=float(1000 * np.quantile(lat, .95)), solver_failures=int(getattr(pol, "fail", 0) + reb_fail))
    finally:
        os.chdir(cwd)
