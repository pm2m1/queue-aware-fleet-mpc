"""Isolated (single process, nothing else running) timing of the FULL decision pipeline (estimator update, scenario
construction incl. any extra LPs, main LP) on identical recorded states, plus LP scaling across cities/horizons/scenarios.
usage: python experiments/latency_bench.py OUTDIR"""
import os, sys, json, time, tracemalloc
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, ROOT)
from simulator_patches.bridge import build_env, Arrays, draw_demand, install_demand, RL4AMOD
from experiments.run_v2 import zones_for, multiplier
from policies.policies import Obs
from policies.policies_v3 import make_v3
from policies.mpc_lp_v3 import solve_mpc
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
os.chdir(RL4AMOD)


def states(city, kind="surge", seed=900, steps=(5, 16, 25, 35)):
    """Record states by driving the simulator with the point MPC (deterministic)."""
    env = build_env(city, 3, 50); arr = Arrays(env); Z = zones_for(arr, 50)
    m, mf = multiplier(kind, arr.n, arr.Tm, Z); D = draw_demand(arr, m, seed); prof = arr.lam * mf[:, :, None]
    env.reset_old(); install_demand(env, arr, D); out = []
    pol = make_v3({"kind": "mpc", "est": "none", "H": 20}, 0)
    while env.time < max(steps) + 1:
        t = env.time; acc = np.array([env.acc[i][t] for i in range(arr.n)], float)
        dacc = np.array([[env.dacc[i][t + k] for i in range(arr.n)] for k in range(32)])
        o = Obs(t, acc, dacc, D[t], D[:t + 1].sum(2), prof, arr)
        if t in steps: out.append((t, acc.copy(), dacc.copy(), D[:t + 1].copy()))
        pax, reb = pol.plan(env, o)
        env.pax_step(paxAction=[float(pax[i, j]) for (i, j) in env.edges], CPLEXPATH="None")
        env.reb_step([float(reb[i, j]) if i != j else 0.0 for (i, j) in env.edges])
    return env, arr, D, prof, out


C = {"kind": "mpc", "est": "cusum", "cusum_h": 5.0, "H": 20, "S": 5, "sigma": 0.1, "unc": "fixed"}
pipelines = {"cusum_smpc_H20_S5": C, "H10_S5": {**C, "H": 10}, "H15_S5": {**C, "H": 15}, "H30_S5": {**C, "H": 30},
             "travel_rule": {**C, "horizon_rule": "travel"}, "H10_dualterm(ref30/5)": {**C, "H": 10, "terminal_mode": "dual_ref"},
             "H15_dualterm(ref30/5)": {**C, "H": 15, "terminal_mode": "dual_ref"},
             "S3_random": {**C, "S": 3}, "S10_random": {**C, "S": 10}, "S5_lhs": {**C, "scen_mode": "lhs"},
             "S5_kmeans(25)": {**C, "scen_mode": "kmeans"}, "S5_critical(25)": {**C, "scen_mode": "critical"},
             "S3_critical(25)": {**C, "S": 3, "scen_mode": "critical"},
             "queue_mpc_H20_S5": {"kind": "queue_mpc", "est": "cusum", "cusum_h": 5.0, "H": 20, "S": 5, "sigma": 0.1, "unc": "fixed", "p_plan": 0.3, "wait_cost": 4.0}}
rows = []
env, arr, D, prof, st = states("nyc_brooklyn")
for name, spec in pipelines.items():
    for rep in range(3):
        for (t, acc, dacc, Dh) in st:
            pol = make_v3(spec, rep)
            # warm the estimator on the observed history (excluded from timing), then time one full decision
            for tt in range(t):
                pol.update(Obs(tt, acc, dacc, Dh[tt], Dh[:tt + 1].sum(2), prof, arr)) if hasattr(pol, "update") else None
            o = Obs(t, acc, dacc, Dh[t], Dh[:t + 1].sum(2), prof, arr)
            if hasattr(pol, "_tv"): pol._tv = None                     # force the reference solve to be counted
            tracemalloc.start(); t0 = time.perf_counter(); pol.plan(env, o); el = time.perf_counter() - t0
            _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
            rows.append(dict(pipeline=name, rep=rep, t=t, decision_ms=1000 * el, peak_mb=peak / 1e6))
df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "pipeline_latency_raw.csv"), index=False)
s = df.groupby("pipeline").agg(mean_ms=("decision_ms", "mean"), p95_ms=("decision_ms", lambda x: np.quantile(x, .95)), peak_mb=("peak_mb", "max")).round(1)
s.to_csv(os.path.join(OUT, "pipeline_latency_summary.csv")); print(s.sort_values("mean_ms").to_string())
# LP scaling across cities, horizons, scenario counts (main LP only)
sc = []
for city in ["san_francisco", "nyc_brooklyn", "shenzhen_downtown_west", "washington_dc", "shenzhen_north"]:
    try:
        env, arr, D, prof, st = states(city, steps=(16,))
    except Exception as e:
        sc.append(dict(city=city, error=str(e))); continue
    t, acc, dacc, Dh = st[0]; rng = np.random.default_rng(0)
    for H in (10, 20, 30):
        for S in (1, 5, 10):
            Ds = np.stack([np.concatenate([Dh[t][None], rng.poisson(arr.lam[t + 1:t + H])], 0) for _ in range(S)])
            ts = []
            for _ in range(3):
                t0 = time.perf_counter(); _, _, inf = solve_mpc(arr, t, acc, dacc[:H + 1], Ds, H); ts.append(time.perf_counter() - t0)
            sc.append(dict(city=city, zones=arr.n, H=H, S=S, nvars=inf["nvars"], lp_ms=1000 * np.median(ts)))
    print(city, "done")
pd.DataFrame(sc).to_csv(os.path.join(OUT, "lp_scaling.csv"), index=False); print(pd.DataFrame(sc).to_string())
