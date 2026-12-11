"""Parity: v2 vectorised LP vs v1 LP (itself parity-tested against the PuLP port of RL4AMOD MPC.mod).
Mid-episode states from a real RL4AMOD Brooklyn episode; S in {1,5}, H in {6,10}, with/without reserve."""
import os, sys, time, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, ".."); sys.path.insert(0, ROOT)
from simulator_patches.bridge import build_env, Arrays, multiplier, draw_demand, install_demand, RL4AMOD
from policies.mpc_lp import solve_mpc as v1
from policies.mpc_lp_v2 import solve_mpc as v2
os.chdir(RL4AMOD)
env = build_env(tf=50); arr = Arrays(env)
m, _ = multiplier("surge", arr.n, arr.Tm, {"surge": [11, 6], "collapse": [5], "corr": [5]})
D = draw_demand(arr, m, 7); env.reset_old(); install_demand(env, arr, D)
rng = np.random.default_rng(0); out = []; worst = 0
for step in range(30):
    t = env.time
    acc = np.array([env.acc[i][t] for i in range(arr.n)], float)
    dacc = np.array([[env.dacc[i][t + k] for i in range(arr.n)] for k in range(11)])
    for S, H, res in [(1, 6, None), (1, 10, None), (5, 10, None), (5, 10, rng.uniform(0, .4, arr.n))]:
        Ds = np.stack([np.concatenate([D[t][None], rng.poisson(arr.lam[t + 1:t + H] * rng.uniform(.7, 1.6))], 0) for _ in range(S)])
        t0 = time.perf_counter(); p1, r1, i1 = v1(arr, t, acc, dacc[:H + 1], Ds, H, reserve=res); s1 = time.perf_counter() - t0
        t0 = time.perf_counter(); p2, r2, i2 = v2(arr, t, acc, dacc[:H + 1], Ds, H, reserve=res); s2 = time.perf_counter() - t0
        gap = abs(i1["obj"] - i2["obj"]) / max(1, abs(i1["obj"])); worst = max(worst, gap)
        out.append(dict(t=t, S=S, H=H, reserve=res is not None, rel_gap=gap, v1_total_s=s1, v2_total_s=s2))
    # advance with v1 decision of the last configuration
    env.pax_step(paxAction=[float(p1[i, j]) for (i, j) in env.edges], CPLEXPATH="None")
    env.reb_step([float(r1[i, j]) if i != j else 0.0 for (i, j) in env.edges])
import pandas as pd
d = pd.DataFrame(out); print(d.groupby(["S", "H", "reserve"])[["rel_gap", "v1_total_s", "v2_total_s"]].agg(["max", "mean"]).round(6).to_string())
d.to_csv(os.path.join(ROOT, "results", "reproduction", "lp_v2_parity.csv"), index=False)
print("MAX_REL_OBJ_GAP", worst); assert worst < 1e-7; print("LP v2 PARITY PASS")
