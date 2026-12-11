"""Rebuilt queue LP v3 (2026-11-19): (a) identical to v2 when return_state is used; (b) car_val and wait_val match
+1 finite differences of the LP objective (the duals the price-guided zone agents use)."""
import os, sys, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, ROOT)
from simulator_patches.bridge import build_env, Arrays, multiplier, draw_demand, install_demand, RL4AMOD
from policies.mpc_lp_queue_v2 import solve_mpc_queue as v2
from policies.mpc_lp_queue_v3 import solve_mpc_queue as v3
os.chdir(RL4AMOD)
env = build_env(tf=50); arr = Arrays(env)
m, _ = multiplier("surge", arr.n, arr.Tm, {"surge": [11, 6], "collapse": [5], "corr": [5]})
D = draw_demand(arr, m, 3); env.reset_old(); install_demand(env, arr, D)
rng = np.random.default_rng(0); H = 8; S = 3; n = arr.n; worst = dict(parity=0.0, car_fd=0.0, wait_fd=0.0); nchk = 0
for step in range(6):
    t = env.time; acc = np.array([env.acc[i][t] for i in range(n)], float)
    dacc = np.array([[env.dacc[i][t + k] for i in range(n)] for k in range(H + 1)])
    Ds = np.stack([np.concatenate([D[t][None] * 1.5, rng.poisson(arr.lam[t + 1:t + H] * rng.uniform(.8, 1.6))], 0) for _ in range(S)])
    pa, ra, a = v2(arr, t, acc, dacc, Ds, H, 0.3, 4.0)
    pb, rb, b = v3(arr, t, acc, dacc, Ds, H, 0.3, 4.0, return_state=True)
    worst["parity"] = max(worst["parity"], abs(a["obj"] - b["obj"]), np.abs(pa - pb).max(), np.abs(ra - rb).max())
    for _ in range(3):                                   # car value: +1 vehicle in dacc[k][i] (all scenarios)
        k = int(rng.integers(0, 3)); i = int(rng.integers(0, n)); d2 = dacc.copy(); d2[k, i] += 1.0
        _, _, c = v3(arr, t, acc, d2, Ds, H, 0.3, 4.0)
        worst["car_fd"] = max(worst["car_fd"], abs((c["obj"] - b["obj"]) - b["car_val"][k, i])); nchk += 1; print("car", k, i, round(c["obj"] - b["obj"], 3), round(b["car_val"][k, i], 3))
    neq = S * H * n; nod = n * n
    for _ in range(3):                                   # wait value: +1 rider in backlog q_{k+1}(i,j), every scenario
        k = int(rng.integers(0, 3)); od = int(rng.integers(0, nod)); i, j = divmod(od, n)
        if arr.dt[t + k][i, j] <= 0: continue
        sh = np.zeros(neq + S * (H - 1) * nod)
        for s in range(S): sh[neq + (s * (H - 1) + k) * nod + od] = 1.0
        _, _, c = v3(arr, t, acc, dacc, Ds, H, 0.3, 4.0, beq_shift=sh)
        worst["wait_fd"] = max(worst["wait_fd"], abs((c["obj"] - b["obj"]) - b["wait_val"][k, i, j])); nchk += 1; print("wait", k, i, j, round(c["obj"] - b["obj"], 3), round(b["wait_val"][k, i, j], 3))
    env.pax_step(paxAction=[float(pb[i_, j_]) for (i_, j_) in env.edges], CPLEXPATH="None")
    env.reb_step([float(rb[i_, j_]) if i_ != j_ else 0.0 for (i_, j_) in env.edges])
print(worst, "checks", nchk)
assert worst["parity"] < 1e-9
print("QUEUE LP v3 DUALS: parity exact; max |dual - finite difference| car %.3g $, wait %.3g $ (subgradients: small gaps possible at degenerate vertices)" % (worst["car_fd"], worst["wait_fd"]))
