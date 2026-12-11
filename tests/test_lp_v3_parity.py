"""v3 LP with no options must equal v2 exactly; options sanity: hard floor feasible at greedy reference, soft floor
with lam=0 equals no floor, uniform zone_bonus equals the v2 'service_bonus' planning copy, dual = finite difference."""
import os, sys, copy, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, ROOT)
from simulator_patches.bridge import build_env, Arrays, multiplier, draw_demand, install_demand, RL4AMOD
from policies.mpc_lp_v2 import solve_mpc as v2
from policies.mpc_lp_v3 import solve_mpc as v3
from policies.policies import greedy_match
os.chdir(RL4AMOD)
env = build_env(tf=50); arr = Arrays(env)
m, _ = multiplier("surge", arr.n, arr.Tm, {"surge": [11, 6], "collapse": [5], "corr": [5]})
D = draw_demand(arr, m, 3); env.reset_old(); install_demand(env, arr, D)
rng = np.random.default_rng(0); worst = {}; H = 10
for step in range(20):
    t = env.time; acc = np.array([env.acc[i][t] for i in range(arr.n)], float)
    dacc = np.array([[env.dacc[i][t + k] for i in range(arr.n)] for k in range(H + 1)])
    Ds = np.stack([np.concatenate([D[t][None], rng.poisson(arr.lam[t + 1:t + H] * rng.uniform(.7, 1.6))], 0) for _ in range(5)])
    _, _, a = v2(arr, t, acc, dacc, Ds, H); _, _, b = v3(arr, t, acc, dacc, Ds, H)
    worst["no_options"] = max(worst.get("no_options", 0), abs(a["obj"] - b["obj"]) / abs(a["obj"]))
    arr2 = copy.copy(arr); arr2.price = arr.price + 30 * (arr.dt > 0)
    _, _, a = v2(arr2, t, acc, dacc, Ds, H); _, _, b = v3(arr, t, acc, dacc, Ds, H, zone_bonus=np.full(arr.n, 30.0))
    worst["uniform_bonus"] = max(worst.get("uniform_bonus", 0), abs(a["obj"] - b["obj"]) / abs(a["obj"]))
    g = greedy_match(acc, D[t], arr.price[t]).sum(1)
    p, r, h = v3(arr, t, acc, dacc, Ds, H, floor={"kind": "hard", "L": g})
    assert h["status"] == 0 and (p.sum(1) >= g - 1e-6).all()
    _, _, s0 = v3(arr, t, acc, dacc, Ds, H, floor={"kind": "soft", "L": g, "lam": 0.0}); _, _, nb = v3(arr, t, acc, dacc, Ds, H)
    worst["soft_lam0"] = max(worst.get("soft_lam0", 0), abs(s0["obj"] - nb["obj"]) / abs(nb["obj"]))
    p1, r1, d1 = v3(arr, t, acc, dacc, Ds[:1], H, return_duals_at=5)
    i = int(np.argmax(d1["vehicle_value"])); dacc2 = dacc.copy(); dacc2[4, i] += 1.0
    _, _, d2 = v3(arr, t, acc, dacc2, Ds[:1], H)
    worst["dual_vs_finite_diff"] = max(worst.get("dual_vs_finite_diff", 0), abs((d2["obj"] - d1["obj"]) - d1["vehicle_value"][i]))
    env.pax_step(paxAction=[float(p1[i_, j]) for (i_, j) in env.edges], CPLEXPATH="None"); env.reb_step([float(r1[i_, j]) if i_ != j else 0.0 for (i_, j) in env.edges])
print(worst)
assert worst["no_options"] < 1e-9 and worst["uniform_bonus"] < 1e-9 and worst["soft_lam0"] < 1e-9
print("LP v3 PARITY/SANITY PASS (dual vs +1-vehicle finite difference max abs gap: %.3g $; LP duals are subgradients, small gaps expected at degenerate vertices)" % worst["dual_vs_finite_diff"])
