"""Stage-0 correctness: (a) v3 runner + TournamentMPC with no options == frozen v2 runner/policy on identical inputs
(deterministic point MPC bit-identical; CUSUM-SMPC identical because RNG consumption is unchanged);
(b) queue env with p=1 (everyone abandons after one step) == no-queue env; (c) passenger conservation in the queue env;
(d) queue LP with p=1 == v3 LP."""
import os, sys, json, numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, ROOT)
from experiments.run_v2 import run_episode as r2
from experiments.run_v3 import run_episode as r3
C = {"kind": "mpc", "est": "cusum", "cusum_h": 5.0, "H": 20, "S": 5, "sigma": 0.1, "unc": "fixed"}
P = {"kind": "mpc", "est": "none", "H": 20}
cfg = dict(city="nyc_brooklyn", tstep=3, tf=50)
cols = ["requests", "served", "served_A", "revenue", "reb_cost", "profit", "idle", "transit"]
ok = True
for spec, sc, sd in [(P, "surge", 21), (C, "correlated", 22)]:
    a, _, _ = r2((sc, sd, "x", spec, cfg)); b, mb = r3((sc, sd, "x", spec, cfg))
    d = float(np.abs(pd.DataFrame(a)[cols].values - pd.DataFrame(b)[cols].values).max()); ok &= d < 1e-6
    print(f"(a) v3==v2 {spec['est']:6s} {sc}: max|diff|={d:.2e}")
b1, m1 = r3(("surge", 23, "x", P, dict(cfg, queue_p=1.0))); b0, m0 = r3(("surge", 23, "x", P, cfg))
d = float(np.abs(pd.DataFrame(b1)[cols].values - pd.DataFrame(b0)[cols].values).max()); ok &= d < 1e-6
print(f"(b) queue p=1 == no queue: max|diff|={d:.2e}")
for p in (0.2, 0.5):
    b, m = r3(("surge", 24, "x", P, dict(cfg, queue_p=p)))
    print(f"(c) p={p}: arrivals={m['q_arrivals']:.1f} served={m['q_served']:.1f} abandoned={m['q_abandoned']:.1f} backlog={m['q_final_backlog']:.1f} "
          f"conservation_err={m['q_conservation_err']:.2e} wait_mean={m['wait_mean_min']:.2f}min p95={m['wait_p95_min']}min vehicles_err={m['max_conserv_err']:.1e}")
    ok &= abs(m["q_conservation_err"]) < 1e-6 and m["max_conserv_err"] < 1e-6
from simulator_patches.bridge import build_env, Arrays, multiplier, draw_demand, install_demand, RL4AMOD
from policies.mpc_lp_v3 import solve_mpc
from policies.mpc_lp_queue import solve_mpc_queue
os.chdir(RL4AMOD); env = build_env(tf=50); arr = Arrays(env)
mm, _ = multiplier("surge", arr.n, arr.Tm, {"surge": [11, 6], "collapse": [5], "corr": [5]}); Dd = draw_demand(arr, mm, 5); env.reset_old(); install_demand(env, arr, Dd)
acc = np.array([env.acc[i][0] for i in range(arr.n)], float); dacc = np.zeros((21, arr.n))
Ds = np.stack([np.concatenate([Dd[0][None], np.random.default_rng(s).poisson(arr.lam[1:20])], 0) for s in range(3)])
_, _, i1 = solve_mpc(arr, 0, acc, dacc, Ds, 20); _, _, i2 = solve_mpc_queue(arr, 0, acc, dacc, Ds, 20, 1.0)
gap = abs(i1["obj"] - i2["obj"]) / abs(i1["obj"]); ok &= gap < 1e-9; print(f"(d) queue LP p=1 == v3 LP: rel gap {gap:.1e}")
_, _, i3 = solve_mpc_queue(arr, 0, acc, dacc, Ds, 20, 0.3); print(f"    queue LP p=0.3 objective {i3['obj']:.0f} >= p=1 objective {i2['obj']:.0f}: {i3['obj'] >= i2['obj'] - 1e-6}")
ok &= i3["obj"] >= i2["obj"] - 1e-6
print("STAGE-0 CORRECTNESS:", "PASS" if ok else "FAIL")
