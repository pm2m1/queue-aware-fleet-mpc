"""Analysis for S3b exactly as preregistered (decisions/preregistration_s3b.md)."""
import os, sys, json, numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, ROOT)
from experiments.analyze_confirm import load, seed_diff, ci
e = load("raw_results/confirm_s3b/s3b_*.csv"); C, R = "q_qmpc_wc4", "q_cusum_smpc"; res = {}
for met in ["q_abandoned", "profit", "service", "wait_mean_min"]:
    d, ref, n_s = seed_diff(e, C, R, met); m, lo, hi, p, n = ci(d, 0.95)
    res[met] = dict(mean=m, lo=lo, hi=hi, p=p, n_seeds=n, scen_per_seed=int(n_s.min()), rel=m / ref.mean())
x = e[e.policy == C]; res["candidate_solver_failures"] = int(x.solver_failures.sum())
res["max_passenger_conservation_err"] = float(e.q_conservation_err.abs().max()); res["max_vehicle_conservation_err"] = float(e.max_conserv_err.max())
res["PASS"] = bool(res["q_abandoned"]["mean"] < 0 and res["profit"]["rel"] >= -0.005 and res["candidate_solver_failures"] == 0)
json.dump(res, open(os.path.join(ROOT, "statistics/s3b_results.json"), "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=lambda v: round(float(v), 4)))
