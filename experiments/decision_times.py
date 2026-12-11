"""Mean and p95 decision time per policy in the trigger run (raw_results/trigger, Parth's Mac, fresh seeds 1800-1819).
Backs the "328 ms vs 550 ms" line in the slides and submission/abstract_clarifications.md (#5).

    python experiments/decision_times.py            # writes statistics/decision_times.json
"""
import csv, glob, json, os, statistics

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

lat, ep = {}, {}
for f in sorted(glob.glob(os.path.join(ROOT, "raw_results/trigger/*.csv"))):
    if f.endswith("_meta.csv"): continue
    for r in csv.DictReader(open(f)):
        if r.get("latency_s"):
            ms = float(r["latency_s"]) * 1000
            lat.setdefault(r["policy"], []).append(ms)
            ep.setdefault((r["policy"], r["scenario"], r["seed"]), []).append(ms)
out = {}
for p, v in sorted(lat.items()):
    per_ep_p95 = [np.percentile(x, 95) for k, x in ep.items() if k[0] == p]
    out[p] = dict(n_steps=len(v), mean_ms=round(statistics.mean(v), 1),
                  p95_ms_all_steps=round(float(np.percentile(v, 95)), 1),
                  p95_ms_mean_of_episodes=round(float(np.mean(per_ep_p95)), 1))  # the "643 vs 660" in the clarifications
json.dump(out, open(os.path.join(ROOT, "statistics/decision_times.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
