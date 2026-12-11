"""Analysis for the rebuilt Fix 1 (price-guided zone agents), exactly per decisions/fix1r_plan.md.
usage: python experiments/analyze_fix1r.py PREFIX OUT.json      (PREFIX = raw_results/fix1r/fresh  or  raw_results/fix1r/dev)
Unit = seed (mean over the 8 regimes). Two-sided 95% paired t-intervals."""
import sys, glob, json, os
import numpy as np, pandas as pd
from scipy import stats

TF = 50  # control steps per episode


def ci(d, level=0.95):
    d = np.asarray(d, float); n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n); q = stats.t.ppf(1 - (1 - level) / 2, n - 1)
    return dict(mean=float(m), lo=float(m - q * se), hi=float(m + q * se), n=int(n))


def load(prefix):
    rows = []
    for f in sorted(glob.glob(prefix + "_*.csv")):
        if f.endswith("_meta.csv") or "_tmp" in f: continue
        r = pd.read_csv(f); m = pd.read_csv(f.replace(".csv", "_meta.csv"))
        e = r.groupby(["scenario", "seed", "policy"]).profit.sum().rename("profit").reset_index()
        e = e.merge(m[["scenario", "seed", "policy", "q_abandoned", "syncs"]], on=["scenario", "seed", "policy"], how="left")
        rows.append(e)
    return pd.concat(rows, ignore_index=True)


def main(prefix, out):
    E = load(prefix); res = {"n_episodes": int(len(E)), "scenarios": sorted(E.scenario.unique()), "policies": sorted(E.policy.unique())}
    P = E.pivot_table(index=["seed", "scenario"], columns="policy", values="profit")
    A = E.pivot_table(index=["seed", "scenario"], columns="policy", values="q_abandoned")
    Y = E.pivot_table(index=["seed", "scenario"], columns="policy", values="syncs")
    per_seed = lambda M, a, b: (M[a] - M[b]).groupby("seed").mean()
    bp = P["final_qA"].groupby("seed").mean().mean(); ba = A["final_qA"].groupby("seed").mean().mean()
    res["means"] = {p: dict(profit=float(P[p].mean()), lost=float(A[p].mean()),
                            calls=float(Y[p].mean() / TF) if p in Y and Y[p].notna().any() else None) for p in P.columns}
    for p in [c for c in P.columns if c != "final_qA"]:
        d = dict(profit=ci(per_seed(P, p, "final_qA")), lost=ci(per_seed(A, p, "final_qA")))
        d["profit_rel"] = {k: d["profit"][k] / bp for k in ("mean", "lo", "hi")}
        d["lost_rel"] = {k: d["lost"][k] / ba for k in ("mean", "lo", "hi")}
        res[f"{p}_vs_central"] = d
    if "reactive" in P and "psm_K3" in P:
        res["psm_K3_vs_reactive"] = dict(profit=ci(per_seed(P, "psm_K3", "reactive")), lost=ci(per_seed(A, "psm_K3", "reactive")))
    res["by_regime"] = {}
    for sc, g in E.groupby("scenario"):
        gp = g.pivot_table(index="seed", columns="policy", values="profit"); ga = g.pivot_table(index="seed", columns="policy", values="q_abandoned")
        res["by_regime"][sc] = {p: dict(profit=float((gp[p] - gp["final_qA"]).mean()), lost=float((ga[p] - ga["final_qA"]).mean()))
                                for p in gp.columns if p != "final_qA"}
    if "psm_K3" in P:
        d = res["psm_K3_vs_central"]; calls = res["means"]["psm_K3"]["calls"]
        bars = {"F1-1 calls <= 50%": calls is not None and calls <= 0.50,
                "F1-2 profit lower CI >= -1% of central": d["profit_rel"]["lo"] >= -0.01,
                "F1-3 lost riders upper CI <= +3% of central": d["lost_rel"]["hi"] <= 0.03}
        if "psm_K3_vs_reactive" in res: bars["F1-4 profit vs reactive lower CI > 0"] = res["psm_K3_vs_reactive"]["profit"]["lo"] > 0
        res["bars"] = {k: bool(v) for k, v in bars.items()}; res["PASS"] = bool(all(bars.values()))
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("n_episodes", "means")}, indent=1))
    for p in [c for c in P.columns if c != "final_qA"]:
        d = res[f"{p}_vs_central"]
        print(f"{p:16s} profit {100*d['profit_rel']['mean']:+.2f}% [{100*d['profit_rel']['lo']:+.2f},{100*d['profit_rel']['hi']:+.2f}]  "
              f"lost {100*d['lost_rel']['mean']:+.1f}% [{100*d['lost_rel']['lo']:+.1f},{100*d['lost_rel']['hi']:+.1f}]")
    if "bars" in res: print(res["bars"], "PASS" if res["PASS"] else "FAIL")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
