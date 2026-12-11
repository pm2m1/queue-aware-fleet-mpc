"""Analysis for the patience sweep, exactly per decisions/patience_plan.md.
usage: python experiments/analyze_patience.py OUTDIR OUT.json
For each true abandonment rate p: final_qA vs q_cusum_smpc. Unit = seed (mean over the 8 regimes).
Two-sided 95% paired t-intervals; relative numbers are divided by the baseline (q_cusum_smpc) mean."""
import sys, glob, json, re
import numpy as np, pandas as pd
from scipy import stats

A, B = "final_qA", "q_cusum_smpc"
TSTEP_MIN = 3


def ci(d):
    d = np.asarray(d, float); n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n); q = stats.t.ppf(0.975, n - 1)
    return dict(mean=float(m), lo=float(m - q * se), hi=float(m + q * se), n=int(n))


def load(outdir):
    rows = []
    for f in sorted(glob.glob(outdir + "/p*_*.csv")):
        if f.endswith("_meta.csv") or "_tmp" in f: continue
        p = float(re.search(r"/p([0-9.]+)_", f).group(1))
        r = pd.read_csv(f); m = pd.read_csv(f.replace(".csv", "_meta.csv"))
        e = r.groupby(["scenario", "seed", "policy"]).agg(profit=("profit", "sum"), requests=("requests", "sum")).reset_index()
        e = e.merge(m[["scenario", "seed", "policy", "q_abandoned", "q_arrivals", "q_final_backlog", "q_conservation_err", "wait_mean_min"]],
                    on=["scenario", "seed", "policy"], how="left")
        e["p"] = p; rows.append(e)
    return pd.concat(rows, ignore_index=True)


def main(outdir, out):
    E = load(outdir); res = {"n_episodes": int(len(E)), "max_abs_conservation_err": float(E.q_conservation_err.abs().max()), "by_p": {}}
    for p, g in E.groupby("p"):
        regimes = sorted(g.scenario.unique())
        P = g.pivot_table(index=["seed", "scenario"], columns="policy", values="profit")
        L = g.pivot_table(index=["seed", "scenario"], columns="policy", values="q_abandoned")
        W = g.pivot_table(index=["seed", "scenario"], columns="policy", values="wait_mean_min")
        dp = (P[A] - P[B]).groupby("seed").mean(); dl = (L[A] - L[B]).groupby("seed").mean()
        bp = P[B].groupby("seed").mean().mean(); bl = L[B].groupby("seed").mean().mean()
        cp, cl = ci(dp), ci(dl)
        res["by_p"][f"{p:g}"] = dict(
            mean_patience_min=(TSTEP_MIN / p) if p > 0 else None, regimes=regimes, complete=len(regimes) == 8,
            lost_base=float(bl), lost_ours=float(L[A].groupby("seed").mean().mean()),
            lost_rel={k: cl[k] / bl for k in ("mean", "lo", "hi")} if bl > 0 else None, lost_abs=cl,
            profit_base=float(bp), profit_rel={k: cp[k] / bp for k in ("mean", "lo", "hi")}, profit_abs=cp,
            wait_mean_min={A: float(W[A].mean()), B: float(W[B].mean())},
            by_regime={sc: dict(lost_rel=float((h[A].mean() - h[B].mean()) / max(h[B].mean(), 1e-9)),
                                profit_rel=float((hp[A].mean() - hp[B].mean()) / hp[B].mean()))
                       for sc in regimes
                       for h, hp in [(L.xs(sc, level="scenario"), P.xs(sc, level="scenario"))]})
    json.dump(res, open(out, "w"), indent=1)
    print(f"episodes {res['n_episodes']}  max |conservation err| {res['max_abs_conservation_err']:.2e}")
    for k, d in res["by_p"].items():
        lr, pr = d["lost_rel"], d["profit_rel"]
        print(f"p={k:5s} patience~{d['mean_patience_min'] or 0:5.1f}min  complete={d['complete']}  "
              f"lost {100*lr['mean']:+.1f}% [{100*lr['lo']:+.1f},{100*lr['hi']:+.1f}]  "
              f"profit {100*pr['mean']:+.2f}% [{100*pr['lo']:+.2f},{100*pr['hi']:+.2f}]")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
