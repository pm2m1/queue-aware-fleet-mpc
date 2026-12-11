"""Per-regime summary used by the README figures: mean riders lost and mean profit per episode, ours vs a reference.

Reads raw_results/ (see docs/reproduce.md for where to get it) and writes statistics/by_regime.csv.
Each row: city, comparison, regime, n_seeds, ours/ref mean lost riders, ours/ref mean profit, relative changes.
Episodes are paired by (regime, seed): both controllers saw the identical demand trace.
"""
import os, sys, glob
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "statistics", "by_regime.csv")


def load(pattern):
    """Episode totals: profit summed over steps, riders lost (q_abandoned) from the run's meta file."""
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, pattern))):
        if f.endswith("_meta.csv") or "_tmp" in f:
            continue
        r = pd.read_csv(f); m = pd.read_csv(f.replace(".csv", "_meta.csv"))
        e = r.groupby(["scenario", "seed", "policy"]).profit.sum().rename("profit").reset_index()
        rows.append(e.merge(m[["scenario", "seed", "policy", "q_abandoned"]], on=["scenario", "seed", "policy"]))
    if not rows:
        sys.exit(f"no files match {pattern}: download raw_results first (docs/reproduce.md)")
    return pd.concat(rows, ignore_index=True)


def compare(e, city, name, ours, ref):
    out = []
    for sc, g in e[e.policy.isin([ours, ref])].groupby("scenario"):
        p = g.pivot_table(index="seed", columns="policy", values=["profit", "q_abandoned"]).dropna()
        lo, lr = p["q_abandoned"][ours].mean(), p["q_abandoned"][ref].mean()
        po, pr = p["profit"][ours].mean(), p["profit"][ref].mean()
        out.append(dict(city=city, comparison=name, regime=sc, n_seeds=len(p), lost_ours=lo, lost_ref=lr,
                        lost_rel=(lo - lr) / lr, profit_ours=po, profit_ref=pr, profit_rel=(po - pr) / abs(pr)))
    return out


if __name__ == "__main__":
    rows = []
    bk = load("raw_results/confirm/c_queue_*.csv")
    rows += compare(bk, "brooklyn", "ours_vs_strong_baseline", "q_qmpc_wc4", "q_cusum_smpc")
    fx = load("raw_results/fix1r/fresh_*.csv")
    rows += compare(fx, "brooklyn", "ours_vs_reactive", "final_qA", "reactive")
    sz = load("raw_results/shenzhen/sz_*.csv")
    rows += compare(sz, "shenzhen", "ours_vs_strong_baseline", "final_qA", "q_cusum_smpc")
    rows += compare(sz, "shenzhen", "ours_vs_reactive", "final_qA", "reactive")
    pd.DataFrame(rows).to_csv(OUT, index=False, float_format="%.6g")
    print(f"wrote {OUT} ({len(rows)} rows)")
