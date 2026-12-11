"""Analysis for the Shenzhen run, exactly per decisions/shenzhen_plan.md.
usage: python experiments/analyze_shenzhen.py PREFIX OUT.json      (PREFIX = raw_results/shenzhen/sz)
Part A (price-guided agents): analyze_fix1r.main unchanged -> bars F1-1..F1-4 (named SZ-1..SZ-4 in the plan).
Part B (full system): final_qA vs q_cusum_smpc, same statistics as analyze_patience.py -> bar SZ-5.
Unit = seed (mean over the 8 regimes). Two-sided 95% paired t-intervals."""
import sys, os, json
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_fix1r import main as fix1r_main, load, ci

A, B = "final_qA", "q_cusum_smpc"


def main(prefix, out):
    fix1r_main(prefix, out)                       # writes Part A into out
    res = json.load(open(out)); E = load(prefix)
    import glob
    M = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(prefix + "_*_meta.csv"))], ignore_index=True)
    res["max_abs_conservation_err"] = float(M.q_conservation_err.abs().max()) if "q_conservation_err" in M else None
    res["n_seeds"] = int(E.seed.nunique())
    P = E.pivot_table(index=["seed", "scenario"], columns="policy", values="profit")
    L = E.pivot_table(index=["seed", "scenario"], columns="policy", values="q_abandoned")
    dp = (P[A] - P[B]).groupby("seed").mean(); dl = (L[A] - L[B]).groupby("seed").mean()
    bp = P[B].groupby("seed").mean().mean(); bl = L[B].groupby("seed").mean().mean()
    cp, cl = ci(dp), ci(dl)
    fs = dict(profit_abs=cp, lost_abs=cl,
              profit_rel={k: cp[k] / bp for k in ("mean", "lo", "hi")},
              lost_rel={k: cl[k] / bl for k in ("mean", "lo", "hi")},
              by_regime={sc: dict(lost_rel=float((L.xs(sc, level="scenario")[A].mean() - L.xs(sc, level="scenario")[B].mean()) / L.xs(sc, level="scenario")[B].mean()),
                                  profit_rel=float((P.xs(sc, level="scenario")[A].mean() - P.xs(sc, level="scenario")[B].mean()) / P.xs(sc, level="scenario")[B].mean()))
                         for sc in sorted(E.scenario.unique())})
    res["full_system"] = fs
    res["bars"]["SZ-5 full system: lost upper CI < 0 and profit lower CI >= -0.5% of baseline"] = bool(fs["lost_rel"]["hi"] < 0 and fs["profit_rel"]["lo"] >= -0.005)
    res["sanity_conservation"] = res["max_abs_conservation_err"] is not None and res["max_abs_conservation_err"] < 1e-6
    json.dump(res, open(out, "w"), indent=1)
    print(f"full system (final_qA vs q_cusum_smpc): lost {100*fs['lost_rel']['mean']:+.1f}% [{100*fs['lost_rel']['lo']:+.1f},{100*fs['lost_rel']['hi']:+.1f}]  "
          f"profit {100*fs['profit_rel']['mean']:+.2f}% [{100*fs['profit_rel']['lo']:+.2f},{100*fs['profit_rel']['hi']:+.2f}]")
    print("bars:", res["bars"]); print("max |conservation err|", res["max_abs_conservation_err"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
