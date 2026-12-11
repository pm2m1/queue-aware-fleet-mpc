"""Analysis of the gap tests exactly per decisions/gaps_plan.md.  usage: python experiments/analyze_gaps.py long|m1"""
import os, sys, glob, json, numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, ROOT)
what = sys.argv[1]; OUT = os.path.join(ROOT, "statistics")


def ci(d, level=0.95):
    d = np.asarray(d, float); n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n); q = stats.t.ppf(1 - (1 - level) / 2, n - 1)
    return dict(mean=float(m), lo=float(m - q * se), hi=float(m + q * se), n=n)


def load(pat):
    fs = sorted(f for f in glob.glob(os.path.join(ROOT, pat)) if not f.endswith("_meta.csv"))
    return pd.concat([pd.read_csv(f) for f in fs]), pd.concat([pd.read_csv(f.replace(".csv", "_meta.csv")) for f in fs])


res = {}
if what == "long":
    r, m = load("raw_results/gaps/long_*.csv")
    tot = r.groupby(["policy", "seed"]).profit.sum().unstack(0); ab = m.set_index(["seed", "policy"]).q_abandoned.unstack(1)
    res["totals"] = {p: dict(profit=float(tot[p].mean()), abandoned=float(ab[p].mean())) for p in tot}
    F, Cs, Rc = "final_qA", "cusum_smpc", "reactive"
    L1a = ci(ab[F] - ab[Cs]); L1p = ci(tot[F] - tot[Cs]); L2 = ci(tot[F] - tot[Rc])
    res["L1"] = dict(d_abandoned=L1a, d_abandoned_rel=L1a["mean"] / ab[Cs].mean(), d_profit=L1p, d_profit_rel=L1p["mean"] / tot[Cs].mean(),
                     PASS=bool(L1a["hi"] < 0 and L1p["mean"] / tot[Cs].mean() >= -0.005))
    res["L2"] = dict(d_profit=L2, PASS=bool(L2["lo"] > 0))
    r["block"] = r.t // 60
    b = r.groupby(["policy", "seed", "block"]).profit.sum().unstack(0); adv = (b[F] - b[Cs]).groupby("block").mean()
    abb = r.groupby(["policy", "seed", "block"]).abandoned.sum().unstack(0); advA = (abb[F] - abb[Cs]).groupby("block").mean()
    res["L3"] = dict(profit_adv_by_block=adv.round(1).to_dict(), abandon_adv_by_block=advA.round(1).to_dict(),
                     fails=int(m[m.policy == F].solver_failures.sum()),
                     PASS=bool(((adv.iloc[-1] >= 0.5 * adv.iloc[0]) if adv.iloc[0] > 0 else True) and (adv.iloc[-1] > 0 or adv.iloc[0] <= 0)
                               and int(m[m.policy == F].solver_failures.sum()) == 0))
    res["latency_p95_ms"] = m.groupby("policy").p95_latency_ms.median().round(0).to_dict()
    res["PASS"] = bool(res["L1"]["PASS"] and res["L2"]["PASS"] and res["L3"]["PASS"])
else:
    r, m = load("raw_results/gaps/m1_test_*.csv")
    from experiments.stats_v2 import episodes
    e = episodes(r).merge(m[["scenario", "policy", "seed", "q_abandoned", "solver_failures", "agent_p95_ms", "msgs"]], on=["scenario", "policy", "seed"])
    P = e.pivot_table(index=["seed", "scenario"], columns="policy", values="profit"); A = e.pivot_table(index=["seed", "scenario"], columns="policy", values="q_abandoned")
    S, T = "zone_agents", "final_qA"
    ps = lambda a, b, M: ci((M[a] - M[b]).groupby("seed").mean())
    tp = P[T].groupby("seed").mean().mean(); ta = A[T].groupby("seed").mean().mean()
    a = ps(S, T, P); b = ps(S, T, A)
    res["M1a"] = dict(d_profit=a, rel=a["mean"] / tp, lo_rel=a["lo"] / tp, PASS=bool(a["lo"] / tp >= -0.03))
    res["M1b"] = dict(d_abandoned=b, rel=b["mean"] / ta, PASS=bool(b["mean"] / ta <= 0.10))
    c = ps(S, "reactive", P); res["M1c"] = dict(d_profit=c, PASS=bool(c["lo"] > 0))
    lat = float(e[e.policy == S].agent_p95_ms.max()); res["M1d"] = dict(p95_ms_max=lat, PASS=bool(lat < 100))
    if "C_ma_K5" in P: res["vs_C_ma_K5"] = ps(S, "C_ma_K5", P)
    res["by_scenario_profit_vs_teacher"] = (P[S] - P[T]).groupby("scenario").mean().round(1).to_dict()
    res["msgs_per_step"] = float(e[e.policy == S].msgs.mean() / 50)
    res["teacher_profit"] = tp; res["means"] = e.groupby("policy")[["profit", "q_abandoned"]].mean().round(1).to_dict()
    res["PASS"] = bool(all(res[k]["PASS"] for k in ["M1a", "M1b", "M1c", "M1d"]))
json.dump(res, open(os.path.join(OUT, f"gaps_{what}.json"), "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=lambda v: round(float(v), 4)))
