"""Analysis for decisions/auditfix_plan.md. usage: python experiments/analyze_auditfix.py -> statistics/auditfix.json
Unit = seed. Two-sided 95% paired t-intervals (n = 20); ratio CIs by seed bootstrap (5000 resamples, rng seed 0)."""
import os, sys, json, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
from analyze_fix1r import load, ci

E = load("raw_results/auditfix/af")
M = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("raw_results/auditfix/af_*_meta.csv"))], ignore_index=True)
k = ["seed", "scenario"]
P = E.pivot_table(index=k, columns="policy", values="profit"); L = E.pivot_table(index=k, columns="policy", values="q_abandoned")
res = dict(n_episodes=int(len(E)), n_seeds=int(E.seed.nunique()), machine=open("raw_results/auditfix/machine.txt").read().strip()
           if os.path.exists("raw_results/auditfix/machine.txt") else None,
           solver_failures={p: int(v) for p, v in M.groupby("policy").solver_failures.sum().items()},
           max_abs_conservation_err=float(M.q_conservation_err.abs().max()))
res["means"] = {p: dict(profit=float(P[p].mean()), lost=float(L[p].mean())) for p in P.columns}
rel = lambda d, b: {x: d[x] / b for x in ("mean", "lo", "hi")}


def verdict(c, more="more"):
    return "CONFIRMED" if c["lo"] > 0 else ("REFUTED" if c["hi"] < 0 else "INCONCLUSIVE")


# ---- Part A: does plain look-ahead (strong baseline) lose more riders than reactive in a Brooklyn surge? ----
A = {}
for sc in ("surge", "shock_drift"):
    l = L.xs(sc, level="scenario"); p = P.xs(sc, level="scenario")
    dl = ci(l.q_cusum_smpc - l.reactive); dp = ci(p.q_cusum_smpc - p.reactive)
    A[sc] = dict(lost_abs=dl, lost_rel=rel(dl, l.reactive.mean()), profit_rel=rel(dp, p.reactive.mean()),
                 verdict_lookahead_loses_more_riders=verdict(dl))
res["A_lookahead_vs_reactive"] = A
# decomposition over all 8 regimes: share of (final_qA - reactive) gain already delivered by plain look-ahead
ps = P.groupby(level="seed").mean(); ls = L.groupby(level="seed").mean(); rng = np.random.default_rng(0)
def share(df, a, b, c):
    s = lambda d: (d[a].mean() - d[c].mean()) / (d[b].mean() - d[c].mean())
    bs = [s(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(5000)]
    return dict(mean=float(s(df)), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)))
res["A_share_of_gain_from_lookahead"] = dict(profit=share(ps, "q_cusum_smpc", "final_qA", "reactive"),
                                             lost_riders=share(ls, "q_cusum_smpc", "final_qA", "reactive"))
res["A_share_surge_only"] = dict(profit=share(P.xs("surge", level="scenario"), "q_cusum_smpc", "final_qA", "reactive"),
                                 lost_riders=share(L.xs("surge", level="scenario"), "q_cusum_smpc", "final_qA", "reactive"))
# ---- Part B: stale service vs stale repositioning (coordinator every 5 steps) ----
def gap_closed(df, var):
    s = lambda d: (d["stale_K5"].mean() - d[var].mean()) / (d["stale_K5"].mean() - d["final_qA"].mean())
    bs = [s(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(5000)]
    return dict(mean=float(s(df)), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)))
B = {v: dict(profit_pct_of_central=float(100 * ps[v].mean() / ps.final_qA.mean()),
             lost_vs_central_pct=float(100 * (ls[v].mean() / ls.final_qA.mean() - 1)),
             lost_gap_closed=gap_closed(ls, v)) for v in ("stale_K5", "diag_pax_fresh_K5", "diag_reb_fresh_K5")}
d_l = ci(ls.diag_pax_fresh_K5 - ls.diag_reb_fresh_K5); d_p = ci(ps.diag_pax_fresh_K5 - ps.diag_reb_fresh_K5)
B["pax_minus_reb_lost"] = d_l; B["pax_minus_reb_profit"] = d_p
B["verdict"] = ("CONFIRMED: stale service causes most of the loss" if (d_l["hi"] < 0 and B["diag_pax_fresh_K5"]["lost_gap_closed"]["lo"] > 0.5
                and B["diag_reb_fresh_K5"]["lost_gap_closed"]["hi"] < 0.5) else
                "REFUTED: stale repositioning matters at least as much" if d_l["lo"] > 0 else "NOT CONFIRMED (mixed)")
res["B_stale_service"] = B
json.dump(res, open("statistics/auditfix.json", "w"), indent=1)
pc = lambda d: f"{100*d['mean']:+.1f}% [{100*d['lo']:+.1f}, {100*d['hi']:+.1f}]"
print("machine:", res["machine"], "| solver failures:", res["solver_failures"], "| conservation", res["max_abs_conservation_err"])
print("\n=== A. Plain look-ahead (strong baseline) vs reactive, fresh seeds 2100-2119 ===")
for sc, d in A.items(): print(f"  {sc:12s} lost riders {pc(d['lost_rel'])}, profit {pc(d['profit_rel'])} -> {d['verdict_lookahead_loses_more_riders']} that look-ahead alone loses MORE riders")
g = res["A_share_of_gain_from_lookahead"]
print(f"  share of our planner's gain over reactive already given by plain look-ahead (8 regimes): profit {100*g['profit']['mean']:.0f}% [{100*g['profit']['lo']:.0f}, {100*g['profit']['hi']:.0f}], lost riders {100*g['lost_riders']['mean']:.0f}% [{100*g['lost_riders']['lo']:.0f}, {100*g['lost_riders']['hi']:.0f}]")
print("\n=== B. Stale service vs stale repositioning (coordinator every 5 steps), vs central ===")
for v in ("stale_K5", "diag_pax_fresh_K5", "diag_reb_fresh_K5"):
    b = B[v]; print(f"  {v:20s} profit {b['profit_pct_of_central']:.2f}% of central, lost riders {b['lost_vs_central_pct']:+.1f}%, lost-rider gap closed {100*b['lost_gap_closed']['mean']:.0f}%")
print("  VERDICT B:", B["verdict"]); print("ALLDONE-ANALYSIS")
