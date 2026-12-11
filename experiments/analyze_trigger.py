"""Analysis for the trigger test, exactly per decisions/trigger_plan.md.
usage: python experiments/analyze_trigger.py statistics/trigger.json
Unit = seed (mean over the 8 regimes). Two-sided 95% paired t-intervals, n = 20."""
import os, sys, json, glob, platform
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_fix1r import load, ci
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
SHIFT = ["surge", "collapse", "drift", "shock_drift", "correlated", "wrong_forecast"]; QUIET = ["stationary", "false_spike"]


def rel(d, base): return {k: d[k] / base for k in ("mean", "lo", "hi")}


def main(out):
    E = pd.concat([load("raw_results/trigger/tr"), load("raw_results/trigger/tm")], ignore_index=True)
    M = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("raw_results/trigger/t[rm]_*_meta.csv"))], ignore_index=True)
    k = ["seed", "scenario"]
    P = E.pivot_table(index=k, columns="policy", values="profit"); L = E.pivot_table(index=k, columns="policy", values="q_abandoned")
    C = E.pivot_table(index=k, columns="policy", values="syncs") / 50.0
    res = dict(n_episodes=int(len(E)), n_seeds=int(E.seed.nunique()), policies=sorted(E.policy.unique()),
               machine=open("raw_results/trigger/machine.txt").read().strip() if os.path.exists("raw_results/trigger/machine.txt") else None)
    res["call_rate"] = {p: float(C[p].mean()) for p in ("ma_event", "ma_timer")}
    res["call_rate_by_regime"] = {p: C[p].groupby(level="scenario").mean().round(3).to_dict() for p in ("ma_event", "ma_timer")}
    res["means"] = {p: dict(profit=float(P[p].mean()), lost=float(L[p].mean())) for p in P.columns}

    def comp(idx, a="ma_event", b="ma_timer"):
        p, l = P.loc[idx], L.loc[idx]
        dp = (p[a] - p[b]).groupby(level="seed").mean(); dl = (l[a] - l[b]).groupby(level="seed").mean()
        bp, bl = p[b].groupby(level="seed").mean().mean(), l[b].groupby(level="seed").mean().mean()
        cp, cl = ci(dp), ci(dl)
        return dict(profit_abs=cp, lost_abs=cl, profit_rel=rel(cp, bp), lost_rel=rel(cl, bl))
    allr = P.index
    res["event_vs_timer"] = comp(allr)
    res["event_vs_timer_shift_regimes"] = comp(P.index[P.index.get_level_values("scenario").isin(SHIFT)])
    res["event_vs_timer_quiet_regimes"] = comp(P.index[P.index.get_level_values("scenario").isin(QUIET)])
    res["by_regime"] = {sc: dict(profit_rel=float(P.xs(sc, level="scenario").ma_event.mean() / P.xs(sc, level="scenario").ma_timer.mean() - 1),
                                 lost_rel=float(L.xs(sc, level="scenario").ma_event.mean() / L.xs(sc, level="scenario").ma_timer.mean() - 1))
                        for sc in sorted(E.scenario.unique())}
    res["vs_central"] = {p: dict(profit_pct_of_central=float(P[p].mean() / P.final_qA.mean()),
                                 lost_vs_central=float(L[p].mean() / L.final_qA.mean() - 1)) for p in ("ma_event", "ma_timer")}
    c = res["event_vs_timer"]
    tr1 = c["lost_abs"]["hi"] < 0; tr2 = c["profit_abs"]["lo"] > 0
    harm = c["lost_abs"]["lo"] > 0 or c["profit_abs"]["hi"] < 0
    res["bars"] = {"TR-1 event loses fewer riders than timer: lost upper CI < 0": bool(tr1),
                   "TR-2 event earns more than timer: profit lower CI > 0": bool(tr2),
                   "TR-3 no significant harm on the other metric": bool(not harm)}
    res["verdict"] = "TRIGGER EARNS ITS PLACE" if (tr1 or tr2) and not harm else ("TIMER IS BETTER" if harm and not (tr1 or tr2) else "NO CLEAR DIFFERENCE / MIXED")
    res["sanity"] = {"call budget matched (|event - timer| <= 0.02)": bool(abs(res["call_rate"]["ma_event"] - res["call_rate"]["ma_timer"]) <= 0.02),
                     "conservation < 1e-6": bool(M.q_conservation_err.abs().max() < 1e-6),
                     "160 episodes per policy": bool(all((E.policy == p).sum() == 160 for p in ("final_qA", "ma_event", "ma_timer")))}
    res["solver_failures"] = {p: int(v) for p, v in M.groupby("policy").solver_failures.sum().items()}
    res["max_abs_conservation_err"] = float(M.q_conservation_err.abs().max())
    json.dump(res, open(out, "w"), indent=1)
    f = lambda d: "profit %+.2f%% [%+.2f, %+.2f], lost riders %+.1f%% [%+.1f, %+.1f]" % tuple(100 * x for x in (
        d["profit_rel"]["mean"], d["profit_rel"]["lo"], d["profit_rel"]["hi"], d["lost_rel"]["mean"], d["lost_rel"]["lo"], d["lost_rel"]["hi"]))
    print("machine:", res["machine"])
    print("call rate: event %.3f, timer %.3f" % (res["call_rate"]["ma_event"], res["call_rate"]["ma_timer"]))
    print("EVENT vs TIMER, all regimes:   ", f(c))
    print("               shift regimes: ", f(res["event_vs_timer_shift_regimes"]))
    print("               quiet regimes: ", f(res["event_vs_timer_quiet_regimes"]))
    print("vs central:", json.dumps(res["vs_central"]))
    print("bars:", json.dumps(res["bars"], indent=1)); print("sanity:", res["sanity"], "solver failures:", res["solver_failures"])
    print("VERDICT:", res["verdict"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "statistics/trigger.json")
