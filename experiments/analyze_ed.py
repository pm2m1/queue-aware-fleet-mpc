"""Analysis for the equal-distribution baseline check, exactly per decisions/ed_plan.md.
usage: python experiments/analyze_ed.py OUT.json
New runs: raw_results/ed/ed_* (ed + reactive). Stored: raw_results/fix1r/fresh_* (final_qA, reactive), same seeds 1400-1419.
Unit = seed (mean over the 8 regimes). Two-sided 95% paired t-intervals."""
import sys, os, json, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_fix1r import load, ci

def main(out):
    N = load("raw_results/ed/ed"); S = load("raw_results/fix1r/fresh")
    res = {"n_new_episodes": int(len(N)), "scenarios": sorted(N.scenario.unique()), "n_seeds": int(N.seed.nunique())}
    # sanity 1: re-run reactive reproduces the stored reactive exactly
    k = ["scenario", "seed"]
    rr = N[N.policy == "reactive"].merge(S[S.policy == "reactive"], on=k, suffixes=("_new", "_old"))
    res["reactive_repro_n"] = int(len(rr))
    res["reactive_repro_max_abs_diff_profit"] = float((rr.profit_new - rr.profit_old).abs().max())
    res["reactive_repro_max_abs_diff_lost"] = float((rr.q_abandoned_new - rr.q_abandoned_old).abs().max())
    M = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("raw_results/ed/ed_*_meta.csv"))], ignore_index=True)
    res["max_abs_conservation_err"] = float(M.q_conservation_err.abs().max())
    res["reb_lp_failures"] = {k_: int(v) for k_, v in M.groupby("policy").reb_lp_failures.sum().items()}
    res["reb_lp_failure_step_frac"] = {k_: float(v / 50) for k_, v in M.groupby("policy").reb_lp_failures.mean().items()}
    E = pd.concat([N[N.policy.isin(["ed", "ed_fluid"])], S[S.policy.isin(["final_qA", "reactive"])]], ignore_index=True)
    P = E.pivot_table(index=k, columns="policy", values="profit"); L = E.pivot_table(index=k, columns="policy", values="q_abandoned")
    def cmp(Pm, Lm, a, b):
        dp = (Pm[a] - Pm[b]).groupby("seed").mean(); dl = (Lm[a] - Lm[b]).groupby("seed").mean()
        bp = Pm[b].groupby("seed").mean().mean(); bl = Lm[b].groupby("seed").mean().mean()
        cp, cl = ci(dp), ci(dl)
        return dict(profit_abs=cp, lost_abs=cl, profit_rel={x: cp[x] / bp for x in ("mean", "lo", "hi")},
                    lost_rel={x: cl[x] / bl for x in ("mean", "lo", "hi")})
    res["means"] = {p: dict(profit=float(P[p].mean()), lost=float(L[p].mean())) for p in P.columns}
    res["central_vs_ed_fluid"] = cmp(P, L, "final_qA", "ed_fluid")
    res["central_vs_ed_verbatim"] = cmp(P, L, "final_qA", "ed")
    Ps, Ls = P.xs("surge", level="scenario"), L.xs("surge", level="scenario")
    dp = Ps.final_qA - Ps.ed_fluid; dl = Ls.final_qA - Ls.ed_fluid; cp, cl = ci(dp), ci(dl)
    res["central_vs_ed_fluid_surge"] = dict(profit_abs=cp, lost_abs=cl, profit_rel=cp["mean"] / Ps.ed_fluid.mean(), lost_rel=cl["mean"] / Ls.ed_fluid.mean())
    res["ed_fluid_vs_reactive"] = cmp(P, L, "ed_fluid", "reactive")
    res["by_regime"] = {sc: dict(profit_rel=float(P.xs(sc, level="scenario").final_qA.mean() / P.xs(sc, level="scenario").ed_fluid.mean() - 1),
                                 lost_rel=float(L.xs(sc, level="scenario").final_qA.mean() / L.xs(sc, level="scenario").ed_fluid.mean() - 1))
                        for sc in sorted(E.scenario.unique())}
    c, s = res["central_vs_ed_fluid"], res["central_vs_ed_fluid_surge"]
    res["bars"] = {"ED-1 central vs ed_fluid, 8 regimes: profit lower CI > 0": bool(c["profit_abs"]["lo"] > 0),
                   "ED-2 central vs ed_fluid, 8 regimes: lost-rider upper CI < 0": bool(c["lost_abs"]["hi"] < 0),
                   "ED-3 central vs ed_fluid, surge: profit lower CI > 0": bool(s["profit_abs"]["lo"] > 0)}
    res["sanity"] = {"reactive reproduces stored (max diff < 1e-6), 160 episodes": bool(res["reactive_repro_n"] == 160 and
                         res["reactive_repro_max_abs_diff_profit"] < 1e-6 and res["reactive_repro_max_abs_diff_lost"] < 1e-6),
                     "conservation < 1e-6": bool(res["max_abs_conservation_err"] < 1e-6)}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("means", "bars", "sanity", "by_regime", "reactive_repro_max_abs_diff_profit", "max_abs_conservation_err", "reb_lp_failures", "reb_lp_failure_step_frac")}, indent=1))
    print("central vs ed_fluid: profit %+.1f%% [%+.1f,%+.1f], lost %+.1f%% [%+.1f,%+.1f]" % tuple(100 * x for x in (
        c["profit_rel"]["mean"], c["profit_rel"]["lo"], c["profit_rel"]["hi"], c["lost_rel"]["mean"], c["lost_rel"]["lo"], c["lost_rel"]["hi"])))
    print("surge: profit %+.1f%%, lost %+.1f%%" % (100 * s["profit_rel"], 100 * s["lost_rel"]))

if __name__ == "__main__":
    main(sys.argv[1])

