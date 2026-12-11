"""Stage-4 confirmatory analysis exactly as preregistered in decisions/preregistration_stage4.md (hash in preregistration_stage4.sha256).
Unit = seed (mean over scenarios). Co-primary endpoints at 97.5% two-sided (Bonferroni). Secondaries with Holm across S1-S4."""
import os, sys, json, glob, numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, ROOT)
from experiments.analyze_stage1 import zone_metrics
from experiments.stats_v2 import episodes
OUT = os.path.join(ROOT, "statistics")


def load(pat):
    fs = [f for f in sorted(glob.glob(os.path.join(ROOT, pat))) if not f.endswith("_meta.csv")]
    if not fs: return None
    r = pd.concat([pd.read_csv(f) for f in fs]); m = pd.concat([pd.read_csv(f.replace(".csv", "_meta.csv")) for f in fs])
    e = episodes(r).merge(zone_metrics(m), on=["scenario", "policy", "seed"])
    e = e.merge(m[["scenario", "policy", "seed", "solver_failures", "max_conserv_err"] + [c for c in ["q_conservation_err"] if c in m]], on=["scenario", "policy", "seed"])
    return e


def seed_diff(e, a, b, met):
    s = e.pivot_table(index=["seed", "scenario"], columns="policy", values=met)[[a, b]].dropna()
    n_s = s.groupby("seed").size(); s = s.groupby("seed").mean()
    return s[a] - s[b], s[b], n_s


def ci(d, level):
    n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n); q = stats.t.ppf(1 - (1 - level) / 2, n - 1)
    p = 2 * stats.t.sf(abs(m / se), n - 1) if se > 0 else 0.0
    return m, m - q * se, m + q * se, p, n


def integrity(e, pols):
    x = e[e.policy.isin(pols)]
    return dict(solver_failures=int(x.solver_failures.sum()), max_vehicle_conservation_err=float(x.max_conserv_err.max()),
                max_passenger_conservation_err=float(x.q_conservation_err.abs().max()) if "q_conservation_err" in x else None,
                episodes=int(len(x)))


def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(o): run = max(run, min(1, (m - k) * ps[i])); adj[i] = run
    return adj


res = {}; rows = []; byscen = []
# PRIMARY
e = load("raw_results/confirm/c_queue_*.csv")
if e is not None and {"q_qmpc_wc4", "q_cusum_smpc"} <= set(e.policy):
    C, R = "q_qmpc_wc4", "q_cusum_smpc"
    d, ref, n_s = seed_diff(e, C, R, "q_abandoned"); m, lo, hi, p, n = ci(d, 0.975); base = ref.mean()
    P1 = dict(endpoint="P1 abandonment rel. change", mean_rel=m / base, lo_rel=lo / base, hi_rel=hi / base, p=p, n_seeds=n,
              scen_per_seed=int(n_s.min()), PASS=bool(m / base <= -0.05 and hi < 0))
    d, ref, _ = seed_diff(e, C, R, "profit"); m, lo, hi, p, n = ci(d, 0.975); base = ref.mean()
    P2 = dict(endpoint="P2 profit non-inferiority", mean=m, lo=lo, hi=hi, margin=-0.005 * base, mean_rel=m / base, p=p, n_seeds=n, PASS=bool(lo >= -0.005 * base))
    extra = {}
    for met in ["wait_mean_min", "service", "worst_zone_service", "service_A"]:
        d, ref, _ = seed_diff(e, C, R, met); mm, l2, h2, pp, _ = ci(d, 0.95); extra[met] = dict(mean=mm, lo=l2, hi=h2, ref=ref.mean())
    res["primary"] = dict(P1=P1, P2=P2, PASS=bool(P1["PASS"] and P2["PASS"]), descriptive=extra, integrity=integrity(e, [C, R]))
    rows += [dict(label="P1 Δ abandonment (%)", mean_diff=100 * P1["mean_rel"], lo=100 * P1["lo_rel"], hi=100 * P1["hi_rel"], threshold=-5.0),
             dict(label="P2 Δ profit (%)", mean_diff=100 * P2["mean_rel"], lo=100 * P2["lo"] / (P2["margin"] / -0.005), hi=100 * P2["hi"] / (P2["margin"] / -0.005), threshold=-0.5)]
    for met in ["q_abandoned", "profit"]:
        g = e.pivot_table(index=["scenario", "seed"], columns="policy", values=met)
        for sc, x in g.groupby(level=0): byscen.append(dict(contrast=f"qMPC-wc4 vs CUSUM-SMPC: {met}", scenario=sc, mean_diff=(x[C] - x[R]).mean()))
    sec = {}
    if "q_sw10" in set(e.policy):
        s1 = {}
        for met in ["profit", "q_abandoned"]:
            d, ref, _ = seed_diff(e, C, "q_sw10", met); s1[met] = dict(zip(["mean", "lo", "hi", "p", "n"], ci(d, 0.95)))
        s1["dominates"] = bool(s1["profit"]["lo"] > 0 and s1["q_abandoned"]["hi"] < 0); s1["p_min"] = max(s1["profit"]["p"], s1["q_abandoned"]["p"])
        sec["S1_vs_sw10"] = s1
    res["secondary"] = sec
# S2 robustness p=0.6
e2 = load("raw_results/confirm/r_queue_p06*.csv")
if e2 is not None:
    s2 = {"integrity": integrity(e2, list(e2.policy.unique()))}
    for C in [p for p in ["q_qmpc_wc4", "q_qmpc_wc4_pplan06"] if p in set(e2.policy)]:
        x = {}
        for met in ["q_abandoned", "profit"]:
            d, ref, _ = seed_diff(e2, C, "q_cusum_smpc", met); m, lo, hi, p, n = ci(d, 0.95); x[met] = dict(mean=m, lo=lo, hi=hi, p=p, n=n, rel=m / ref.mean())
        x["direction_holds"] = bool(x["q_abandoned"]["mean"] < 0 and x["profit"]["rel"] >= -0.005); s2[C] = x
        for met in ["q_abandoned", "profit"]:
            g = e2.pivot_table(index=["scenario", "seed"], columns="policy", values=met)
            for sc, xx in g.groupby(level=0): byscen.append(dict(contrast=f"p=0.6 {C}: {met}", scenario=sc, mean_diff=(xx[C] - xx["q_cusum_smpc"]).mean()))
    res.setdefault("secondary", {})["S2_robust_p06"] = s2
# S3 Shenzhen
e3 = load("raw_results/confirm/sz_queue*.csv")
if e3 is not None:
    s3 = {"integrity": integrity(e3, list(e3.policy.unique()))}
    for met in ["q_abandoned", "profit"]:
        d, ref, _ = seed_diff(e3, "q_qmpc_wc4", "q_cusum_smpc", met); m, lo, hi, p, n = ci(d, 0.95); s3[met] = dict(mean=m, lo=lo, hi=hi, p=p, n=n, rel=m / ref.mean())
        g = e3.pivot_table(index=["scenario", "seed"], columns="policy", values=met)
        for sc, xx in g.groupby(level=0): byscen.append(dict(contrast=f"Shenzhen qMPC-wc4: {met}", scenario=sc, mean_diff=(xx["q_qmpc_wc4"] - xx["q_cusum_smpc"]).mean()))
    s3["same_sign"] = bool(s3["q_abandoned"]["mean"] < 0 and s3["profit"]["rel"] >= -0.005)
    res.setdefault("secondary", {})["S3_shenzhen"] = s3
# S4 FairDebt
e4 = load("raw_results/confirm/c_fair*.csv")
if e4 is not None:
    s4 = {"integrity": integrity(e4, list(e4.policy.unique()))}
    for met in ["worst_zone_service", "max_deprivation", "profit", "service_A"]:
        d, ref, _ = seed_diff(e4, "fairdebt_l60", "sw7.5", met); m, lo, hi, p, n = ci(d, 0.95); s4[met] = dict(mean=m, lo=lo, hi=hi, p=p, n=n, rel=m / ref.mean())
    s4["PASS"] = bool(s4["worst_zone_service"]["mean"] >= 0.02 and s4["max_deprivation"]["mean"] <= -0.02 and s4["profit"]["rel"] >= -0.01)
    rows.append(dict(label="S4 FairDebt Δ worst-zone (pp)", mean_diff=100 * s4["worst_zone_service"]["mean"], lo=100 * s4["worst_zone_service"]["lo"], hi=100 * s4["worst_zone_service"]["hi"], threshold=2.0))
    res.setdefault("secondary", {})["S4_fairdebt"] = s4
# Holm across available secondaries (p-value of the key endpoint of each)
sec = res.get("secondary", {}); keys, ps = [], []
for k, v in sec.items():
    if k == "S1_vs_sw10": keys.append(k); ps.append(v["p_min"])
    if k == "S2_robust_p06" and "q_qmpc_wc4" in v: keys.append(k); ps.append(v["q_qmpc_wc4"]["q_abandoned"]["p"])
    if k == "S3_shenzhen": keys.append(k); ps.append(v["q_abandoned"]["p"])
    if k == "S4_fairdebt": keys.append(k); ps.append(v["worst_zone_service"]["p"])
if ps:
    for k, a in zip(keys, holm(np.array(ps))): sec[k]["holm_p"] = float(a)
json.dump(res, open(os.path.join(OUT, "confirm_results.json"), "w"), indent=1, default=float)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "confirm_primary.csv"), index=False)
pd.DataFrame(byscen).to_csv(os.path.join(OUT, "confirm_by_scenario.csv"), index=False)
print(json.dumps(res, indent=1, default=lambda x: round(float(x), 4)))
