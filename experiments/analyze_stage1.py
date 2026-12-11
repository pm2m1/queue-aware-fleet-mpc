"""Stage-1 screening analysis (dev seeds 20-24): every candidate vs its closest strong baseline.
Writes statistics/stage1_*.csv and prints the screening leaderboard."""
import os, sys, json, glob, numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, ROOT)
from experiments.stats_v2 import episodes, paired
OUT = os.path.join(ROOT, "statistics"); os.makedirs(OUT, exist_ok=True)


def load(pattern):
    fs = [f for f in sorted(glob.glob(os.path.join(ROOT, pattern))) if not f.endswith(("_meta.csv",))]
    r = pd.concat([pd.read_csv(f) for f in fs]); m = pd.concat([pd.read_csv(f.replace(".csv", "_meta.csv")) for f in fs])
    return r, m


def zone_metrics(m, min_req=30):
    rows = []
    for _, x in m.iterrows():
        rq = np.array(json.loads(x.req_by_zone)); sv = np.array(json.loads(x.srv_by_zone)); k = rq >= min_req
        sr = sv[k] / rq[k]; sys_sr = sv.sum() / rq.sum()
        rows.append(dict(scenario=x.scenario, policy=x.policy, seed=x.seed, worst_zone_service=sr.min(),
                         max_deprivation=(sys_sr - sr).max(), jain=(sr.sum() ** 2) / (len(sr) * (sr ** 2).sum()),
                         p95_ms=x.p95_latency_ms, fails=x.solver_failures,
                         **{c: x[c] for c in ["floor_binding_steps", "H_mean", "extra_solve_s", "msgs", "rounds_mean", "gate_reactive_frac",
                                              "wait_mean_min", "wait_p95_min", "q_abandoned", "q_served"] if c in x}))
    return pd.DataFrame(rows)


def screen(r, m, cands, refs, tag):
    e = episodes(r).merge(zone_metrics(m), on=["scenario", "policy", "seed"])
    e.to_csv(os.path.join(OUT, f"stage1_{tag}_episodes.csv"), index=False)
    agg = e.groupby("policy").agg(profit=("profit", "mean"), service=("service", "mean"), service_A=("service_A", "mean"),
                                  worst_zone=("worst_zone_service", "mean"), max_depriv=("max_deprivation", "mean"), jain=("jain", "mean"),
                                  reb_cost=("reb_cost", "mean"), p95_ms=("p95_ms", "max"), fails=("fails", "sum"))
    extra = [c for c in ["floor_binding_steps", "H_mean", "extra_solve_s", "msgs", "rounds_mean", "gate_reactive_frac", "wait_mean_min", "wait_p95_min", "q_abandoned"] if c in e]
    if extra: agg = agg.join(e.groupby("policy")[extra].mean())
    rows = []
    for c in cands:
        for ref in refs:
            if c == ref or c not in e.policy.unique() or ref not in e.policy.unique(): continue
            for met in ["profit", "service_A", "service", "worst_zone_service"]:
                p = paired(e, c, ref, met, by_scenario=False).iloc[0]
                rows.append(dict(candidate=c, ref=ref, metric=met, diff=p.mean_diff, lo=p.t_lo, hi=p.t_hi))
            ps = paired(e, c, ref, "profit")
            rows.append(dict(candidate=c, ref=ref, metric="worst_scenario_profit_diff", diff=ps.mean_diff.min(), lo=np.nan, hi=np.nan,
                             note=ps.loc[ps.mean_diff.idxmin(), "scenario"]))
    d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, f"stage1_{tag}_paired.csv"), index=False); agg.to_csv(os.path.join(OUT, f"stage1_{tag}_agg.csv"))
    return agg, d


if __name__ == "__main__":
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
    r, m = load("raw_results/stage1/s1_chunk*.csv")
    agg, d = screen(r, m, sorted(r.policy.unique()), ["cusum_smpc", "cusum_sw10", "cusum_sw30", "reactive"], "main")
    print(agg.round(3).sort_values("profit", ascending=False).to_string())
    x = d[d.ref == "cusum_smpc"].pivot_table(index="candidate", columns="metric", values="diff").round(3)
    print(x.to_string())
    if glob.glob(os.path.join(ROOT, "raw_results/stage1/s1_queue*.csv")):
        rq, mq = load("raw_results/stage1/s1_queue*.csv")
        for p_ in sorted(mq.queue_p.unique()) if "queue_p" in mq else [None]:
            pass
        aq, dq = screen(rq, mq, sorted(rq.policy.unique()), ["q_cusum_smpc", "q_cusum_sw30", "q_reactive"], "queue")
        print(aq.round(3).to_string()); print(dq[dq.ref == "q_cusum_smpc"].pivot_table(index="candidate", columns="metric", values="diff").round(3).to_string())
