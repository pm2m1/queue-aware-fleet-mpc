"""Independent recomputation of the v1 memo numbers straight from raw per-step CSVs.
Does NOT import v1 analyze.py. Uses paired t-intervals (vs v1's bootstrap) as a cross-check."""
import sys, json, numpy as np, pandas as pd
from scipy import stats
REF = sys.argv[1]; OUT = sys.argv[2]
def ep(f):
    r = pd.read_csv(f)
    return r.groupby(["scenario","policy","seed"]).agg(profit=("profit","sum"), served=("served","sum"), req=("requests","sum"),
        sA=("served_A","sum"), rA=("req_A","sum"), reb=("reb_cost","sum"), lat=("latency_s","mean")).reset_index().assign(
        sr=lambda d: d.served/d.req, srA=lambda d: d.sA/d.rA)
def pair(e, pol, ref, sc):
    a = e[(e.policy==pol)&(e.scenario==sc)].set_index("seed").profit; b = e[(e.policy==ref)&(e.scenario==sc)].set_index("seed").profit
    d = (a-b.reindex(a.index)).dropna(); m=d.mean(); h=stats.t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
    return round(m), round(m-h), round(m+h), len(d)
out = {}
g = ep(f"{REF}/results/raw/gate_b.csv")
out["gateB_surge"] = g[g.scenario=="surge"].groupby("policy")[["profit","sr","srA"]].mean().round(4).to_dict("index")
m = ep(f"{REF}/results/raw/main_test.csv"); mm = pd.read_csv(f"{REF}/results/raw/main_test_meta.csv")
pm = m[m.policy=="mpc_point"].set_index(["scenario","seed"]).profit
m["rel"] = 100*(m.profit - pm.reindex(pd.MultiIndex.from_frame(m[["scenario","seed"]])).values)/pm.groupby("scenario").transform("mean").reindex(pd.MultiIndex.from_frame(m[["scenario","seed"]])).values
out["main_rel_pct_vs_point"] = m.groupby(["scenario","policy"]).rel.mean().round(1).unstack().to_dict()
c = ep(f"{REF}/results/raw/confirm_fresh.csv"); cm = pd.read_csv(f"{REF}/results/raw/confirm_fresh_meta.csv")
out["confirm_bocpd_smpc_vs"] = {ref: {sc: pair(c,"abl_no_horizon",ref,sc) for sc in sorted(c.scenario.unique())} for ref in ["mpc_point","cusum_mpc","cusum_smpc","smpc"]}
a = ep(f"{REF}/results/raw/ablation_test.csv")
out["ablation_vs_full_pct"] = {p: {sc: round(100*pair(a,p,"bocpd_full",sc)[0]/a[(a.policy=="bocpd_full")&(a.scenario==sc)].profit.mean(),1) for sc in sorted(a.scenario.unique())} for p in sorted(a.policy.unique()) if p!="bocpd_full"}
metas = pd.concat([mm, cm, pd.read_csv(f"{REF}/results/raw/ablation_test_meta.csv")])
out["integrity"] = dict(episodes=len(metas), max_conserv=float(metas.max_conserv_err.max()), max_service_excess=float(metas.max_service_excess.max()),
                        solver_failures=int(metas.solver_failures.sum()), p95_ms_max_by_policy=metas.groupby("policy").p95_latency_ms.max().round(0).to_dict())
json.dump(out, open(OUT,"w"), indent=1, default=str); print(json.dumps(out, indent=1, default=str)[:6000])
