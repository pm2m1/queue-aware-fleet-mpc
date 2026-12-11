"""Shared statistics for v2 analyses. Episodes are paired by (scenario, seed): all policies saw the identical demand trace.
Per-step profit unit: US$ (RL4AMOD prices) per 3-minute step; episode = 49 decision steps (19:00-21:27)."""
import numpy as np, pandas as pd
from scipy import stats

UNITS = "US$ per 2.45-h episode (49 x 3-min steps, Brooklyn 19:00 start)"


def episodes(raw):
    r = raw if isinstance(raw, pd.DataFrame) else pd.read_csv(raw)
    if "voluntary_rejections" not in r: r = r.assign(voluntary_rejections=np.nan)
    e = r.groupby(["scenario", "policy", "seed"]).agg(
        profit=("profit", "sum"), revenue=("revenue", "sum"), pax_cost=("pax_cost", "sum"), reb_cost=("reb_cost", "sum"),
        served=("served", "sum"), requests=("requests", "sum"), served_A=("served_A", "sum"), req_A=("req_A", "sum"),
        empty_veh_steps=("reb_veh_steps", "sum"), vol_rej=("voluntary_rejections", "sum"), latency_ms=("latency_s", lambda s: 1000 * s.mean()),
        lat_p95_ms=("latency_s", lambda s: 1000 * s.quantile(.95))).reset_index()
    post = r[r.t >= 15].groupby(["scenario", "policy", "seed"]).agg(sA_post=("served_A", "sum"), rA_post=("req_A", "sum")).reset_index()
    e = e.merge(post, on=["scenario", "policy", "seed"])
    e["service"] = e.served / e.requests; e["rejections"] = e.requests - e.served
    e["service_A"] = e.served_A / e.req_A; e["service_A_post"] = e.sA_post / e.rA_post
    return e


def recovery(raw, ref="oracle_pf", t_s=15, frac=0.9):
    """Steps after the shock until the 3-step rolling served-in-affected-zones reaches frac x the reference policy's (same seed)."""
    r = raw if isinstance(raw, pd.DataFrame) else pd.read_csv(raw)
    if ref not in r.policy.unique(): return pd.DataFrame(columns=["scenario", "policy", "seed", "recovery_steps"])
    o = r[(r.policy == ref) & (r.t >= t_s)].set_index(["scenario", "seed", "t"]).served_A.sort_index()
    out = []
    for (sc, p, sd), g in r[r.t >= t_s].groupby(["scenario", "policy", "seed"]):
        s = g.set_index("t").served_A.rolling(3).mean(); ref_s = o.loc[(sc, sd)].rolling(3).mean().reindex(s.index)
        ok = (s >= frac * ref_s).values; k = next((i for i in range(2, len(ok)) if ok[i]), None)
        out.append(dict(scenario=sc, policy=p, seed=sd, recovery_steps=(k - 2) if k is not None else np.nan))
    return pd.DataFrame(out)


def paired(e, pol, ref, metric="profit", by_scenario=True, B=10000, seed=0):
    rows = []
    groups = e.scenario.unique() if by_scenario else ["ALL(mean over scenarios)"]
    for sc in groups:
        if by_scenario:
            a = e[(e.policy == pol) & (e.scenario == sc)].set_index("seed")[metric]
            b = e[(e.policy == ref) & (e.scenario == sc)].set_index("seed")[metric]
        else:   # per-seed average over scenarios -> one paired value per seed
            a = e[e.policy == pol].groupby("seed")[metric].mean(); b = e[e.policy == ref].groupby("seed")[metric].mean()
        d = (a - b.reindex(a.index)).dropna().values
        if len(d) < 2: continue
        n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n); tq = stats.t.ppf(.975, n - 1)
        bs = np.random.default_rng(seed).choice(d, (B, n)).mean(1)
        base = b.mean()
        rows.append(dict(scenario=sc, policy=pol, ref=ref, metric=metric, n=n, mean_diff=m, t_lo=m - tq * se, t_hi=m + tq * se,
                         boot_lo=np.quantile(bs, .025), boot_hi=np.quantile(bs, .975), p_two_sided=2 * stats.t.sf(abs(m / se), n - 1) if se > 0 else 0.0,
                         dz=m / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan, rel_pct=100 * m / abs(base) if metric == "profit" else np.nan,
                         win_rate=(d > 0).mean(), worst_seed_diff=d.min()))
    return pd.DataFrame(rows)


def holm(df, col="p_two_sided"):
    df = df.copy(); p = df[col].values; o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    df["p_holm"] = adj; return df
