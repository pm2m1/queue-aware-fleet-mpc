"""v2 episode runner (same simulator protocol as v1 run_rl4amod.py, see docs/REPRODUCTION.md).
  python experiments/run_v2.py --policies configs/policies_frozen.json[:name1,name2] --scenarios surge,... \
      --seeds 300-349 --out results/confirmatory/conf.csv [--city nyc_brooklyn] [--fleet-scale 1] [--shock-mag 1] [--diag]
Differences from v1: policies come from JSON specs (policies_v2.make_v2); LP is the vectorised v2 (exact parity);
zones for scenarios are chosen by a city-independent rule (demand rank); optional per-zone diagnostics."""
import argparse, os, sys, time, json, hashlib
import numpy as np, pandas as pd
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)
from simulator_patches.bridge import build_env, Arrays, draw_demand, install_demand, RL4AMOD
from policies.policies import greedy_match, Obs
from policies.policies_v2 import make_v2

T_SHOCK = 15


def zones_for(arr, tf):
    """Rule reproducing the v1 Brooklyn choice: rank zones by nominal departures over the episode.
    collapse = rank 1; surge = ranks 2 and 4; correlated = ranks 1-4. (Brooklyn -> surge [6,11], collapse [5], corr [5,6,12,11])"""
    r = list(np.argsort(-arr.zone_lam[:tf].sum(0)))
    return {"surge": [int(r[3]), int(r[1])], "collapse": [int(r[0])], "corr": [int(z) for z in r[:4]]}


def multiplier(kind, n, T, Z, mag=1.0, t_s=T_SHOCK):
    """Same scenario definitions as v1 bridge.multiplier; `mag` scales every shock deviation (1.0 = v1)."""
    m = np.ones((T, n)); mf = np.ones((T, n)); A, B = Z["surge"], Z["collapse"]
    s = lambda x: 1 + mag * (x - 1)
    if kind == "surge": m[t_s:, A] = s(3.0)
    elif kind == "collapse": m[t_s:, B] = max(0.02, s(0.25))
    elif kind == "drift":
        ramp = np.clip((np.arange(T) - 5) / (T - 5), 0, 1)
        for z in A: m[:, z] = 1 + mag * 2.0 * ramp
    elif kind == "shock_drift":
        m[t_s:, A[:1]] = s(3.0); ramp = np.clip((np.arange(T) - t_s) / (T - t_s), 0, 1)
        for z in A[1:]: m[:, z] = 1 + mag * 2.0 * ramp
    elif kind == "false_spike": m[t_s:t_s + 2, A] = s(4.0)
    elif kind == "wrong_forecast": mf[t_s:, A] = s(3.0)
    elif kind == "correlated": m[t_s:, Z["corr"]] = s(1.8)
    elif kind != "stationary": raise ValueError(kind)
    return m, mf


def affected(kind, Z):
    return {"collapse": Z["collapse"], "correlated": Z["corr"]}.get(kind, Z["surge"])


def run_episode(job):
    kind, seed, pname, spec, cfg = job
    os.chdir(RL4AMOD)
    env = build_env(cfg["city"], cfg["tstep"], cfg["tf"]); arr = Arrays(env); n = arr.n
    Z = zones_for(arr, cfg["tf"]) if cfg.get("zones") is None else cfg["zones"]
    m_real, m_prof = multiplier(kind, n, arr.Tm, Z, cfg.get("shock_mag", 1.0))
    D = draw_demand(arr, m_real, seed); prof = arr.lam * m_prof[:, :, None]
    env.reset_old()
    if cfg.get("fleet_scale", 1.0) != 1.0:
        for i in range(n): env.acc[i][0] = int(round(env.acc[i][0] * cfg["fleet_scale"]))
    install_demand(env, arr, D)
    fleet0 = sum(env.acc[i][0] for i in range(n))
    pol = make_v2(spec, seed=1_000_000 + seed); A = affected(kind, Z)
    H = spec.get("H", 10) if spec["kind"] == "mpc" else 10
    rows, diag = [], []; vc = 0.0; vs = 0.0; lat = []; done = False
    while not done:
        t = env.time
        acc = np.array([env.acc[i][t] for i in range(n)], float)
        dacc = np.array([[env.dacc[i][t + k] for i in range(n)] for k in range(H + 1)])
        o = Obs(t, acc, dacc, D[t], D[:t + 1].sum(2), prof, arr,
                future=D[t:t + H] if spec.get("est") == "oracle" else None, true_cp=None)
        s0 = time.perf_counter()
        if pol.joint: pax, reb = pol.plan(env, o)
        else: pax = greedy_match(acc, D[t], arr.price[t]); reb = None
        env.pax_step(paxAction=[float(pax[i, j]) for (i, j) in env.edges], CPLEXPATH="None")
        rebA = pol.rebalance(env, o) if reb is None else [float(reb[i, j]) if i != j else 0.0 for (i, j) in env.edges]
        lat.append(time.perf_counter() - s0)
        served = np.zeros((n, n))
        for k, (i, j) in enumerate(env.edges):
            if env.paxAction[k] > 1e-3 and (i, j) in env.demand and t in env.demand[i, j]: served[i, j] = env.paxAction[k]
        vs = max(vs, float((served - D[t]).max()))
        idle_after = np.array([env.acc[i][t + 1] for i in range(n)])        # idle after matching, before rebalancing
        rev = float((served * arr.price[t]).sum()); pc = float((served * arr.dt[t]).sum() * arr.beta)
        _, _, done, info = env.reb_step(rebA)
        rebflow = np.zeros((n, n))
        for k, (i, j) in enumerate(env.edges):
            if (i, j) in env.G.edges: rebflow[i, j] = env.rebAction[k]
        rc = float(info["rebalancing_cost"]); evs = float((rebflow * arr.rt[t]).sum())
        idle = sum(env.acc[i][t + 1] for i in range(n)); transit = sum(v for i in range(n) for tt, v in env.dacc[i].items() if tt >= t + 1)
        vc = max(vc, abs(idle + transit - fleet0))
        unserved = D[t].sum(1) - served.sum(1)
        vol_rej = float(np.minimum(unserved, idle_after).sum())               # requests refused while idle cars sat in the same zone
        rows.append(dict(scenario=kind, seed=seed, policy=pname, t=t, requests=float(D[t].sum()), served=float(served.sum()),
                         req_A=float(D[t][A].sum()), served_A=float(served[A].sum()), revenue=rev, pax_cost=pc, reb_cost=rc,
                         reb_veh_steps=evs, profit=rev - pc - rc, idle=idle, transit=transit, voluntary_rejections=vol_rej,
                         latency_s=lat[-1]))
        if cfg.get("diag"):
            th = pol.theta(o) if hasattr(pol, "theta") else np.ones(n)
            for i in range(n):
                diag.append(dict(scenario=kind, seed=seed, policy=pname, t=t, zone=i, requests=float(D[t, i].sum()),
                                 expected_profile=float(prof[t, i].sum()), true_rate=float((arr.lam[t, i] * m_real[t, i]).sum()),
                                 theta=float(th[i]), served=float(served[i].sum()), idle_after_match=float(idle_after[i]),
                                 reb_out=float(rebflow[i].sum()), reb_in=float(rebflow[:, i].sum()), unserved=float(unserved[i])))
    meta = dict(scenario=kind, seed=seed, policy=pname, spec=json.dumps(spec), fleet=fleet0, max_conserv_err=vc, max_service_excess=vs,
                solver_failures=getattr(pol, "fail", 0), mean_latency_ms=1000 * np.mean(lat), p95_latency_ms=1000 * np.quantile(lat, .95),
                n_alarms=len(getattr(pol, "alarms", [])), zones=json.dumps(Z))
    return rows, meta, diag


def seeds(s):
    out = []
    for part in s.split(","):
        a, b = (part.split("-") + [part])[:2]; out += list(range(int(a), int(b) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", required=True); ap.add_argument("--scenarios", required=True); ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--city", default="nyc_brooklyn"); ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--fleet-scale", type=float, default=1.0); ap.add_argument("--shock-mag", type=float, default=1.0); ap.add_argument("--diag", action="store_true")
    ap.add_argument("--tf", type=int, default=50); ap.add_argument("--tstep", type=int, default=3)
    a = ap.parse_args()
    f, _, names = a.policies.partition(":")
    specs = json.load(open(f)); names = names.split(",") if names else list(specs)
    cfg = dict(city=a.city, tstep=a.tstep, tf=a.tf, fleet_scale=a.fleet_scale, shock_mag=a.shock_mag, diag=a.diag)
    jobs = [(k, s, p, specs[p], cfg) for k in a.scenarios.split(",") for s in seeds(a.seeds) for p in names]
    out = os.path.abspath(a.out); os.makedirs(os.path.dirname(out), exist_ok=True)
    t0 = time.time(); R, M, Dg = [], [], []
    with Pool(a.jobs) as pool:
        for i, (r, m, d) in enumerate(pool.imap_unordered(run_episode, jobs, chunksize=1)):
            R += r; M.append(m); Dg += d
            if (i + 1) % 50 == 0: print(f"{i+1}/{len(jobs)} episodes {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(R).to_csv(out, index=False); pd.DataFrame(M).to_csv(out.replace(".csv", "_meta.csv"), index=False)
    if Dg: pd.DataFrame(Dg).to_csv(out.replace(".csv", "_diag.csv.gz"), index=False)
    files = ["simulator_patches/bridge.py", "policies/mpc_lp_v2.py", "policies/policies_v2.py", "policies/policies.py", "detector/detectors.py", "experiments/run_v2.py"]
    man = dict(argv=sys.argv, cfg=cfg, specs={p: specs[p] for p in names}, n_episodes=len(jobs), wall_s=round(time.time() - t0, 1),
               code_sha256={x: hashlib.sha256(open(os.path.join(ROOT, x), "rb").read()).hexdigest()[:16] for x in files},
               policy_file_sha256=hashlib.sha256(open(f, "rb").read()).hexdigest()[:16])
    json.dump(man, open(out.replace(".csv", "_manifest.json"), "w"), indent=1)
    print("done", len(jobs), "episodes", round(time.time() - t0), "s ->", out)


if __name__ == "__main__":
    main()
