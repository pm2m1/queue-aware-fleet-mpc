"""run_v9 = run_v8 + optional deadline-style abandonment (--queue-deadline D): an unserved rider of age a leaves for sure
when a >= D-1 (so a rider can be served at ages 0..D-1, i.e. waits at most (D-1) steps) and never before. Requires --queue-p
(queue on); with D > 0 the geometric rate is NOT used for abandonment. D = 0 reproduces run_v8 exactly.
"""
"""v8 runner (2026-11-19) = run_v5 with policies_v8 (price-guided zone agents). v5 docstring follows.
v5 runner = run_v4 + zone-agent policies (policies_v5) + teacher/DAgger buffer saving (spec key save_dir) + agent latency.
v4 docstring follows.
v4 runner = run_v3 + add-on policies (policies_v4) + optional BALKING (--balk-kappa k): an arriving rider at origin i
never requests with prob b_i = 1-exp(-k*W_i), W_i = waiting riders / max(idle vehicles,1) at i (queue env only). Policies then
observe only non-balked arrivals (in Deff and in the arrival history). Balked riders are lost and counted in q_balked.
v3 docstring follows.
v3 runner = v2 runner protocol (same simulator, same demand traces, same scenario definitions) + :
  * policies from policies_v3.make_v3 (all v2 specs still valid)
  * per-zone requests/served stored per episode (fairness + worst-zone metrics)
  * policy diagnostics in meta (floor binding, horizon used, extra solve time, auction messages/rounds, gate choices)
  * OPTIONAL queue environment (--queue-p p): fluid FIFO passenger backlog per OD with geometric abandonment p per
    3-min step; waiting requests are offered again (same price). Policies observe arrivals+backlog as current requests.
    This is an ENVIRONMENT change: results with --queue-p are not comparable to results without it.
usage: python experiments/run_v3.py --policies FILE[:a,b] --scenarios ... --seeds 20-24 --out results.csv [--city ..] [--queue-p 0.3]"""
import argparse, os, sys, time, json, hashlib
import numpy as np, pandas as pd
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)
from simulator_patches.bridge import build_env, Arrays, draw_demand, install_demand, RL4AMOD
from policies.policies import greedy_match, Obs
from policies.policies_v5 import save_buffer
from policies.policies_v8 import make_v8 as make_v3
from experiments.run_v2 import zones_for, multiplier as _multiplier_v2, affected as _affected_v2, seeds


def multiplier(kind, n, T, Z, mag=1.0):
    """v2 scenarios, plus 'long_mixed' for the 12-hour day (city nyc_brooklyn_long12h, tf=240): several shifts in one run.
    surge in Z['surge'] x3 for t in [30,70); collapse of Z['collapse'] to x0.25 for [90,130); false spike x4 in Z['surge'] at 150-151;
    drift of Z['corr'] ramping 1 -> 2 over [170,240). The forecast profile is the unshifted one (shifts are unanticipated)."""
    if kind != "long_mixed": return _multiplier_v2(kind, n, T, Z, mag)
    m = np.ones((T, n)); mf = np.ones((T, n))
    m[30:70, Z["surge"]] = 3.0; m[90:130, Z["collapse"]] = 0.25; m[150:152, Z["surge"]] = 4.0
    ramp = np.clip((np.arange(T) - 170) / 70.0, 0, 1)
    for z in Z["corr"]: m[:, z] = m[:, z] * (1 + ramp)
    return m, mf


def affected(kind, Z):
    return Z["surge"] if kind == "long_mixed" else _affected_v2(kind, Z)

AMAX = 40


def run_episode(job):
    kind, seed, pname, spec, cfg = job
    os.chdir(RL4AMOD)
    env = build_env(cfg["city"], cfg["tstep"], cfg["tf"]); arr = Arrays(env); n = arr.n
    Z = zones_for(arr, cfg["tf"])
    m_real, m_prof = multiplier(kind, n, arr.Tm, Z, cfg.get("shock_mag", 1.0))
    D = draw_demand(arr, m_real, seed); prof = arr.lam * m_prof[:, :, None]
    env.reset_old()
    if cfg.get("fleet_scale", 1.0) != 1.0:
        for i in range(n): env.acc[i][0] = int(round(env.acc[i][0] * cfg["fleet_scale"]))
    install_demand(env, arr, D)
    fleet0 = sum(env.acc[i][0] for i in range(n))
    pol = make_v3(spec, seed=1_000_000 + seed); A = affected(kind, Z)
    H = int(spec.get("H", 10)) if spec.get("kind") in ("mpc", "queue_mpc") else 10
    if spec.get("kind") == "mpc" and spec.get("horizon_rule") == "travel": H = int(spec.get("h_max", 30))
    if spec.get("kind") == "riskgate": H = int(spec["mpc_spec"].get("H", 20))
    qp = cfg.get("queue_p")
    Q = np.zeros((AMAX + 1, n, n))                                     # Q[a] = waiting passengers of age a steps, a=1..AMAX (queue env)
    wait_hist = np.zeros(AMAX + 1); abandoned = 0.0; arrivals = 0.0
    rows = []; vc = 0.0; vs = 0.0; lat = []; done = False; reb_fail = 0
    bk = float(cfg.get("balk_kappa") or 0.0); balked = 0.0; Yobs = D.sum(2).copy()
    req_z = np.zeros(n); srv_z = np.zeros(n)
    while not done:
        t = env.time
        Dobs_t = D[t]
        if qp is not None and bk > 0:
            Wz = Q.sum(0).sum(1) / np.maximum(np.array([env.acc[i][t] for i in range(n)], float), 1.0)
            Dobs_t = D[t] * np.exp(-bk * Wz)[:, None]; balked += float((D[t] - Dobs_t).sum())
        Yobs[t] = Dobs_t.sum(1)
        Deff = Dobs_t + (Q.sum(0) if qp is not None else 0.0)
        if qp is not None:
            for (i, j) in arr.od: env.demand[i, j][t] = Deff[i, j]
        acc = np.array([env.acc[i][t] for i in range(n)], float)
        dacc = np.array([[env.dacc[i][t + k] for i in range(n)] for k in range(max(H, 31) + 1)])
        o = Obs(t, acc, dacc, Deff, Yobs[:t + 1], prof, arr,
                future=D[t:t + H] if spec.get("est") == "oracle" else None, true_cp=None)
        s0 = time.perf_counter()
        if pol.joint: pax, reb = pol.plan(env, o)
        else: pax = greedy_match(acc, Deff, arr.price[t]); reb = None
        env.pax_step(paxAction=[float(pax[i, j]) for (i, j) in env.edges], CPLEXPATH="None")
        rebA = pol.rebalance(env, o) if reb is None else [float(reb[i, j]) if i != j else 0.0 for (i, j) in env.edges]
        if rebA is None:                                               # rule-based rebalancing LP infeasible -> no moves, counted
            rebA = [0.0] * len(env.edges); reb_fail += 1
        lat.append(time.perf_counter() - s0)
        served = np.zeros((n, n))
        for k, (i, j) in enumerate(env.edges):
            if env.paxAction[k] > 1e-3 and (i, j) in env.demand and t in env.demand[i, j]: served[i, j] = env.paxAction[k]
        vs = max(vs, float((served - Deff).max()))
        rev = float((served * arr.price[t]).sum()); pc = float((served * arr.dt[t]).sum() * arr.beta)
        idle_after = np.array([env.acc[i][t + 1] for i in range(n)])
        _, _, done, info = env.reb_step(rebA)
        rebflow = np.zeros((n, n))
        for k, (i, j) in enumerate(env.edges):
            if (i, j) in env.G.edges: rebflow[i, j] = env.rebAction[k]
        rc = float(info["rebalancing_cost"]); evs = float((rebflow * arr.rt[t]).sum())
        idle = sum(env.acc[i][t + 1] for i in range(n)); transit = sum(v for i in range(n) for tt, v in env.dacc[i].items() if tt >= t + 1)
        vc = max(vc, abs(idle + transit - fleet0))
        if hasattr(pol, "record"): pol.record(rev - pc - rc)
        aband_t = 0.0
        if qp is not None:                                              # FIFO: serve the oldest cohorts first
            coh = np.concatenate([Q[1:][::-1], Dobs_t[None]], 0).copy()   # ages AMAX..1, then 0 (new arrivals)
            ages = np.concatenate([np.arange(AMAX, 0, -1), [0]])
            left = served.copy()
            for c in range(len(coh)):
                take = np.minimum(coh[c], left); coh[c] -= take; left -= take; wait_hist[ages[c]] += take.sum()
            rem = coh[::-1]                                              # rem[a] = unserved of age a, a = 0..AMAX
            arrivals += Dobs_t.sum()
            if cfg.get("queue_deadline"):
                h = (np.arange(AMAX + 1) >= cfg["queue_deadline"] - 1).astype(float)   # deadline hazard by age
            else:
                h = np.full(AMAX + 1, qp)
            h[AMAX] = 1.0
            aband_t = float((h[:, None, None] * rem).sum())
            newQ = np.zeros((AMAX + 1, n, n)); newQ[1:] = (1 - h[:AMAX])[:, None, None] * rem[:AMAX]; Q = newQ
            abandoned += aband_t
        req_z += Deff.sum(1) if qp is None else D[t].sum(1); srv_z += served.sum(1)
        unserved = Deff.sum(1) - served.sum(1)
        rows.append(dict(scenario=kind, seed=seed, policy=pname, t=t, requests=float(D[t].sum()), served=float(served.sum()),
                         req_A=float(D[t][A].sum()), served_A=float(served[A].sum()), revenue=rev, pax_cost=pc, reb_cost=rc,
                         reb_veh_steps=evs, profit=rev - pc - rc, idle=idle, transit=transit,
                         voluntary_rejections=float(np.minimum(unserved, idle_after).sum()),
                         backlog=float(Q.sum()) if qp is not None else 0.0, abandoned=aband_t, latency_s=lat[-1]))
    if spec.get("save_dir") and getattr(pol, "buf", None):
        os.makedirs(spec["save_dir"], exist_ok=True); save_buffer(pol, os.path.join(spec["save_dir"], f"{pname}_{kind}_{seed}.npz"))
    st = getattr(pol, "stats", {})
    diag = dict(floor_binding_steps=st.get("floor_binding_steps"), floor_binding_zones=st.get("floor_binding_zones"),
                H_mean=float(np.mean(st["H_used"])) if st.get("H_used") else None, extra_solve_s=st.get("extra_solve_s"),
                msgs=getattr(pol, "msgs", None), rounds_mean=float(np.mean(pol.rounds)) if getattr(pol, "rounds", None) else None,
                gate_reactive_frac=float(np.mean(pol.choice)) if getattr(pol, "choice", None) else None,
                syncs=st.get("syncs"), lbl_p_mean=float(np.nanmean(st["lbl_p"])) if st.get("lbl_p") and not np.all(np.isnan(st["lbl_p"])) else None,
                p_hat_final=st["p_hat"][-1] if st.get("p_hat") else None, agent_p95_ms=float(np.quantile(pol.lat_ms, .95)) if getattr(pol, "lat_ms", None) else None, q_balked=balked, latent_arrivals=float(D.sum()))
    if qp is not None:
        tot_served_q = wait_hist.sum(); cw = np.cumsum(wait_hist) / max(tot_served_q, 1e-9)
        diag.update(q_arrivals=arrivals, q_served=float(tot_served_q), q_abandoned=abandoned, q_final_backlog=float(Q.sum()),
                    q_conservation_err=float(arrivals - tot_served_q - abandoned - Q.sum()),
                    wait_mean_min=float((wait_hist * np.arange(AMAX + 1)).sum() / max(tot_served_q, 1e-9) * cfg["tstep"]),
                    wait_p95_min=float(np.searchsorted(cw, 0.95) * cfg["tstep"]))
    meta = dict(scenario=kind, seed=seed, policy=pname, spec=json.dumps(spec), fleet=fleet0, max_conserv_err=vc, max_service_excess=vs,
                solver_failures=getattr(pol, "fail", 0) + reb_fail, reb_lp_failures=reb_fail, mean_latency_ms=1000 * np.mean(lat), p95_latency_ms=1000 * np.quantile(lat, .95),
                req_by_zone=json.dumps(req_z.round(3).tolist()), srv_by_zone=json.dumps(srv_z.round(3).tolist()), zones=json.dumps(Z),
                **{k: v for k, v in diag.items()})
    return rows, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", required=True); ap.add_argument("--scenarios", required=True); ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--city", default="nyc_brooklyn"); ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--fleet-scale", type=float, default=1.0); ap.add_argument("--shock-mag", type=float, default=1.0)
    ap.add_argument("--queue-p", type=float, default=None); ap.add_argument("--balk-kappa", type=float, default=0.0); ap.add_argument("--tf", type=int, default=50); ap.add_argument("--tstep", type=int, default=3)
    ap.add_argument("--queue-deadline", type=int, default=0)
    a = ap.parse_args()
    f, _, names = a.policies.partition(":")
    specs = json.load(open(f)); names = names.split(",") if names else list(specs)
    cfg = dict(city=a.city, tstep=a.tstep, tf=a.tf, fleet_scale=a.fleet_scale, shock_mag=a.shock_mag, queue_p=a.queue_p, balk_kappa=a.balk_kappa, queue_deadline=a.queue_deadline)
    jobs = [(k, s, p, specs[p], cfg) for k in a.scenarios.split(",") for s in seeds(a.seeds) for p in names]
    out = os.path.abspath(a.out); os.makedirs(os.path.dirname(out), exist_ok=True)
    t0 = time.time(); R, M = [], []
    with Pool(a.jobs) as pool:
        for i, (r, m) in enumerate(pool.imap_unordered(run_episode, jobs, chunksize=1)):
            R += r; M.append(m)
            if (i + 1) % 50 == 0: print(f"{i+1}/{len(jobs)} episodes {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(R).to_csv(out, index=False); pd.DataFrame(M).to_csv(out.replace(".csv", "_meta.csv"), index=False)
    files = ["simulator_patches/bridge.py", "policies/mpc_lp_v3.py", "policies/mpc_lp_queue.py", "policies/policies_v3.py", "policies/policies_v4.py", "policies/mpc_lp_queue_v2.py", "experiments/run_v4.py", "experiments/run_v5.py", "policies/policies_v5.py", "policies/policies_v2.py",
             "policies/policies.py", "detector/detectors.py", "experiments/run_v3.py", "experiments/run_v2.py", "experiments/run_v8.py", "experiments/run_v9.py", "policies/policies_v8.py"]
    man = dict(argv=sys.argv, cfg=cfg, specs={p: specs[p] for p in names}, n_episodes=len(jobs), wall_s=round(time.time() - t0, 1), jobs=a.jobs,
               code_sha256={x: hashlib.sha256(open(os.path.join(ROOT, x), "rb").read()).hexdigest()[:16] for x in files},
               policy_file_sha256=hashlib.sha256(open(f, "rb").read()).hexdigest()[:16])
    json.dump(man, open(out.replace(".csv", "_manifest.json"), "w"), indent=1)
    print("done", len(jobs), "episodes", round(time.time() - t0), "s ->", out)


if __name__ == "__main__":
    main()
