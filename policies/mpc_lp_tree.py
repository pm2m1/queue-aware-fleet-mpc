"""Add-on LP (round 2): queue-aware time-expanded MPC generalised for the four add-ons.
Same vehicle/queue model as mpc_lp_queue.solve_mpc_queue, plus:
  * scen_w      : scenario probabilities (A: "shift real" vs "false alarm" futures weighted by the detector posterior)
  * reb_shared  : rebalancing decisions are shared by all scenarios for tau < reb_shared (A: commit cars only to what is
                  robust until the truth is revealed). Passenger service stays scenario-specific (recourse) for tau >= 1.
  * p_abandon   : scalar or per-origin vector (D: learned patience per zone)
  * returns the planned rebalancing for every tau (C: event-triggered agents execute the stored plan between replans)
With scen_w uniform, reb_shared=1 and scalar p it is the same LP as solve_mpc_queue (tests/test_addons.py)."""
import time
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


def solve_mpc_tree(arr, t, acc, dacc, D_scen, H, p_abandon, wait_cost=0.0, scen_w=None, reb_shared=1,
                   method="highs-ipm", time_limit=60.0):
    n = arr.n; S = D_scen.shape[0]; H = int(H); kr = int(max(1, min(reb_shared, H)))
    w = np.full(S, 1.0 / S) if scen_w is None else np.asarray(scen_w, float) / np.sum(scen_w)
    odi = np.repeat(np.arange(n), n); odj = np.tile(np.arange(n), n); nod = n * n
    rbi = np.array([e[0] for e in arr.reb]); rbj = np.array([e[1] for e in arr.reb]); nrb = len(rbi)
    rt = arr.rt[t][rbi, rbj]
    pA = np.broadcast_to(np.asarray(p_abandon, float), (n,)) if np.ndim(p_abandon) else np.full(n, float(p_abandon))
    keep = 1.0 - pA[odi]
    npb = 1 + S * (H - 1); pb = lambda s, tau: 0 if tau == 0 else 1 + s * (H - 1) + (tau - 1)
    nrbk = kr + S * (H - kr); rb = lambda s, tau: tau if tau < kr else kr + s * (H - kr) + (tau - kr)
    X0 = 0; Y0 = npb * nod; A0 = Y0 + nrbk * nrb; Q0 = A0 + S * (H + 1) * n
    xi = lambda s, tau: X0 + pb(s, tau) * nod; yi = lambda s, tau: Y0 + rb(s, tau) * nrb
    ai = lambda s, tau: A0 + (s * (H + 1) + tau) * n; qi = lambda s, tau: Q0 + (s * (H - 1) + (tau - 1)) * nod
    V = Q0 + S * (H - 1) * nod
    c = np.zeros(V); lb = np.zeros(V); ub = np.full(V, np.inf)
    for s in range(S):
        for tau in range(H):
            tt = t + tau; dt = arr.dt[tt][odi, odj]; b = xi(s, tau)
            if not (tau == 0 and s > 0):
                ub[b:b + nod] = np.where(dt > 0, D_scen[s, 0][odi, odj], 0.0) if tau == 0 else np.where(dt > 0, np.inf, 0.0)
                c[b:b + nod] -= (1.0 if tau == 0 else w[s]) * (arr.price[tt][odi, odj] - arr.beta * dt)
            if not (tau < kr and s > 0):
                c[yi(s, tau):yi(s, tau) + nrb] += (1.0 if tau < kr else w[s]) * arr.beta * rt
        a = ai(s, 0); lb[a:a + n] = acc; ub[a:a + n] = acc
        for tau in range(1, H): c[qi(s, tau):qi(s, tau) + nod] += w[s] * wait_cost
    R, C, Vv, RU, CU, VU = [], [], [], [], [], []
    row = lambda s, tau: (s * H + tau) * n; ar = np.arange(n)
    for s in range(S):
        for tau in range(H):
            r0 = row(s, tau); bx = xi(s, tau); by = yi(s, tau)
            R += [r0 + ar, r0 + ar, r0 + odi, r0 + rbi]; C += [ai(s, tau + 1) + ar, ai(s, tau) + ar, bx + np.arange(nod), by + np.arange(nrb)]
            Vv += [np.ones(n), -np.ones(n), np.ones(nod), np.ones(nrb)]
            RU += [r0 + odi, r0 + rbi, r0 + ar]; CU += [bx + np.arange(nod), by + np.arange(nrb), ai(s, tau) + ar]
            VU += [np.ones(nod), np.ones(nrb), -np.ones(n)]
        for tp in range(H):
            dt = arr.dt[t + tp][odi, odj]; ta = tp + dt; m = (dt > 0) & (ta < H)
            R.append(row(s, 0) + ta[m] * n + odj[m]); C.append(xi(s, tp) + np.where(m)[0]); Vv.append(-np.ones(m.sum()))
            ty = tp + rt; my = ty < H
            R.append(row(s, 0) + ty[my] * n + rbj[my]); C.append(yi(s, tp) + np.where(my)[0]); Vv.append(-np.ones(my.sum()))
    neq = S * H * n; beq = [np.concatenate([dacc[tau] for s in range(S) for tau in range(H)])]
    k = neq
    for s in range(S):                                   # q_{tau+1} = keep (q_tau + D_tau - x_tau)
        for tau in range(H - 1):
            rows = k + np.arange(nod); k += nod
            R += [rows, rows]; C += [qi(s, tau + 1) + np.arange(nod), xi(s, tau) + np.arange(nod)]; Vv += [np.ones(nod), keep]
            if tau >= 1: R.append(rows); C.append(qi(s, tau) + np.arange(nod)); Vv.append(-keep)
            beq.append(keep * D_scen[s, tau][odi, odj])
    kk = neq; bub = [np.zeros(neq)]
    for s in range(S):                                   # x_tau - q_tau <= D_tau  (tau >= 1)
        for tau in range(1, H):
            rows = kk + np.arange(nod); kk += nod
            RU += [rows, rows]; CU += [xi(s, tau) + np.arange(nod), qi(s, tau) + np.arange(nod)]; VU += [np.ones(nod), -np.ones(nod)]
            bub.append(D_scen[s, tau][odi, odj])
    Aeq = sp.csr_matrix((np.concatenate(Vv), (np.concatenate(R), np.concatenate(C))), shape=(k, V))
    Aub = sp.csr_matrix((np.concatenate(VU), (np.concatenate(RU), np.concatenate(CU))), shape=(kk, V))
    t0 = time.perf_counter()
    res = linprog(c, A_ub=Aub, b_ub=np.concatenate(bub), A_eq=Aeq, b_eq=np.concatenate(beq), bounds=np.column_stack([lb, ub]),
                  method=method, options={"time_limit": time_limit})
    info = {"status": res.status, "solve_s": time.perf_counter() - t0, "nvars": V, "obj": -res.fun if res.status == 0 else np.nan}
    if res.status != 0: return None, None, info
    z = res.x; pax = np.zeros((n, n)); reb = np.zeros((n, n)); pax[odi, odj] = z[xi(0, 0):xi(0, 0) + nod]; reb[rbi, rbj] = z[yi(0, 0):yi(0, 0) + nrb]
    plan = np.zeros((H, n, n))                          # expected planned rebalancing per tau (shared part exact)
    for tau in range(H):
        f = sum(w[s] * z[yi(s, tau):yi(s, tau) + nrb] for s in range(S)) if tau >= kr else z[yi(0, tau):yi(0, tau) + nrb]
        plan[tau][rbi, rbj] = f
    info["reb_plan"] = plan
    return pax, reb, info
