"""v3 (rebuilt 2026-11-19) = v2 + return_state: LP duals for price-guided zone agents.
  car_val[k, i]   = profit value of one more vehicle entering zone i's balance row at plan step k (sum over scenarios of -dual)
  wait_val[k, i, j] = profit value of one more rider waiting in OD (i,j) backlog after step k (sum over scenarios of -dual)
Everything else is byte-for-byte the v2 LP. v2 docstring follows.
v2 = mpc_lp_queue.py + solver method option (default highs-ipm, 60 s; the fix confirmed in S3b) + optional plan output
(scenario-mean rebalancing flows for tau=0..H-1, used by the multi-agent execution add-on C).
Idea 7: queue-aware time-expanded MPC LP (fluid passenger backlog with geometric abandonment).
Same vehicle model as mpc_lp_v3. Additional variables per scenario s, step tau>=1, OD (i,j): backlog q.
  served:   x_{s,tau} <= D_{s,tau} + q_{s,tau}        (q_{s,0} = 0; the current backlog is already inside D_{s,0})
  backlog:  q_{s,tau+1} = (1-p) (q_{s,tau} + D_{s,tau} - x_{s,tau})
  objective adds -wait_cost * sum q (per passenger-step of waiting) on top of the v3 profit objective.
With p = 1 the backlog is identically 0 and the LP equals mpc_lp_v3 (tests/test_queue_env.py)."""
import time
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


def solve_mpc_queue(arr, t, acc, dacc, D_scen, H, p_abandon, wait_cost=0.0, time_limit=60.0, method="highs-ipm", return_plan=False, return_state=False, beq_shift=None):
    n = arr.n; S = D_scen.shape[0]; H = int(H); w = np.full(S, 1.0 / S)
    odi = np.repeat(np.arange(n), n); odj = np.tile(np.arange(n), n); nod = n * n
    rbi = np.array([e[0] for e in arr.reb]); rbj = np.array([e[1] for e in arr.reb]); nrb = len(rbi)
    rt = arr.rt[t][rbi, rbj]
    nb = 1 + S * (H - 1); blk = lambda s, tau: 0 if tau == 0 else 1 + s * (H - 1) + (tau - 1)
    W = nod + nrb; acc0 = nb * W; aidx = lambda s, tau: acc0 + (s * (H + 1) + tau) * n
    q0 = acc0 + S * (H + 1) * n; qidx = lambda s, tau: q0 + (s * (H - 1) + (tau - 1)) * nod     # tau = 1..H-1
    V = q0 + S * (H - 1) * nod
    c = np.zeros(V); lb = np.zeros(V); ub = np.full(V, np.inf)
    for s in range(S):
        for tau in range(H):
            b = blk(s, tau) * W; tt = t + tau; dt = arr.dt[tt][odi, odj]
            ub[b:b + nod] = np.where(dt > 0, np.inf, 0.0)
            if tau == 0: ub[b:b + nod] = np.where(dt > 0, D_scen[s, 0][odi, odj], 0.0)
            if tau == 0 and s > 0: continue
            wt = 1.0 if tau == 0 else w[s]
            c[b:b + nod] -= wt * (arr.price[tt][odi, odj] - arr.beta * dt)
            c[b + nod:b + W] += wt * arr.beta * rt
        a = aidx(s, 0); lb[a:a + n] = acc; ub[a:a + n] = acc
        for tau in range(1, H): c[qidx(s, tau):qidx(s, tau) + nod] += w[s] * wait_cost
    R, Cc, Vv = [], [], []; RU, CU, VU = [], [], []; beq, bub = [], []
    row = lambda s, tau: (s * H + tau) * n; ar = np.arange(n)
    for s in range(S):
        for tau in range(H):
            r0 = row(s, tau); b = blk(s, tau) * W
            R += [r0 + ar, r0 + ar]; Cc += [aidx(s, tau + 1) + ar, aidx(s, tau) + ar]; Vv += [np.ones(n), -np.ones(n)]
            R += [r0 + odi, r0 + rbi]; Cc += [b + np.arange(nod), b + nod + np.arange(nrb)]; Vv += [np.ones(nod), np.ones(nrb)]
            RU += [r0 + odi, r0 + rbi, r0 + ar]; CU += [b + np.arange(nod), b + nod + np.arange(nrb), aidx(s, tau) + ar]
            VU += [np.ones(nod), np.ones(nrb), -np.ones(n)]
        for tp in range(H):
            b = blk(s, tp) * W; dt = arr.dt[t + tp][odi, odj]; ta = tp + dt; m = (dt > 0) & (ta < H)
            R.append(row(s, 0) + ta[m] * n + odj[m]); Cc.append(b + np.where(m)[0]); Vv.append(-np.ones(m.sum()))
            ty = tp + rt; my = ty < H
            R.append(row(s, 0) + ty[my] * n + rbj[my]); Cc.append(b + nod + np.where(my)[0]); Vv.append(-np.ones(my.sum()))
    beq = [np.concatenate([dacc[tau] for s in range(S) for tau in range(H)])]
    neq = S * H * n; nub = S * H * n
    # backlog equalities: q_{s,tau+1} - (1-p)(q_{s,tau} - x_{s,tau}) = (1-p) D_{s,tau}
    keep = (1.0 - np.broadcast_to(np.asarray(p_abandon, float), (n,)))[odi]   # scalar or per-origin abandonment
    extra_r, extra_c, extra_v, extra_b = [], [], [], []; k = neq
    for s in range(S):
        for tau in range(H - 1):
            rows = k + np.arange(nod); k += nod; b = blk(s, tau) * W
            extra_r += [rows, rows]; extra_c += [qidx(s, tau + 1) + np.arange(nod), b + np.arange(nod)]; extra_v += [np.ones(nod), keep]
            if tau >= 1: extra_r.append(rows); extra_c.append(qidx(s, tau) + np.arange(nod)); extra_v.append(-keep)
            extra_b.append(keep * D_scen[s, tau][odi, odj])
    neq2 = k
    # served bound for tau>=1: x_{s,tau} - q_{s,tau} <= D_{s,tau}
    ur, uc, uv, ubb = [], [], [], []; kk = nub
    for s in range(S):
        for tau in range(1, H):
            rows = kk + np.arange(nod); kk += nod; b = blk(s, tau) * W
            ur += [rows, rows]; uc += [b + np.arange(nod), qidx(s, tau) + np.arange(nod)]; uv += [np.ones(nod), -np.ones(nod)]
            ubb.append(D_scen[s, tau][odi, odj])
    Aeq = sp.csr_matrix((np.concatenate(Vv + extra_v), (np.concatenate(R + extra_r), np.concatenate(Cc + extra_c))), shape=(neq2, V))
    beq = np.concatenate(beq + extra_b)
    if beq_shift is not None: beq = beq + beq_shift          # test hook only (finite-difference check of duals)
    Aub = sp.csr_matrix((np.concatenate(VU + uv), (np.concatenate(RU + ur), np.concatenate(CU + uc))), shape=(kk, V))
    bub = np.concatenate([np.zeros(nub)] + ubb)
    t0 = time.perf_counter()
    res = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=np.column_stack([lb, ub]), method=method, options={"time_limit": time_limit})
    info = {"status": res.status, "solve_s": time.perf_counter() - t0, "nvars": V, "obj": -res.fun if res.status == 0 else np.nan}
    if res.status != 0: return None, None, info
    pax = np.zeros((n, n)); reb = np.zeros((n, n)); pax[odi, odj] = res.x[0:nod]; reb[rbi, rbj] = res.x[nod:W]
    if return_plan:
        plan = np.zeros((H, n, n))
        for tau in range(H):
            for s in range(S):
                if tau == 0 and s > 0: continue
                b = blk(s, tau) * W; wt = 1.0 if tau == 0 else w[s]
                plan[tau, rbi, rbj] += wt * res.x[b + nod:b + W]
        info["reb_plan"] = plan
    if return_state:
        mu = -np.asarray(res.eqlin.marginals)                 # d(profit)/d(b_eq)
        car = np.zeros((H, n))
        for s in range(S):
            for tau in range(H): car[tau] += mu[row(s, tau) + ar]
        wait = np.zeros((max(H - 1, 1), n, n)); k = neq
        for s in range(S):
            for tau in range(H - 1):
                wait[tau, odi, odj] += mu[k:k + nod]; k += nod
        info["car_val"] = car; info["wait_val"] = wait
        xp = np.zeros((H, n, n))                               # scenario-mean planned passenger service per step
        for tau in range(H):
            for s in range(S):
                if tau == 0 and s > 0: continue
                b = blk(s, tau) * W; wt = 1.0 if tau == 0 else w[s]
                xp[tau, odi, odj] += wt * res.x[b:b + nod]
        info["pax_plan"] = xp
    return pax, reb, info
