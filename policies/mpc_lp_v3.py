"""v3 MPC LP = v2 LP (exact parity when no option is used; tests/test_lp_v3_parity.py) + tournament options:
  scen_w     : (S,) scenario probabilities (scenario reduction / clustering); default uniform 1/S
  zone_bonus : (n,) $ added to the PLANNING value of each served request originating in zone i (all steps)
               -> uniform vector = v1 "service-weighted" objective; time-varying vector = FairDebt credits
  floor      : current-step service protection on origin-zone served counts sum_j x0(i,j):
               {"kind":"hard","L":(n,)}                 sum_j x0(i,j) >= L_i
               {"kind":"soft","L":(n,),"lam":float}     sum_j x0(i,j) + u_i >= L_i,  objective -lam*u_i
               {"kind":"total","L":float}               sum_ij x0(i,j) >= L   (epsilon-lexicographic)
  terminal   : (n,) value per vehicle idle in zone i at the horizon end or arriving at i after it (v2 semantics)
  return_duals_at : int k -> also return the value (= -dual) of one extra vehicle appearing in each zone at step k,
               averaged over scenarios (used for LP-dual terminal values)
"""
import time
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


def solve_mpc(arr, t, acc, dacc, D_scen, H, scen_w=None, zone_bonus=None, floor=None, terminal=None,
              pax0_fixed=None, return_duals_at=None, return_ub_duals=False, time_limit=10.0):
    n = arr.n; S = D_scen.shape[0]; H = int(H)
    w = np.full(S, 1.0 / S) if scen_w is None else np.asarray(scen_w, float) / np.sum(scen_w)
    odi = np.repeat(np.arange(n), n); odj = np.tile(np.arange(n), n); nod = n * n
    rbi = np.array([e[0] for e in arr.reb]); rbj = np.array([e[1] for e in arr.reb]); nrb = len(rbi)
    rt = arr.rt[t][rbi, rbj]
    nb = 1 + S * (H - 1)
    blk = lambda s, tau: 0 if tau == 0 else 1 + s * (H - 1) + (tau - 1)
    W = nod + nrb; acc0 = nb * W
    aidx = lambda s, tau: acc0 + (s * (H + 1) + tau) * n
    nslack = n if (floor is not None and floor["kind"] == "soft") else 0
    V = acc0 + S * (H + 1) * n + nslack
    c = np.zeros(V); lb = np.zeros(V); ub = np.full(V, np.inf)
    bon = np.zeros(nod) if zone_bonus is None else np.asarray(zone_bonus, float)[odi]
    for s in range(S):
        for tau in range(H):
            b = blk(s, tau) * W; tt = t + tau
            dt = arr.dt[tt][odi, odj]
            ub[b:b + nod] = np.where(dt > 0, D_scen[s, tau][odi, odj], 0.0)
            if tau == 0 and s > 0: continue
            wt = 1.0 if tau == 0 else w[s]
            c[b:b + nod] -= wt * (arr.price[tt][odi, odj] - arr.beta * dt + np.where(dt > 0, bon, 0.0))
            c[b + nod:b + W] += wt * arr.beta * rt
        a = aidx(s, 0); lb[a:a + n] = acc; ub[a:a + n] = acc
    if pax0_fixed is not None:
        lb[0:nod] = pax0_fixed[odi, odj]; ub[0:nod] = pax0_fixed[odi, odj]
    R, Cc, Vv = [], [], []; RU, CU, VU = [], [], []
    row = lambda s, tau: (s * H + tau) * n
    ar = np.arange(n)
    for s in range(S):
        for tau in range(H):
            r0 = row(s, tau); b = blk(s, tau) * W
            R += [r0 + ar, r0 + ar]; Cc += [aidx(s, tau + 1) + ar, aidx(s, tau) + ar]; Vv += [np.ones(n), -np.ones(n)]
            R += [r0 + odi, r0 + rbi]; Cc += [b + np.arange(nod), b + nod + np.arange(nrb)]; Vv += [np.ones(nod), np.ones(nrb)]
            RU += [r0 + odi, r0 + rbi, r0 + ar]; CU += [b + np.arange(nod), b + nod + np.arange(nrb), aidx(s, tau) + ar]
            VU += [np.ones(nod), np.ones(nrb), -np.ones(n)]
        for tp in range(H):
            b = blk(s, tp) * W
            dt = arr.dt[t + tp][odi, odj]; ta = tp + dt
            m = (dt > 0) & (ta < H)
            R.append(row(s, 0) + ta[m] * n + odj[m]); Cc.append(b + np.where(m)[0]); Vv.append(-np.ones(m.sum()))
            ty = tp + rt; my = ty < H
            R.append(row(s, 0) + ty[my] * n + rbj[my]); Cc.append(b + nod + np.where(my)[0]); Vv.append(-np.ones(my.sum()))
            if terminal is not None and not (tp == 0 and s > 0):
                wt = 1.0 if tp == 0 else w[s]
                late = (dt > 0) & (ta >= H); c[b + np.where(late)[0]] -= wt * terminal[odj[late]]
                c[b + nod + np.where(~my)[0]] -= wt * terminal[rbj[~my]]
        if terminal is not None:
            a = aidx(s, H); c[a:a + n] -= w[s] * terminal
    beq = np.concatenate([dacc[tau] for s in range(S) for tau in range(H)])
    Aeq = sp.csr_matrix((np.concatenate(Vv), (np.concatenate(R), np.concatenate(Cc))), shape=(S * H * n, V))
    Aub = sp.csr_matrix((np.concatenate(VU), (np.concatenate(RU), np.concatenate(CU))), shape=(S * H * n, V))
    bub = np.zeros(S * H * n)
    if floor is not None:                                   # -sum_j x0(i,j) [- u_i] <= -L_i
        if floor["kind"] in ("hard", "soft"):
            L = np.asarray(floor["L"], float)
            rr = list(odi); cc = list(np.arange(nod)); vv = [-1.0] * nod
            if floor["kind"] == "soft":
                us = V - n; rr += list(ar); cc += list(us + ar); vv += [-1.0] * n; c[us:us + n] = floor["lam"]
            Aub = sp.vstack([Aub, sp.csr_matrix((vv, (rr, cc)), shape=(n, V))]); bub = np.concatenate([bub, -L])
        elif floor["kind"] == "total":
            Aub = sp.vstack([Aub, sp.csr_matrix((-np.ones(nod), (np.zeros(nod, int), np.arange(nod))), shape=(1, V))])
            bub = np.concatenate([bub, [-float(floor["L"])]])
    t0 = time.perf_counter()
    res = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=np.column_stack([lb, ub]), method="highs",
                  options={"time_limit": time_limit})
    info = {"status": res.status, "message": res.message, "solve_s": time.perf_counter() - t0, "nvars": V,
            "obj": -res.fun if res.status == 0 else np.nan}
    if res.status != 0:
        return None, None, info
    if floor is not None and floor["kind"] in ("hard", "soft"):
        info["floor_binding_zones"] = int((np.abs(res.ineqlin.marginals[-n:]) > 1e-9).sum()) if floor["kind"] == "hard" \
            else int((res.x[V - n:] > 1e-6).sum())
    if floor is not None and floor["kind"] == "total":
        info["floor_binding_zones"] = int(abs(res.ineqlin.marginals[-1]) > 1e-9)
    if return_duals_at is not None:
        k = int(return_duals_at); mg = res.eqlin.marginals
        info["vehicle_value"] = np.sum([-mg[row(s, k - 1):row(s, k - 1) + n] for s in range(S)], 0) if k >= 1 else None   # expected value (objective already probability-weighted)
    if return_ub_duals:                                    # value of one more request (demand upper-bound dual), scenario 0
        um = -res.upper.marginals; out = np.zeros((H, n, n))
        for tau in range(H):
            b = blk(0, tau) * W; out[tau][odi, odj] = um[b:b + nod]
        info["demand_dual"] = out
    pax = np.zeros((n, n)); reb = np.zeros((n, n))
    pax[odi, odj] = res.x[0:nod]; reb[rbi, rbj] = res.x[nod:W]
    return pax, reb, info
