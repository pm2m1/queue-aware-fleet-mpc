"""v2 time-expanded MPC LP: identical model to v1 `mpc_lp.solve_mpc` (parity-tested in tests/test_lp_v2_parity.py),
with the constraint matrix assembled by vectorised block operations (no per-zone Python loops), plus two OPTIONAL
extensions used only in the correlated-shift diagnosis:
  terminal : (n,) value per vehicle that is idle in zone i at the end of the horizon or arrives at i after it
  pax0_fixed: (n,n) fixes the current-step passenger flows (e.g. "match first, then plan rebalancing")
Decision variables per scenario s and step tau: x (passenger flow per OD), y (rebalancing flow per edge), a (idle vehicles).
First-step x,y are shared across scenarios (non-anticipativity)."""
import time
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


def solve_mpc(arr, t, acc, dacc, D_scen, H, reserve=None, terminal=None, pax0_fixed=None, time_limit=10.0):
    n = arr.n; S = D_scen.shape[0]; H = int(H)
    odi = np.repeat(np.arange(n), n); odj = np.tile(np.arange(n), n); nod = n * n
    rbi = np.array([e[0] for e in arr.reb]); rbj = np.array([e[1] for e in arr.reb]); nrb = len(rbi)
    rt = arr.rt[t][rbi, rbj]
    nb = 1 + S * (H - 1)                                     # shared tau=0 block + per-scenario blocks
    blk = lambda s, tau: 0 if tau == 0 else 1 + s * (H - 1) + (tau - 1)
    W = nod + nrb; acc0 = nb * W
    aidx = lambda s, tau: acc0 + (s * (H + 1) + tau) * n
    V = acc0 + S * (H + 1) * n
    c = np.zeros(V); lb = np.zeros(V); ub = np.full(V, np.inf)
    for s in range(S):
        for tau in range(H):
            b = blk(s, tau) * W; tt = t + tau
            dt = arr.dt[tt][odi, odj]
            ub[b:b + nod] = np.where(dt > 0, D_scen[s, tau][odi, odj], 0.0)
            if tau == 0 and s > 0: continue
            wt = 1.0 if tau == 0 else 1.0 / S
            c[b:b + nod] -= wt * (arr.price[tt][odi, odj] - arr.beta * dt)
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
        for tp in range(H):                                   # arrivals of flows departing at tp
            b = blk(s, tp) * W
            dt = arr.dt[t + tp][odi, odj]; ta = tp + dt
            m = (dt > 0) & (ta < H)
            R.append(row(s, 0) + ta[m] * n + odj[m]); Cc.append(b + np.where(m)[0]); Vv.append(-np.ones(m.sum()))
            ty = tp + rt; my = ty < H
            R.append(row(s, 0) + ty[my] * n + rbj[my]); Cc.append(b + nod + np.where(my)[0]); Vv.append(-np.ones(my.sum()))
            if terminal is not None and not (tp == 0 and s > 0):
                wt = 1.0 if tp == 0 else 1.0 / S
                late = (dt > 0) & (ta >= H); c[b + np.where(late)[0]] -= wt * terminal[odj[late]]
                c[b + nod + np.where(~my)[0]] -= wt * terminal[rbj[~my]]
        if terminal is not None:
            a = aidx(s, H); c[a:a + n] -= terminal / S
    beq = np.concatenate([dacc[tau] for s in range(S) for tau in range(H)])
    Aeq = sp.csr_matrix((np.concatenate(Vv), (np.concatenate(R), np.concatenate(Cc))), shape=(S * H * n, V))
    Aub = sp.csr_matrix((np.concatenate(VU), (np.concatenate(RU), np.concatenate(CU))), shape=(S * H * n, V))
    bub = np.zeros(S * H * n)
    if reserve is not None:
        rr, cc, vv, bb = [], [], [], []
        for i in range(n):
            rho = float(reserve[i])
            if rho <= 0: continue
            ox = np.where(odi == i)[0]; oy = np.where(rbi == i)[0]
            k = len(bb); rr += [k] * (len(ox) + len(oy)); cc += list(ox) + list(nod + oy); vv += [1 - rho] * len(ox) + [1.0] * len(oy); bb.append((1 - rho) * acc[i])
        if bb:
            Aub = sp.vstack([Aub, sp.csr_matrix((vv, (rr, cc)), shape=(len(bb), V))]); bub = np.concatenate([bub, bb])
    t0 = time.perf_counter()
    res = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=np.column_stack([lb, ub]), method="highs", options={"time_limit": time_limit})
    info = {"status": res.status, "message": res.message, "solve_s": time.perf_counter() - t0, "nvars": V,
            "obj": -res.fun if res.status == 0 else np.nan}
    if res.status != 0:
        return None, None, info
    pax = np.zeros((n, n)); reb = np.zeros((n, n))
    pax[odi, odj] = res.x[0:nod]; reb[rbi, rbj] = res.x[nod:W]
    return pax, reb, info
