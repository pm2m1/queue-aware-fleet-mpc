"""Time-expanded network-flow MPC for the RL4AMOD macro simulator, solved with HiGHS (scipy).

With S=1, H=T, reserve=0 this is the same LP as RL4AMOD's src/cplex_mod/MPC.mod
(parity is tested in tests/test_mpc_parity.py against a line-by-line PuLP port of MPC.mod).
Extensions (all optional, all switchable):
  * S>1 demand scenarios with non-anticipative first-step decisions (SAA stochastic MPC)
  * per-zone reserve fraction rho_i on first-step *rebalancing* moves
  * variable horizon H
"""
import time
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


def solve_mpc(arr, t, acc, dacc, D_scen, H, reserve=None, time_limit=10.0):
    """
    arr     : simulator.bridge.Arrays
    t       : current time index
    acc     : (n,) idle vehicles available at t (before matching)
    dacc    : (H+1, n) vehicles arriving from pre-committed trips at t+tau (enter acc at t+tau+1)
    D_scen  : (S, H, n, n) demand per scenario; D_scen[:,0] must be the *observed* requests at t
    returns : pax0 (n,n), reb0 (n,n), info dict
    """
    n = arr.n
    S = D_scen.shape[0]
    H = int(H)
    od = [(i, j) for i in range(n) for j in range(n)]
    rb = arr.reb
    nod, nrb = len(od), len(rb)
    odi = np.array([e[0] for e in od]); odj = np.array([e[1] for e in od])
    rbi = np.array([e[0] for e in rb]); rbj = np.array([e[1] for e in rb])
    rt = np.array([arr.rt[t, i, j] for (i, j) in rb])

    # ---- variable layout
    blocks = {}  # (s,tau) -> offset of [x(nod), y(nrb)]
    off = 0
    blocks_shared = off; off += nod + nrb
    for s in range(S):
        blocks[(s, 0)] = blocks_shared
        for tau in range(1, H):
            blocks[(s, tau)] = off; off += nod + nrb
    acc_off = {}
    for s in range(S):
        acc_off[s] = off; off += (H + 1) * n
    V = off
    c = np.zeros(V); lb = np.zeros(V); ub = np.full(V, np.inf)
    w = {0: 1.0}
    for s in range(S):
        for tau in range(H):
            b = blocks[(s, tau)]
            tt = t + tau
            D = D_scen[s, tau]
            dt = arr.dt[tt][odi, odj]
            prof = arr.price[tt][odi, odj] - arr.beta * dt
            ub[b:b + nod] = np.where(dt > 0, D[odi, odj], 0.0)
            wt = (1.0 if tau == 0 else 1.0 / S)
            if tau == 0 and s > 0:
                continue
            c[b:b + nod] -= wt * prof
            c[b + nod:b + nod + nrb] += wt * arr.beta * rt
        a0 = acc_off[s]
        lb[a0:a0 + n] = acc; ub[a0:a0 + n] = acc

    rows, cols, vals = [], [], []
    beq = []; bub = []
    Rr, Rc, Rv = [], [], []
    req = 0; rub = 0
    for s in range(S):
        a0 = acc_off[s]
        for tau in range(H):
            b = blocks[(s, tau)]
            for i in range(n):
                # acc[tau+1] - acc[tau] + out(x,y)[tau] - arrivals_in_horizon = dacc[tau]
                rows += [req, req]; cols += [a0 + (tau + 1) * n + i, a0 + tau * n + i]; vals += [1.0, -1.0]
                ox = np.where(odi == i)[0]; oy = np.where(rbi == i)[0]
                rows += [req] * (len(ox) + len(oy)); cols += list(b + ox) + list(b + nod + oy); vals += [1.0] * (len(ox) + len(oy))
                for tp in range(0, tau + 1):
                    bp = blocks[(s, tp)]
                    dtp = arr.dt[t + tp][odi, odj]
                    ix = np.where((odj == i) & (dtp > 0) & (tp + dtp == tau))[0]
                    iy = np.where((rbj == i) & (tp + rt == tau))[0]
                    rows += [req] * (len(ix) + len(iy)); cols += list(bp + ix) + list(bp + nod + iy); vals += [-1.0] * (len(ix) + len(iy))
                beq.append(dacc[tau, i]); req += 1
                # capacity: out(x,y)[tau] - acc[tau] <= 0
                Rr += [rub] * (len(ox) + len(oy) + 1); Rc += list(b + ox) + list(b + nod + oy) + [a0 + tau * n + i]
                Rv += [1.0] * (len(ox) + len(oy)) + [-1.0]; bub.append(0.0); rub += 1
    if reserve is not None:
        b = blocks_shared
        for i in range(n):
            rho = float(reserve[i])
            if rho <= 0: continue
            ox = np.where(odi == i)[0]; oy = np.where(rbi == i)[0]
            # y_out + (1-rho) x_out <= (1-rho) acc   <=> rebalancing uses at most (1-rho) of post-matching idle
            Rr += [rub] * (len(ox) + len(oy)); Rc += list(b + ox) + list(b + nod + oy)
            Rv += [1 - rho] * len(ox) + [1.0] * len(oy); bub.append((1 - rho) * acc[i]); rub += 1
    Aeq = sp.csr_matrix((vals, (rows, cols)), shape=(req, V))
    Aub = sp.csr_matrix((Rv, (Rr, Rc)), shape=(rub, V))
    t0 = time.perf_counter()
    res = linprog(c, A_ub=Aub, b_ub=np.array(bub), A_eq=Aeq, b_eq=np.array(beq),
                  bounds=np.column_stack([lb, ub]), method="highs", options={"time_limit": time_limit})
    el = time.perf_counter() - t0
    info = {"status": res.status, "message": res.message, "solve_s": el, "nvars": V, "obj": -res.fun if res.status == 0 else np.nan}
    if res.status != 0:
        return None, None, info
    x0 = res.x[blocks_shared:blocks_shared + nod]; y0 = res.x[blocks_shared + nod:blocks_shared + nod + nrb]
    pax = np.zeros((n, n)); reb = np.zeros((n, n))
    pax[odi, odj] = x0; reb[rbi, rbj] = y0
    return pax, reb, info
