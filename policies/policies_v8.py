"""Price-guided cooperative zone agents (rebuilt 2026-11-19 after the 23-27 Oct code was lost; same design as fix1_results).

PriceServeMA ("psm"): final method (QueueAware-MPC + A, mode "mean") run as a hierarchy.
  * Every zone agent runs its own CUSUM detector + likelihood confidence weight on every step (LBL.update).
  * Coordinator call ("sync") every K steps (optionally also on any alarm). It solves the queue LP once and broadcasts to
    each zone i: its row of the repositioning plan, and two price tables from the LP duals (mpc_lp_queue_v3):
        V[k, z]     value of one more idle vehicle in zone z after plan step k
        Wq[k, i, j] value of one more rider still waiting in OD (i, j) after plan step k
  * Between calls (plan offset k = t - t_sync), zone i decides alone, using only its own riders, its own idle vehicles
    and the broadcast prices:
        trip value v_ij = fare_ij - beta*dt_ij + V[k+dt_ij, j] - V[k, i] - keep * Wq[k, i, j]      (keep = 1 - p_plan)
    i.e. the LP's own marginal comparison "serve now" vs "keep the car here and leave the rider in the queue".
    It serves riders in decreasing v_ij while v_ij > 0 and it has idle vehicles, then repositions by its plan row,
    scaled to the idle vehicles it has left. No zone-to-zone messages.
  * serve="greedy" gives the stale-plan baseline (highest-fare-first local service, plan replay): the frontier comparison.
  * use_wait=False is the ablation without the waiting-rider price.
"""
import time
import numpy as np
from policies.policies import greedy_match
from policies.policies_v4 import LBL
from policies.mpc_lp_queue_v3 import solve_mpc_queue


def price_serve(acc, Dnow, price, dt, beta, V, Wq, k, keep, use_wait=True, floor=None, cut=True):
    """Local service for every zone. Each row i uses only zone i's own data + the broadcast prices (V, Wq).
    floor (optional, (n, n)): zone i first serves min(Dnow, floor) on each of its ODs (its row of the plan's service),
    then serves further riders by price."""
    n = acc.shape[0]; H = V.shape[0]; pax = np.zeros((n, n))
    if floor is not None:
        for i in range(n):
            f = np.minimum(np.maximum(floor[i], 0.0), Dnow[i]); tot = f.sum()
            if tot > acc[i]: f = f * (acc[i] / tot)
            pax[i] = f
    for i in range(n):
        cars = float(acc[i]) - pax[i].sum()
        if cars <= 0: continue
        js = np.where((Dnow[i] - pax[i] > 1e-9) & (dt[i] > 0))[0]
        if len(js) == 0: continue
        arr_k = k + dt[i, js].astype(int)
        vdest = np.where(arr_k < H, V[np.minimum(arr_k, H - 1), js], 0.0)
        v = price[i, js] - beta * dt[i, js] + vdest - V[min(k, H - 1), i]
        if use_wait and k < Wq.shape[0]: v = v - keep * Wq[k, i, js]
        for idx in np.argsort(-v):
            if (cut and v[idx] <= 0) or cars <= 1e-9: break
            j = js[idx]; x = min(cars, Dnow[i, j] - pax[i, j]); pax[i, j] += x; cars -= x
    return pax


class PriceServeMA(LBL):
    def __init__(self, K=3, event=False, serve="price", use_wait=True, kmode="plan", **kw):
        super().__init__(**kw); self.K, self.event, self.serve, self.use_wait, self.kmode = K, event, serve, use_wait, kmode
        self.t_sync = None; self.planR = None; self.V = None; self.Wq = None; self.msgs = 0; self.rounds = []

    def solve_state(self, o):
        H, S = self.H, self.S
        D = self.forecast(o, H, S)
        t0 = time.perf_counter()
        pax, reb, info = solve_mpc_queue(o.arr, o.t, o.acc, o.dacc[:H + 1], D, H, self.p_vec(o), self.wc,
                                         return_plan=True, return_state=True)
        self.solve_times.append(time.perf_counter() - t0)
        if pax is None:
            self.fail += 1; pax = greedy_match(o.acc, o.Dnow, o.arr.price[o.t]); reb = np.zeros_like(pax); info = {}
        return pax, reb, info

    def plan(self, env, o):
        self.update(o); n = o.arr.n
        sync = self.t_sync is None or (o.t - self.t_sync) >= self.K or (self.event and len(self._new_alarm) > 0) \
            or (o.t - self.t_sync) >= self.H - 1
        if sync:
            pax, reb, info = self.solve_state(o)
            self.planR = info.get("reb_plan"); self.V = info.get("car_val"); self.Wq = info.get("wait_val"); self.Xp = info.get("pax_plan")
            self.t_sync = o.t; self.stats["syncs"] += 1; self.msgs += 2 * n; self.rounds.append(1)
            return pax, reb
        self.rounds.append(0); k = o.t - self.t_sync; t = o.t
        if self.serve == "price" and self.V is not None:
            pax = price_serve(o.acc, o.Dnow, o.arr.price[t], o.arr.dt[t], o.arr.beta, self.V, self.Wq, 0 if self.kmode == "zero" else k,
                              1.0 - float(np.mean(self.p_vec(o))), self.use_wait,
                              floor=self.Xp[k] if self.kmode == "floor" and self.Xp is not None else None, cut=self.kmode != "order")
        else:
            pax = greedy_match(o.acc, o.Dnow, o.arr.price[t])
        idle = np.maximum(o.acc - pax.sum(1), 0.0)
        R = self.planR[k] if self.planR is not None and k < len(self.planR) else np.zeros((n, n))
        out = R.sum(1); scale = np.where(out > idle, idle / np.maximum(out, 1e-9), 1.0)
        return pax, R * np.maximum(scale, 0.0)[:, None]


def make_v8(spec, seed):
    from policies.policies_v5 import make_v5
    k = spec.get("kind"); s = dict(spec); s.pop("kind", None)
    if k == "psm": return PriceServeMA(seed=seed, **s)
    return make_v5(spec, seed)
