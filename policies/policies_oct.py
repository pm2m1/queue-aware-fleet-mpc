"""October-recovery (21 Nov 2026): the 26 Oct price-guided zone agents, recovered from the chat history.

RECOVERED VERBATIM (chat turn 199, 26 Oct): `price_serve_oct` = October `price_serve`, and the between-call step of
October `PriceServeMA` (serve by price_serve, then replay the plan row scaled to the remaining idle vehicles).
NOT RECOVERABLE (written outside this chat, files lost): October `SurpriseMA` (policies_v6.py) and the October LP dual
extraction (mpc_lp_queue_v3.py) that produced info["car_val"] (H x n) and info["rider_val"] (H x n).
Known about them from the chat: SurpriseMA with trigger "refract", R = 1000 calls every K steps (plus first/horizon),
and K = 1 reproduced the central planner exactly; car_val = LP value of an extra idle vehicle per zone and step;
rider_val = per-zone value of not leaving a rider waiting.

So the coordinator here is the rebuilt one (same call schedule, same LP), and car_val / rider_val are rebuilt from the
rebuilt LP duals with a configurable mapping (`vshift`, `rmode`, `rshift`). The mapping is identified on DEV seeds
against the October dev-screen fingerprint, never on test seeds:
    psm_K3 99.07% / +2.1%,  psm_K5 98.7% / +4.2%,  psm_K10 98.8% / +8.0%,  psm_norider_K5 94.0% / +45%.
"""
import numpy as np
from policies.policies import greedy_match
from policies.policies_v8 import PriceServeMA


def price_serve_oct(o, info, k, use_rider=True):
    """October price_serve, verbatim (only the docstring shortened)."""
    arr, t = o.arr, o.t; n = arr.n; H = info["car_val"].shape[0]
    V = info["car_val"]; Wv = info["rider_val"] if use_rider else np.zeros_like(V)
    pr = arr.price[t]; dt = arr.dt[t]; pax = np.zeros((n, n))
    vi = V[min(k, H - 1)]                                 # value of keeping a car at i for the next step
    w = Wv[min(k + 1, H - 1)]
    for i in range(n):
        left = o.acc[i]
        if left <= 0: continue
        js = np.where((dt[i] > 0) & (o.Dnow[i] > 0))[0]
        if len(js) == 0: continue
        arrive = np.minimum(k + dt[i, js] - 1, H - 1)
        val = pr[i, js] - arr.beta * dt[i, js] + V[arrive, js] - vi[i] + w[i]
        for jj in np.argsort(-val):
            if left <= 0 or val[jj] <= 0: break
            j = js[jj]; q = min(left, o.Dnow[i, j]); pax[i, j] = q; left -= q
    return pax


def october_info(car, wait, vshift=0, rmode="neg_mean", rshift=1, dtmask=None):
    """Build October-shaped (H x n) car_val / rider_val tables from the rebuilt LP duals.
    car (H x n): rebuilt car_val; wait (H-1 x n x n): rebuilt wait_val (d profit / d one more rider in OD backlog row).
    vshift: October car_val[m] = rebuilt car[m + vshift] (edge-clamped).
    rider_val[m] = agg_j(wait[m - rshift]) (zero outside), agg by rmode."""
    H, n = car.shape
    idx = np.clip(np.arange(H) + vshift, 0, H - 1); V = car[idx]
    agg = {"neg_mean": lambda x: -x.mean(-1), "pos_mean": lambda x: x.mean(-1), "neg_sum": lambda x: -x.sum(-1),
           "neg_max": lambda x: (-x).max(-1), "neg_min": lambda x: (-x).min(-1), "zero": lambda x: 0 * x.mean(-1)}.get(rmode)
    if rmode in ("neg_max_dt", "neg_mean_dt"):            # aggregate only over ODs with a real trip (dt > 0) at the call step
        m = np.broadcast_to(dtmask, wait.shape); x = np.where(m, -wait, np.nan)
        Wa = np.nan_to_num(np.nanmax(x, -1) if rmode == "neg_max_dt" else np.nanmean(x, -1)) if m.any() else np.zeros(wait.shape[:2])
    else:
        Wa = agg(wait)                                    # (H-1, n)
    R = np.zeros((H, n))
    for m in range(H):
        src = m - rshift
        if 0 <= src < Wa.shape[0]: R[m] = Wa[src]
    return V, R


class PriceServeOct(PriceServeMA):
    """Rebuilt coordinator (call every K steps) + October between-call execution."""
    def __init__(self, vshift=0, rmode="neg_mean", rshift=1, use_rider=True, rscale=1.0, **kw):
        kw.pop("kmode", None); kw.pop("serve", None)
        super().__init__(**kw); self.vshift, self.rmode, self.rshift, self.use_rider_oct = int(vshift), rmode, int(rshift), bool(use_rider)
        self.oinfo = None; self.rscale = float(rscale)

    def plan(self, env, o):
        self.update(o); n = o.arr.n
        sync = self.t_sync is None or (o.t - self.t_sync) >= self.K or (o.t - self.t_sync) >= self.H - 1
        if sync:
            pax, reb, info = self.solve_state(o)
            self.planR = info.get("reb_plan")
            if info.get("car_val") is not None:
                V, R = october_info(info["car_val"], info["wait_val"], self.vshift, self.rmode, self.rshift, o.arr.dt[o.t] > 0)
                self.oinfo = {"car_val": V, "rider_val": self.rscale * R}
            else:
                self.oinfo = None
            self.t_sync = o.t; self.stats["syncs"] += 1; self.msgs += 2 * n; self.rounds.append(1)
            return pax, reb
        self.rounds.append(0); k = o.t - self.t_sync
        if self.oinfo is None: pax = greedy_match(o.acc, o.Dnow, o.arr.price[o.t])
        else: pax = price_serve_oct(o, self.oinfo, k, self.use_rider_oct)
        idle = o.acc - pax.sum(1)
        R = self.planR[k] if self.planR is not None and k < len(self.planR) else np.zeros((n, n))
        out = R.sum(1); return pax, R * np.where(out > idle, idle / np.maximum(out, 1e-9), 1.0)[:, None]
