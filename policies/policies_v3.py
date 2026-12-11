"""Tournament controllers (ideas 1-6; idea 7 lives in policies/queue_v3.py). All are built from JSON specs via make_v3.
Base estimator/scenario machinery is the frozen v2 AdaptiveMPC (est="cusum", S=5, sigma=0.1, H=20 = tuned CUSUM-SMPC).
Every option defaults to OFF, in which case TournamentMPC reproduces v2 AdaptiveMPC exactly (tests/test_v3_matches_v2.py)."""
import time
import numpy as np
from scipy.stats import norm
from policies.mpc_lp_v3 import solve_mpc
from policies.policies import greedy_match, ED, Reactive, Obs
from policies.policies_v2 import AdaptiveMPC, make_v2


class TournamentMPC(AdaptiveMPC):
    def __init__(self, floor=None, floor_rho=1.0, floor_lam=0.0, lexi_eps=0.0,                       # idea 1
                 horizon_rule="fixed", h_alpha=0.9, h_min=6, h_max=30, terminal_mode=None, ref_H=30, ref_every=5,  # idea 2
                 scen_mode="random", n_cand=25,                                                          # idea 3
                 fair_lam=0.0, fair_floor_lam=0.0, fair_floor_target=None,                              # idea 5
                 **kw):
        super().__init__(**kw)
        self.floor, self.rho, self.flam, self.leps = floor, floor_rho, floor_lam, lexi_eps
        self.hrule, self.halpha, self.hmin, self.hmax = horizon_rule, h_alpha, h_min, h_max
        self.tmode, self.refH, self.refK = terminal_mode, ref_H, ref_every; self._tv = None; self._tv_t = -99
        self.smode, self.ncand = scen_mode, n_cand
        self.fair_lam, self.ffl, self.fft = fair_lam, fair_floor_lam, fair_floor_target
        self.cum_req = None; self.cum_srv = None; self.debt = None
        self.stats = dict(floor_binding_steps=0, floor_binding_zones=0, H_used=[], extra_solve_s=0.0)

    # ---------------- idea 2: travel-time-aware horizon
    def horizon(self, o):
        if self.hrule != "travel": return self.H
        arr = o.arr; t = o.t
        lam = o.prof[t + 1].copy(); dt = arr.dt[t + 1]
        rt_out = np.array([[arr.rt[t][i, j] if i != j else 0 for j in range(arr.n)] for i in range(arr.n)])
        # relevant time = trip time of a forecast request + time for a vehicle to be repositioned to its origin
        w = lam * (dt > 0); x = []
        for i in range(arr.n):
            for j in range(arr.n):
                if w[i, j] > 0: x.append((dt[i, j] + np.median(rt_out[:, i][rt_out[:, i] > 0]), w[i, j]))
        v, ww = np.array(x).T; o_ = np.argsort(v); cw = np.cumsum(ww[o_]) / ww.sum()
        q = v[o_][np.searchsorted(cw, self.halpha)]
        return int(np.clip(np.ceil(q), self.hmin, self.hmax))

    # ---------------- idea 3: scenario construction
    def _cands(self, o, H, N):
        n = o.arr.n; base = o.prof[o.t + 1:o.t + H]; th = self.theta(o)
        z = self.rng.normal(size=(N, n))
        fac = th[None] * np.exp(-self.sigma ** 2 / 2 + self.sigma * z)
        return np.stack([self.rng.poisson(base * fac[k][None, :, None]) for k in range(N)])      # (N,H-1,n,n)

    def scenarios(self, o, H, S):
        n = o.arr.n; Dn = o.Dnow
        if self.smode == "random" or self.est in ("oracle",) or S == 1:
            return self.forecast(o, H, S), None
        if self.smode == "lhs":                                   # Latin-hypercube stratified lognormal factors
            base = o.prof[o.t + 1:o.t + H]; th = self.theta(o)
            u = (np.argsort(self.rng.random((S, n)), 0) + self.rng.random((S, n))) / S
            fac = th[None] * np.exp(-self.sigma ** 2 / 2 + self.sigma * norm.ppf(u))
            D = np.zeros((S, H, n, n)); D[:, 0] = Dn
            for s in range(S): D[s, 1:] = self.rng.poisson(base * fac[s][None, :, None])
            return D, None
        C = self._cands(o, H, self.ncand)
        if self.smode == "kmeans":                                # classic scenario reduction: k-means on zone-time totals
            X = C.sum(3).reshape(len(C), -1).astype(float)
            cent = X[self.rng.choice(len(X), S, replace=False)]
            for _ in range(20):
                lab = np.argmin(((X[:, None] - cent[None]) ** 2).sum(2), 1)
                cent = np.stack([X[lab == k].mean(0) if (lab == k).any() else cent[k] for k in range(S)])
            lab = np.argmin(((X[:, None] - cent[None]) ** 2).sum(2), 1)
            reps, wts = [], []
            for k in range(S):
                idx = np.where(lab == k)[0]
                if len(idx) == 0: continue
                reps.append(idx[np.argmin(((X[idx] - cent[k]) ** 2).sum(1))]); wts.append(len(idx))
            D = np.zeros((len(reps), H, n, n)); D[:, 0] = Dn; D[:, 1:] = C[reps]
            return D, np.array(wts, float)
        if self.smode == "critical":                              # decision-critical: stratify candidates by LP sensitivity
            t0 = time.perf_counter()
            Dm = np.zeros((1, H, n, n)); Dm[0, 0] = Dn; Dm[0, 1:] = o.prof[o.t + 1:o.t + H] * self.theta(o)[None, :, None]
            _, _, info = solve_mpc(o.arr, o.t, o.acc, o.dacc[:H + 1], Dm, H, return_ub_duals=True)
            self.stats["extra_solve_s"] += time.perf_counter() - t0
            mu = info.get("demand_dual", np.zeros((H, n, n)))[1:]           # $ value of one extra request per (tau,i,j)
            impact = ((C - Dm[0, 1:][None]) * mu[None]).sum((1, 2, 3))      # first-order objective impact (envelope theorem)
            order = np.argsort(impact); qs = (np.arange(S) + 0.5) / S
            reps = order[(qs * len(order)).astype(int)]
            D = np.zeros((S, H, n, n)); D[:, 0] = Dn; D[:, 1:] = C[reps]
            return D, None
        raise ValueError(self.smode)

    # ---------------- idea 5: fairness debt (agents = zones; normative target = equal per-request service opportunity)
    def update_fair(self, o):
        n = o.arr.n
        if self.cum_req is None: self.cum_req = np.zeros(n); self.cum_srv = np.zeros(n)
        if o.t > 0 and hasattr(self, "_last_served"):
            self.cum_srv += self._last_served
        self.cum_req = o.yhist[:o.t].sum(0) if o.t > 0 else np.zeros(n)
        tot = self.cum_req.sum(); sbar = self.cum_srv.sum() / tot if tot > 0 else 1.0
        self.debt = sbar * self.cum_req - self.cum_srv                     # >0: zone served below the system-wide rate
        dep = np.where(self.cum_req > 0, self.debt / np.maximum(self.cum_req, 1.0), 0.0)
        return np.maximum(dep, 0.0), sbar

    def plan(self, env, o):
        self.update(o)
        H = self.horizon(o); self.stats["H_used"].append(H); S = self.S
        D, wts = self.scenarios(o, H, S if self.est != "oracle" else 1)
        bonus = np.full(o.arr.n, float(self.bonus)) if self.bonus else None
        floor = None
        if self.fair_lam or self.ffl:
            dep, sbar = self.update_fair(o)
            if self.fair_lam:
                bonus = (bonus if bonus is not None else 0.0) + self.fair_lam * dep
            if self.ffl:                                                    # static per-step fairness floor (baseline)
                tgt = self.fft if self.fft is not None else sbar
                floor = {"kind": "soft", "L": np.minimum(o.acc, tgt * o.Dnow.sum(1)), "lam": self.ffl}
        if self.floor:
            g = greedy_match(o.acc, o.Dnow, o.arr.price[o.t]).sum(1)
            if self.floor == "hard": floor = {"kind": "hard", "L": self.rho * g}
            elif self.floor == "soft": floor = {"kind": "soft", "L": self.rho * g, "lam": self.flam}
            elif self.floor == "lexi": floor = {"kind": "total", "L": (1 - self.leps) * g.sum()}
        term = None
        if self.tmode == "dual_ref":
            if self._tv is None or o.t - self._tv_t >= self.refK:          # periodic long-horizon reference solve
                t0 = time.perf_counter()
                Dr = np.zeros((1, self.refH, o.arr.n, o.arr.n)); Dr[0, 0] = o.Dnow
                Dr[0, 1:] = o.prof[o.t + 1:o.t + self.refH] * self.theta(o)[None, :, None]
                dr = np.array([[env.dacc[i][o.t + k] for i in range(o.arr.n)] for k in range(self.refH + 1)])
                _, _, inf = solve_mpc(o.arr, o.t, o.acc, dr, Dr, self.refH, return_duals_at=H)
                self.stats["extra_solve_s"] += time.perf_counter() - t0
                self._tv = np.maximum(inf.get("vehicle_value", np.zeros(o.arr.n)), 0.0); self._tv_t = o.t
            term = self._tv
        dacc = o.dacc[:H + 1] if o.dacc.shape[0] >= H + 1 else np.array([[env.dacc[i][o.t + k] for i in range(o.arr.n)] for k in range(H + 1)])
        pax, reb, info = solve_mpc(o.arr, o.t, o.acc, dacc, D, H, scen_w=wts, zone_bonus=bonus, floor=floor, terminal=term)
        self.solve_times.append(info["solve_s"])
        if pax is None:
            self.fail += 1; pax = greedy_match(o.acc, o.Dnow, o.arr.price[o.t]); reb = np.zeros_like(pax)
        if info.get("floor_binding_zones"):
            self.stats["floor_binding_steps"] += 1; self.stats["floor_binding_zones"] += info["floor_binding_zones"]
        self._last_served = np.minimum(pax, o.Dnow).sum(1)
        return pax, reb


# ---------------- idea 4: decision-time policy selection
class RiskGate:
    """Each step chooses between the tuned CUSUM-SMPC plan and the Reactive rule using only past information.
    mode="alarm": use Reactive rebalancing for k steps after any CUSUM alarm (simple detector-triggered switching)
    mode="ferr" : use Reactive when the CUSUM forecast's recent aggregate error exceeds thr (threshold fallback)
    mode="lcb"  : regret-aware: track each controller's realised per-step profit while it was active (bandit with
                  forced exploration eps); choose the arm with the higher lower-confidence bound."""
    joint = True

    def __init__(self, mode="ferr", thr=0.25, k=3, eps=0.1, seed=0, mpc_spec=None, **kw):
        spec = dict(mpc_spec); spec.pop("kind", None)
        self.mpc = TournamentMPC(seed=seed, **spec); self.reac = ReactiveFluid(k=3)   # floor(acc): MPC steps leave fractional idle counts
        self.mode, self.thr, self.k, self.eps = mode, thr, k, eps; self.rng = np.random.default_rng(seed + 7)
        self.until = -1; self.hist = {"mpc": [], "reac": []}; self.choice = []; self.fail = 0; self.alarms = []
        self.prev_fc = None
        self.theta = self.mpc.theta

    def _use_reactive(self, o):
        if self.mode == "alarm":
            if len(self.mpc.alarms) and self.mpc.alarms[-1][0] == o.t: self.until = o.t + self.k
            return o.t <= self.until
        if self.mode == "ferr":
            if o.t < 3 or self.prev_fc is None: return False
            err = np.abs(self.prev_fc - o.yhist[o.t]).sum() / max(1.0, o.yhist[o.t].sum())
            return err > self.thr
        if self.mode == "lcb":
            if self.rng.random() < self.eps or min(len(self.hist["mpc"]), len(self.hist["reac"])) < 2:
                return self.rng.random() < 0.5
            lcb = {a: np.mean(v) - np.std(v) / np.sqrt(len(v)) for a, v in self.hist.items()}
            return lcb["reac"] > lcb["mpc"]
        return False

    def plan(self, env, o):
        pax, reb = self.mpc.plan(env, o)                                  # estimator always updated (keeps state consistent)
        self.prev_fc = o.prof[o.t + 1].sum(1) * self.mpc.theta(o)
        use_r = self._use_reactive(o); self.choice.append(int(use_r))
        if use_r:
            pax = greedy_match(o.acc, o.Dnow, o.arr.price[o.t]); self._pending = "reac"; return pax, None
        self._pending = "mpc"; return pax, reb

    def rebalance(self, env, o):
        return self.reac.rebalance(env, o)

    def record(self, profit_step):
        self.hist[self._pending].append(profit_step)


# ---------------- idea 6: decentralised zone agents with price-based coordination
class ZoneAuction:
    """Zones are agents. Matching is local (each zone serves its own requests, greedy by price).
    Rebalancing is negotiated between zone agents. Each zone values its k-th extra vehicle by its OWN forecast:
        MV_i(k) = pbar_i * P(D_i >= supply_i + k),  D_i ~ Poisson(forecast departures over the next `win` steps)
    with forecast = historical profile x CUSUM multiplier (the same estimator as tuned CUSUM-SMPC).
      mech="greedy"     : decentralised nearest-surplus heuristic (no prices): deficit zones pull from nearest surplus zones
      mech="clock"      : ascending-price clock auction per selling zone (conventional distributed auction): buyers bid
                          MV_i(k) - travel cost; sellers supply units whose own value <= price; prices rise on excess demand
      mech="clock_tt"   : same, but a buyer only values demand AFTER the vehicle would arrive (travel-time-aware bids)
    misreport: {"zone": i, "factor": f} -> agent i inflates its forecast by f (strategic-report test). No incentive-
    compatibility claim is made (this is not a VCG mechanism). Messages = bids + price announcements."""
    joint = False

    def __init__(self, mech="clock", win=10, eps=0.5, max_rounds=400, K=60, misreport=None, seed=0, mpc_spec=None, **kw):
        spec = dict(mpc_spec or {"est": "cusum", "cusum_h": 5.0}); spec.pop("kind", None); spec["S"] = 1
        self.est = TournamentMPC(seed=seed, **spec)
        self.mech, self.win, self.eps, self.maxr, self.K, self.mis = mech, win, eps, max_rounds, K, misreport
        self.msgs = 0; self.rounds = []; self.fail = 0; self.alarms = []; self.theta = self.est.theta

    def _forecast(self, o, i, delay=0):
        f = o.prof[o.t + 1 + delay:o.t + 1 + self.win].sum(2)[:, i].sum() * self.est.theta(o)[i]
        if self.mis and self.mis["zone"] == i: f *= self.mis["factor"]
        return max(f, 1e-9)

    def _pbar(self, o, i):
        arr = o.arr; t = o.t + 1; lam = arr.lam[t][i]; dt = arr.dt[t][i]
        return float(((arr.price[t][i] - arr.beta * dt) * lam).sum() / max(lam.sum(), 1e-9))

    def rebalance(self, env, o):
        from scipy.stats import poisson
        self.est.update(o)
        arr = o.arr; n = arr.n; t = o.t; K = self.K
        idle = np.array([env.acc[i][t + 1] for i in range(n)], float)
        incoming = np.array([sum(env.dacc[i][t + k] for k in range(1, self.win)) for i in range(n)])
        supply = idle + incoming; rt = arr.rt[t].astype(int); cost = arr.beta * rt
        pb = np.array([self._pbar(o, i) for i in range(n)]); F = np.array([self._forecast(o, i) for i in range(n)])
        k = np.arange(1, K + 1)
        mv = pb[:, None] * poisson.sf(supply[:, None] + k[None] - 1, F[:, None])            # buyer value of k-th extra car
        own = pb[:, None] * poisson.sf(supply[:, None] - k[None], F[:, None])               # value lost by selling r-th car
        avail = np.floor(idle).astype(int); flows = np.zeros((n, n))
        if self.mech == "greedy":
            deficit = np.maximum(0, np.round(F - supply)).astype(int); surplus = np.maximum(0, np.minimum(avail, np.round(supply - F))).astype(int)
            for i in np.argsort(-deficit):
                for j in np.argsort(rt[:, i]):
                    if j == i or deficit[i] <= 0: continue
                    g = min(deficit[i], surplus[j])
                    if g > 0: flows[j, i] += g; surplus[j] -= g; deficit[i] -= g
                self.msgs += 1 + n                                                         # one request + n replies
            self.rounds.append(1)
        else:
            cache = {}
            def val(i, j, kk):                                                             # buyer i's value of its kk-th car from j
                if self.mech == "clock": return mv[i, kk]
                d = int(rt[j, i]); key = (i, d)
                if key not in cache: cache[key] = pb[i] * poisson.sf(supply[i] + k - 1, self._forecast(o, i, delay=d))
                return cache[key][kk]
            price = np.zeros(n); r_ = 0
            while r_ < self.maxr:
                r_ += 1; dem = np.zeros(n, int); alloc = []
                cap = np.array([min(avail[j], int((own[j] <= price[j]).sum())) for j in range(n)])   # units sellers offer
                got = np.zeros(n, int)
                for i in range(n):
                    while got[i] < K:
                        tot = price + cost[:, i]; tot[i] = np.inf; j = int(np.argmin(tot))
                        if val(i, j, got[i]) - tot[j] <= self.eps: break
                        dem[j] += 1; alloc.append((j, i)); got[i] += 1
                    self.msgs += 1
                excess = dem - cap; self.msgs += n
                if (excess <= 0).all():
                    for j, i in alloc: flows[j, i] += 1
                    break
                price[excess > 0] += self.eps * np.maximum(1, excess[excess > 0] / 5)
            else:
                for j, i in alloc:                                                         # round limit: allocate within capacity
                    if flows[j].sum() < cap[j]: flows[j, i] += 1
            self.rounds.append(r_)
        return [float(flows[i, j]) if i != j else 0.0 for (i, j) in env.edges]


def make_v3(spec, seed):
    spec = dict(spec); kind = spec.get("kind")
    if kind in ("ed", "reactive"): return make_v2(spec, seed)
    if kind == "mpc":
        s = dict(spec); s.pop("kind"); return TournamentMPC(seed=seed, **s)
    if kind == "riskgate":
        s = dict(spec); s.pop("kind"); return RiskGate(seed=seed, **s)
    if kind == "auction":
        s = dict(spec); s.pop("kind"); return ZoneAuction(seed=seed, **s)
    raise ValueError(kind)


# ---------------- idea 7: queue-aware MPC (only meaningful inside the queue environment of run_v3)
class QueueAwareMPC(TournamentMPC):
    def __init__(self, p_plan=0.3, wait_cost=0.0, **kw):
        super().__init__(**kw); self.p_plan, self.wc = p_plan, wait_cost

    def plan(self, env, o):
        from policies.mpc_lp_queue import solve_mpc_queue
        self.update(o); H, S = self.H, self.S
        D = self.forecast(o, H, S)
        pax, reb, info = solve_mpc_queue(o.arr, o.t, o.acc, o.dacc[:H + 1], D, H, self.p_plan, self.wc)
        self.solve_times.append(info["solve_s"])
        if pax is None:
            self.fail += 1; pax = greedy_match(o.acc, o.Dnow, o.arr.price[o.t]); reb = np.zeros_like(pax)
        return pax, reb


_make_v3_inner = make_v3


def make_v3(spec, seed):
    if spec.get("kind") == "queue_mpc":
        s = dict(spec); s.pop("kind"); return QueueAwareMPC(seed=seed, **s)
    return _make_v3_inner(spec, seed)


class ReactiveFluid(Reactive):
    """Reactive rule for the queue environment, where fluid (fractional) passenger service makes idle counts fractional.
    Identical to v1 Reactive except the vehicle total uses floor(acc_i), so the upstream integer rebalancing LP stays feasible."""
    def rebalance(self, env, o):
        from src.algos.reb_flow_solver import solveRebFlow_pulp
        n = env.nregion; tot = sum(np.floor(env.acc[i][o.t + 1]) for i in range(n))
        y = o.yhist[max(0, o.t - self.k + 1):o.t + 1].mean(0) + 1e-3
        share = y / y.sum()
        return solveRebFlow_pulp(env, {i: int(np.floor(share[i] * tot)) for i in range(n)})


_make_v3_inner2 = make_v3


def make_v3(spec, seed):
    if spec.get("kind") == "reactive_fluid": return ReactiveFluid(k=spec.get("k", 3))
    return _make_v3_inner2(spec, seed)
