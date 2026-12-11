"""Add-ons on top of QueueAware-MPC (idea 7). New file; frozen v2/v3 code is imported, never edited.
  q2      : QueueAware-MPC with the S3b solver fix (HiGHS IPM, 60 s) = the base every add-on is compared with.
  A  lbl  : "look before you leap" - after a CUSUM alarm in zone i, keep two hypotheses: H1 the shift is real (new level),
            H0 false alarm (pre-alarm level). P(H1) is updated every step by the Poisson likelihood ratio of the new
            observations. Planning scenarios are stratified: a fraction P(H1) of them use the new level, the rest the old.
            Ablation lbl_mean: same P(H1), but one mixed level theta = p*new + (1-p)*old (no scenario split).
  B  cens : censoring-corrected demand. In the balking environment (run_v4 --balk-kappa) riders who see a long expected
            wait never request. The platform knows its own conversion curve b = 1-exp(-kappa*W), W = backlog/idle, and
            corrects observed arrivals y/(1-b) before change detection and forecasting.
  C  ma   : multi-agent execution with event-triggered coordination. A coordinator solves the queue LP only at sync steps;
            between syncs each zone agent serves its own queue greedily and follows its row of the last plan, scaled to
            its idle vehicles. Sync when any zone's detector alarms (event) or every K steps.
  D  pat  : online patience learning. Per-zone Beta posterior of the abandonment probability, from observed queue survival:
            survivors = backlog now, trials = unserved last step (both observable). The LP uses the per-zone posterior mean."""
import time
import numpy as np
from policies.policies import greedy_match
from policies.policies_v3 import QueueAwareMPC, make_v3
from policies.mpc_lp_queue_v2 import solve_mpc_queue


class Q2(QueueAwareMPC):
    """QueueAware-MPC, IPM solver. Subclasses override hooks: obs_y (detector input), theta_scen, p_vec."""
    def __init__(self, **kw):
        super().__init__(**kw); self.stats = dict(self.stats); self.stats.update(syncs=0, p_hat=[], lbl_p=[])

    def obs_y(self, o): return o.yhist[o.t]

    def update(self, o):                       # same CUSUM machinery as v2, but the detector input can be corrected
        y = self.obs_y(o)
        if self.det is None:
            from detector.detectors import PoissonCUSUM
            self.det = [PoissonCUSUM(self.cu, self.cd, self.ch, self.a0, self.a0) for _ in range(o.arr.n)]
        lam = o.prof[o.t].sum(1); self._new_alarm = []
        for i in range(o.arr.n):
            if self.det[i].update(y[i], lam[i]): self.alarms.append((o.t, i)); self._new_alarm.append(i)

    def p_vec(self, o): return self.p_plan

    def solve(self, o, return_plan=False):
        H, S = self.H, self.S
        D = self.forecast(o, H, S)
        t0 = time.perf_counter()
        pax, reb, info = solve_mpc_queue(o.arr, o.t, o.acc, o.dacc[:H + 1], D, H, self.p_vec(o), self.wc, return_plan=return_plan)
        self.solve_times.append(time.perf_counter() - t0)
        if pax is None:
            self.fail += 1; pax = greedy_match(o.acc, o.Dnow, o.arr.price[o.t]); reb = np.zeros_like(pax)
        return pax, reb, info

    def plan(self, env, o):
        self.update(o); pax, reb, _ = self.solve(o); return pax, reb


class LBL(Q2):
    def __init__(self, prior=0.5, mode="split", lo_clip=6.0, **kw):
        super().__init__(**kw); self.prior, self.mode, self.clip = prior, mode, lo_clip
        self.lo = None; self.old = None; self.active = None

    def update(self, o):
        n = o.arr.n
        if self.det is not None: prev = np.array([d.theta() for d in self.det])
        else: prev = np.ones(n)
        super().update(o)
        if self.lo is None: self.lo = np.zeros(n); self.old = np.ones(n); self.active = np.zeros(n, bool)
        y = self.obs_y(o); lam = o.prof[o.t].sum(1); new = np.array([d.theta() for d in self.det])
        for i in range(n):
            if i in self._new_alarm:                       # open (or reopen) the hypothesis pair
                self.active[i] = True; self.old[i] = prev[i]; self.lo[i] = np.log(self.prior / (1 - self.prior))
            elif self.active[i]:                           # Poisson log-likelihood ratio of this step's count
                l1, l0 = max(new[i] * lam[i], 1e-6), max(self.old[i] * lam[i], 1e-6)
                self.lo[i] = np.clip(self.lo[i] + y[i] * np.log(l1 / l0) - (l1 - l0), -self.clip, self.clip)
                if abs(self.lo[i]) >= self.clip: self.active[i] = False      # resolved
                if self.lo[i] <= -self.clip:                  # resolved as false alarm: restore the old level in the detector
                    d = self.det[i]; L = max(sum(d.seg_l), 10.0 * lam[i]); d.seg_y, d.seg_l = [self.old[i] * L], [L]
        self.stats["lbl_p"].append(float(np.mean(self.p1()[self.active])) if self.active.any() else np.nan)

    def p1(self): return 1.0 / (1.0 + np.exp(-self.lo))

    def theta_scen(self, o, S):
        n = o.arr.n; new = self.theta(o); p = self.p1(); act = self.active
        if self.mode == "mean":
            base = np.where(act, p * new + (1 - p) * self.old, new); th = np.repeat(base[None], S, 0)
        else:
            u = (np.arange(S) + 0.5) / S
            th = np.where(act[None] & (u[:, None] >= p[None]), self.old[None], new[None])     # stratified hypotheses
        z = self.rng.normal(size=(S, n))
        return th * np.exp(-self.sigma ** 2 / 2 + self.sigma * z)


class Censored(Q2):
    """Detector and forecast run on demand corrected for balking (needs o.balk_kappa from run_v4)."""
    def __init__(self, kappa=0.3, **kw):
        super().__init__(**kw); self.kappa = kappa

    def bhat(self, o):
        backlog = np.maximum(o.Dnow.sum(1) - o.yhist[o.t], 0.0)            # waiting riders (observable)
        W = backlog / np.maximum(o.acc, 1.0)
        return 1.0 - np.exp(-self.kappa * W)

    def obs_y(self, o): return o.yhist[o.t] / np.maximum(1.0 - self._b, 0.05)

    def update(self, o):
        self._b = self.bhat(o); super().update(o)


class MultiAgent(Q2):
    def __init__(self, K=5, event=True, **kw):
        super().__init__(**kw); self.K, self.event = K, event; self.t_sync = None; self.planR = None
        self.msgs = 0; self.rounds = []

    def plan(self, env, o):
        self.update(o); n = o.arr.n
        sync = self.t_sync is None or (o.t - self.t_sync) >= self.K or (self.event and len(self._new_alarm) > 0) \
            or (o.t - self.t_sync) >= self.H
        if sync:
            pax, reb, info = self.solve(o, return_plan=True)
            self.planR = info.get("reb_plan"); self.t_sync = o.t; self.stats["syncs"] += 1
            self.msgs += 2 * n; self.rounds.append(1)                         # n state reports + n plan rows
            return pax, reb
        self.rounds.append(0)
        pax = greedy_match(o.acc, o.Dnow, o.arr.price[o.t])                    # local agent: serve own queue
        idle = o.acc - pax.sum(1); k = o.t - self.t_sync
        R = self.planR[k] if self.planR is not None and k < len(self.planR) else np.zeros((n, n))
        out = R.sum(1); scale = np.where(out > idle, idle / np.maximum(out, 1e-9), 1.0)
        reb = R * np.maximum(scale, 0.0)[:, None]
        return pax, reb


class Patience(Q2):
    def __init__(self, prior_strength=20.0, **kw):
        super().__init__(**kw); self.ps = prior_strength; self.a = None; self.prev = None

    def update(self, o):
        n = o.arr.n
        if self.a is None: self.a = np.full(n, self.p_plan * self.ps); self.b = np.full(n, (1 - self.p_plan) * self.ps)
        if self.prev is not None:
            unserved, = (self.prev,)
            surv = np.maximum(o.Dnow.sum(1) - o.yhist[o.t], 0.0)                # backlog now = survivors of last step
            surv = np.minimum(surv, unserved); ab = np.maximum(unserved - surv, 0.0)
            self.a += ab; self.b += surv
        super().update(o)

    def p_vec(self, o):
        p = self.a / (self.a + self.b); self.stats["p_hat"].append(float(np.mean(p))); return p

    def plan(self, env, o):
        pax, reb = super().plan(env, o)
        self.prev = np.maximum(o.Dnow.sum(1) - pax.sum(1), 0.0)               # unserved after this step's service
        return pax, reb


def make_v4(spec, seed):
    k = spec.get("kind"); s = dict(spec); s.pop("kind", None)
    cls = {"q2": Q2, "lbl": LBL, "cens": Censored, "ma": MultiAgent, "pat": Patience}.get(k)
    if cls is None: return make_v3(spec, seed)
    return cls(seed=seed, **s)
