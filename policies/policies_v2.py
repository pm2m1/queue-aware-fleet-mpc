"""v2 controllers. Every policy is built from a JSON-able spec, e.g.
  {"kind":"mpc","est":"bocpd","S":5,"hazard":0.01,"a0":4}
so tuned configurations are data (configs/*.json), not code.

Information rules are those of v1 (policies.Obs): deployable policies see fleet state, committed arrivals,
requests observed at the current step, past requests, and the historical profile. Only est="oracle" sees the future.

Estimators of the per-zone demand multiplier theta_i (forecast = historical profile x theta_i):
  none  : theta = 1                                   (point MPC / plain SMPC)
  ewma  : exponentially weighted observed/expected ratio
  cusum : two-sided Poisson CUSUM; theta = 1 until an alarm, then the Gamma-posterior mean of the data since
          the CUSUM change estimate (a hard reset)
  bocpd : Bayesian online run-length posterior, Gamma-Poisson with seasonal exposure; theta = posterior mean,
          updated every step (no alarm is used anywhere in the controller)
  oracle: true future demand (privileged reference)
Scenario generation (S>1):
  unc="fixed"     : theta x LogNormal(-s^2/2, s) zone factor, then Poisson      (v1 SMPC / CUSUM-SMPC / EWMA-SMPC)
  unc="posterior" : theta_s ~ run-length-mixture Gamma posterior, then Poisson    (BOCPD posterior predictive)
  corr=True       : zone draws are rank-coupled (common quantile across zones) instead of independent.
Diagnostic-only options: terminal value ("terminal": kappa), match_first, global_local (bocpd)."""
import numpy as np
from scipy.stats import norm
from policies.mpc_lp_v2 import solve_mpc
from policies.policies import greedy_match, ED, Reactive, Obs   # unchanged v1 rule-based baselines
from detector.detectors import BOCPD, PoissonCUSUM, EWMARatio


class AdaptiveMPC:
    joint = True

    def __init__(self, est="none", H=10, S=1, sigma=0.25, unc="fixed", corr=False, alpha=0.3, cusum_h=5.0,
                 cusum_up=1.5, cusum_dn=0.67, hazard=0.01, a0=4.0, rmax=300, terminal=None, match_first=False,
                 global_local=False, service_bonus=0.0, seed=0, name="mpc", **kw):
        self.est, self.H, self.S, self.sigma, self.unc, self.corr = est, int(H), int(S), float(sigma), unc, corr
        self.alpha, self.ch, self.cu, self.cd, self.hz, self.a0, self.rmax = alpha, cusum_h, cusum_up, cusum_dn, hazard, a0, rmax
        self.terminal, self.match_first, self.gl = terminal, match_first, global_local
        self.bonus = float(service_bonus); self._arr_plan = None   # $ added per served request in the PLANNING objective only
        self.rng = np.random.default_rng(seed); self.name = name
        self.det = None; self.gdet = None; self.alarms = []; self.fail = 0; self.solve_times = []; self.trace = []

    # ---------------- estimator
    def update(self, o):
        n = o.arr.n; t = o.t; lam = o.prof[t].sum(1); y = o.yhist[t]
        if self.est == "none" or self.est == "oracle": return
        if self.det is None:
            mk = {"ewma": lambda: EWMARatio(self.alpha),
                  "cusum": lambda: PoissonCUSUM(self.cu, self.cd, self.ch, self.a0, self.a0),
                  "bocpd": lambda: BOCPD(self.a0, self.a0, self.hz, rmax=self.rmax)}[self.est]
            self.det = [mk() for _ in range(n)]
            if self.gl: self.gdet = BOCPD(self.a0, self.a0, self.hz, rmax=self.rmax)
        g = 1.0
        if self.gl:
            self.gdet.update(y.sum(), lam.sum()); g = self.gdet.theta()
        for i in range(n):
            r = self.det[i].update(y[i], lam[i] * g)
            if self.est == "cusum" and r: self.alarms.append((t, i))

    def theta(self, o):
        if self.est in ("none", "oracle") or self.det is None: return np.ones(o.arr.n)
        th = np.array([d.theta() for d in self.det])
        return th * (self.gdet.theta() if self.gl else 1.0)

    def theta_scen(self, o, S):
        n = o.arr.n
        if self.unc == "posterior" and self.est == "bocpd":
            dr = np.stack([d.theta_samples(self.rng, S) for d in self.det], 1)          # (S,n) independent draws
            if self.gl: dr = dr * self.gdet.theta_samples(self.rng, S)[:, None]          # shared global factor
            if self.corr: dr = np.sort(dr, 0)[self.rng.permutation(S)]                  # rank-couple zones
            return dr
        th = self.theta(o)
        if self.sigma <= 0: return np.repeat(th[None], S, 0)
        z = self.rng.normal(size=(S, 1)) if self.corr else self.rng.normal(size=(S, n))
        return th[None] * np.exp(-self.sigma ** 2 / 2 + self.sigma * z)

    # ---------------- planning
    def forecast(self, o, H, S):
        n = o.arr.n
        if self.est == "oracle":
            return o._future[None, :H]
        base = o.prof[o.t + 1:o.t + H]
        D = np.zeros((S, H, n, n)); D[:, 0] = o.Dnow
        if S == 1:
            D[0, 1:] = base * self.theta(o)[None, :, None]; return D
        th = self.theta_scen(o, S)
        for s in range(S):
            D[s, 1:] = self.rng.poisson(base * th[s][None, :, None])
        return D

    def terminal_value(self, o, H):
        if not self.terminal: return None
        arr = o.arr; t2 = min(o.t + H, arr.Tm - 1); t3 = min(o.t + 2 * H, arr.Tm)
        F = (o.prof[t2:t3].sum(2) * self.theta(o)[None]).sum(0)                       # forecast departures after horizon
        dt = np.maximum(arr.dt[t2], 1)
        pbar = np.where(arr.lam[t2] > 0, arr.price[t2] - arr.beta * dt, 0)
        pz = (pbar * arr.lam[t2]).sum(1) / np.maximum(arr.lam[t2].sum(1), 1e-9)       # avg trip profit from zone
        supply = np.maximum(o.acc, 1.0)
        return self.terminal * pz * F / (F + supply)                                  # diminishing marginal value

    def plan(self, env, o):
        self.update(o)
        H, S = self.H, self.S
        D = self.forecast(o, H, S if self.est != "oracle" else 1)
        p0 = greedy_match(o.acc, o.Dnow, o.arr.price[o.t]) if self.match_first else None
        arr = o.arr
        if self.bonus:                                   # planning copy with price + bonus; the simulator's reward is untouched
            if self._arr_plan is None:
                import copy; self._arr_plan = copy.copy(o.arr); self._arr_plan.price = o.arr.price + self.bonus * (o.arr.dt > 0)
            arr = self._arr_plan
        pax, reb, info = solve_mpc(arr, o.t, o.acc, o.dacc[:H + 1], D, H, terminal=self.terminal_value(o, H), pax0_fixed=p0)
        self.solve_times.append(info["solve_s"])
        if pax is None:
            self.fail += 1; pax = greedy_match(o.acc, o.Dnow, o.arr.price[o.t]); reb = np.zeros_like(pax)
        self.trace.append(dict(t=o.t, obj=info["obj"], theta=self.theta(o).round(4).tolist()))
        return pax, reb


def make_v2(spec, seed):
    spec = dict(spec); kind = spec.pop("kind")
    if kind == "ed": return ED()
    if kind == "reactive": return Reactive(k=spec.get("k", 3))
    if kind == "mpc": return AdaptiveMPC(seed=seed, **spec)
    raise ValueError(kind)
