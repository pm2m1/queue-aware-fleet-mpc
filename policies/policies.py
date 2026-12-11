"""All controllers evaluated on the RL4AMOD macro simulator.

Information rules (enforced by what `Obs` exposes):
  deployable policies see: fleet state (acc, committed arrivals), the requests observed at the
  current step t, the history of observed requests (< t), and the historical demand profile.
  Only `oracle_pf` receives future realised demand; only `*_oracleCP` receive the true change time.
"""
import numpy as np
from policies.mpc_lp import solve_mpc
from detector.detectors import BOCPD, PoissonCUSUM, EWMARatio


def greedy_match(acc, Dnow, price):
    """Exact optimum of RL4AMOD's matching LP (max revenue s.t. per-origin supply, per-OD demand):
    the LP separates by origin, so a price-sorted fill is optimal."""
    n = len(acc); pax = np.zeros((n, n))
    for i in range(n):
        left = acc[i]
        for j in np.argsort(-price[i]):
            if left <= 0: break
            q = min(left, Dnow[i, j]); pax[i, j] = q; left -= q
    return pax


class Obs:
    def __init__(self, t, acc, dacc, Dnow, yhist, prof, arr, future=None, true_cp=None):
        self.t, self.acc, self.dacc, self.Dnow, self.yhist, self.prof, self.arr = t, acc, dacc, Dnow, yhist, prof, arr
        self._future, self._true_cp = future, true_cp


# ------------------------------------------------------------------ rule-based
class ED:
    """RL4AMOD EqualDistribution (verbatim logic): equalise idle vehicles across zones."""
    joint = False; name = "ed"
    def __init__(self, **k): pass
    def rebalance(self, env, o):
        from src.algos.reb_flow_solver import solveRebFlow_pulp
        n = env.nregion; tot = sum(env.acc[i][o.t + 1] for i in range(n))
        return solveRebFlow_pulp(env, {i: int(tot / n) for i in range(n)})


class Reactive:
    """Rule-based reactive allocator: idle vehicles are redistributed in proportion to the
    requests observed in each zone over the last `k` steps (no forecast, no look-ahead)."""
    joint = False; name = "reactive"
    def __init__(self, k=3, **kw): self.k = k
    def rebalance(self, env, o):
        from src.algos.reb_flow_solver import solveRebFlow_pulp
        n = env.nregion; tot = sum(env.acc[i][o.t + 1] for i in range(n))
        y = o.yhist[max(0, o.t - self.k + 1):o.t + 1].mean(0) + 1e-3
        share = y / y.sum()
        return solveRebFlow_pulp(env, {i: int(np.floor(share[i] * tot)) for i in range(n)})


# ------------------------------------------------------------------ MPC family
class MPCBase:
    joint = True
    def __init__(self, H=6, S=1, sigma=0.0, seed=0, name="mpc", **kw):
        self.H0, self.S, self.sigma, self.name = H, S, sigma, name
        self.rng = np.random.default_rng(seed)
        self.solve_times = []; self.fail = 0; self.log = []

    # hooks
    def update(self, o): pass
    def theta(self, o): return np.ones(o.arr.n)
    def theta_scen(self, o, S): return np.repeat(self.theta(o)[None], S, 0)
    def horizon(self, o): return self.H0
    def reserve(self, o): return None

    def forecast(self, o, H, S):
        n = o.arr.n
        base = o.prof[o.t + 1:o.t + H]                        # (H-1,n,n) historical profile
        th = self.theta_scen(o, S)                            # (S,n)
        D = np.zeros((S, H, n, n)); D[:, 0] = o.Dnow
        for s in range(S):
            mean = base * th[s][None, :, None]
            if self.sigma > 0:
                mean = mean * np.exp(self.rng.normal(-self.sigma ** 2 / 2, self.sigma, (1, n, 1)))
            D[s, 1:] = self.rng.poisson(mean) if S > 1 else mean
        return D

    def plan(self, env, o):
        self.update(o)
        H = self.horizon(o); S = self.S
        D = self.forecast(o, H, S)
        pax, reb, info = solve_mpc(o.arr, o.t, o.acc, o.dacc[:H + 1], D, H, reserve=self.reserve(o))
        self.solve_times.append(info["solve_s"])
        if pax is None:                                       # fail-safe: myopic matching, no rebalancing
            self.fail += 1
            pax = greedy_match(o.acc, o.Dnow, o.arr.price[o.t]); reb = np.zeros_like(pax)
        self.log.append(dict(t=o.t, H=H, theta_mean=float(np.mean(self.theta(o)))))
        return pax, reb


class PointMPC(MPCBase):
    """Ordinary MPC-Forecast: historical profile as point forecast, fixed horizon."""


class OraclePF(MPCBase):
    """Perfect-foresight receding-horizon MPC (privileged reference; NOT an upper bound in general,
    because it is still myopic beyond H and re-plans)."""
    def forecast(self, o, H, S):
        return o._future[None, :H]


class EWMAMPC(MPCBase):
    """Simple adaptive MPC: profile x EWMA ratio of observed/expected per zone. No detection."""
    def __init__(self, alpha=0.3, **k):
        super().__init__(**k); self.alpha = alpha; self.est = None
    def update(self, o):
        n = o.arr.n
        if self.est is None: self.est = [EWMARatio(self.alpha) for _ in range(n)]
        lam = o.prof[o.t].sum(1)
        for i in range(n): self.est[i].update(o.yhist[o.t, i], lam[i])
    def theta(self, o): return np.array([e.theta() for e in self.est])


class ShiftAware(MPCBase):
    """Shift-aware (stochastic) MPC. Detector in {'bocpd','cusum','oracle'}; every knob switchable:
       use_reset   : forecast multiplier from the detector's post-change estimate (else theta=1)
       use_unc     : scenario spread from the detector's posterior (else fixed sigma)
       use_horizon : H -> H_short while a recent change is flagged
       use_reserve : keep rho of idle vehicles un-rebalanced in flagged zones"""
    def __init__(self, detector="bocpd", use_reset=True, use_unc=True, use_horizon=True, use_reserve=True,
                 H_short=3, rho=0.3, thr=0.5, w=5, hazard=1 / 100, a0=4.0, cusum_h=5.0, flag_steps=6, **k):
        super().__init__(**k)
        self.det_kind, self.use_reset, self.use_unc, self.use_h, self.use_res = detector, use_reset, use_unc, use_horizon, use_reserve
        self.Hs, self.rho, self.thr, self.w, self.hz, self.a0, self.ch, self.flag_steps = H_short, rho, thr, w, hazard, a0, cusum_h, flag_steps
        self.det = None; self.alarms = []

    def update(self, o):
        n = o.arr.n; t = o.t
        lam = o.prof[t].sum(1); y = o.yhist[t]
        if self.det is None:
            self.det = [BOCPD(self.a0, self.a0, self.hz, w=self.w) if self.det_kind == "bocpd" else
                        PoissonCUSUM(h=self.ch, a0=self.a0, b0=self.a0) for _ in range(n)]
            self.flag_until = np.full(n, -1); self.cp_start = np.full(n, -1)
        for i in range(n):
            if self.det_kind == "bocpd":
                s = self.det[i].update(y[i], lam[i]); hit = s > self.thr
            elif self.det_kind == "cusum":
                hit = self.det[i].update(y[i], lam[i])
            else:                                             # oracle change-point timing
                self.det[i].seg_y.append(y[i]); self.det[i].seg_l.append(lam[i]); self.det[i].t += 1
                hit = (o._true_cp is not None and t == o._true_cp[0] and i in o._true_cp[1])
                if hit:
                    self.det[i].seg_y, self.det[i].seg_l = [y[i]], [lam[i]]; self.det[i].alarmed_at = self.det[i].t
            if hit:
                if self.flag_until[i] < t: self.alarms.append((t, i))
                self.flag_until[i] = t + self.flag_steps

    def flagged(self, o): return self.flag_until >= o.t

    def theta(self, o):
        if not self.use_reset: return np.ones(o.arr.n)
        return np.array([d.theta() for d in self.det])

    def theta_scen(self, o, S):
        th = self.theta(o)
        if not (self.use_unc and self.det_kind == "bocpd") or S == 1:
            return np.repeat(th[None], S, 0)
        if not self.use_reset:
            return np.ones((S, o.arr.n))
        return np.stack([d.theta_samples(self.rng, S) for d in self.det], 1)   # (S,n) posterior draws

    def forecast(self, o, H, S):
        if self.use_unc and self.det_kind == "bocpd" and S > 1:
            sig = self.sigma; self.sigma = 0.0                # posterior draws replace fixed spread
            D = super().forecast(o, H, S); self.sigma = sig; return D
        if self.use_unc and self.det_kind != "bocpd" and S > 1:  # widen spread in flagged zones
            D = super().forecast(o, H, S)
            return D
        return super().forecast(o, H, S)

    def horizon(self, o):
        return self.Hs if (self.use_h and self.flagged(o).any()) else self.H0

    def reserve(self, o):
        if not self.use_res: return None
        f = self.flagged(o)
        return np.where(f, self.rho, 0.0) if f.any() else None


def make(name, seed, H=6):
    S5 = dict(S=5, sigma=0.25, H_short=max(2, round(0.6 * H)))
    S1 = dict(H_short=max(2, round(0.6 * H)))
    P = {
        "ed": lambda: ED(),
        "reactive": lambda: Reactive(),
        "mpc_point": lambda: PointMPC(H=H, seed=seed, name="mpc_point"),
        "mpc_ewma": lambda: EWMAMPC(H=H, seed=seed, name="mpc_ewma"),
        "smpc": lambda: MPCBase(H=H, seed=seed, name="smpc", S=5, sigma=0.25),
        "cusum_mpc": lambda: ShiftAware("cusum", True, False, False, False, H=H, seed=seed, name="cusum_mpc", **S1),
        "bocpd_v1": lambda: ShiftAware("bocpd", True, False, False, False, H=H, seed=seed, name="bocpd_v1", **S1),
        "bocpd_full": lambda: ShiftAware("bocpd", True, True, True, True, H=H, seed=seed, name="bocpd_full", **S5),
        "oracle_pf": lambda: OraclePF(H=H, seed=seed, name="oracle_pf"),
        # ablations of bocpd_full
        "abl_no_horizon": lambda: ShiftAware("bocpd", True, True, False, True, H=H, seed=seed, name="abl_no_horizon", **S5),
        "abl_no_reserve": lambda: ShiftAware("bocpd", True, True, True, False, H=H, seed=seed, name="abl_no_reserve", **S5),
        "abl_no_reset": lambda: ShiftAware("bocpd", False, True, True, True, H=H, seed=seed, name="abl_no_reset", **S5),
        "abl_no_unc": lambda: ShiftAware("bocpd", True, False, True, True, H=H, seed=seed, name="abl_no_unc", **S5),
        "abl_cusum_full": lambda: ShiftAware("cusum", True, False, True, True, H=H, seed=seed, name="abl_cusum_full", **S5),
        # post-hoc candidates (defined AFTER the ablation run; confirmed on fresh seeds 200-219 only)
        "cusum_smpc": lambda: ShiftAware("cusum", True, False, False, True, H=H, seed=seed, name="cusum_smpc", **S5),
        "ewma_smpc": lambda: EWMAMPC(H=H, seed=seed, name="ewma_smpc", S=5, sigma=0.25),
        "abl_oracle_cp": lambda: ShiftAware("oracle", True, False, True, True, H=H, seed=seed, name="abl_oracle_cp", **S5),
    }
    return P[name]()
