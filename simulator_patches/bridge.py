"""Thin bridge around the *unmodified* RL4AMOD macroscopic simulator.

What this file does (and does not do):
- Builds RL4AMOD's own `Scenario` + `AMoD` objects from the bundled city JSON.
- Replaces ONLY the exogenous realised demand draw with a reproducible, separately
  seeded Poisson draw whose rate is   nominal_rate[i,j,t] * m_i(t)
  where nominal_rate is RL4AMOD's `scenario.demand_input` (the historical profile)
  and m_i(t) is a documented shock/drift multiplier on origin zone i.
- Vehicle dynamics, matching accounting, rebalancing accounting, travel times and
  costs are RL4AMOD's own `pax_step` / `reb_step`.
"""
import json, os, sys
from collections import defaultdict
import numpy as np

RL4AMOD = os.environ.get("RL4AMOD_DIR", "/home/claude/work/RL4AMOD")
RL4AMOD = os.path.abspath(RL4AMOD)
if RL4AMOD not in sys.path:
    sys.path.insert(0, RL4AMOD)


class Cfg(dict):
    __getattr__ = dict.get


def build_env(city="nyc_brooklyn", tstep=3, tf=50, demand_ratio=None, beta=None):
    from src.envs.sim.macro_env import Scenario, AMoD  # upstream code
    cwd = os.getcwd()
    os.chdir(RL4AMOD)
    try:
        cp = json.load(open("src/envs/data/macro/calibrated_parameters.json"))[city]
        scen = Scenario(json_file=f"src/envs/data/macro/scenario_{city}.json",
                        demand_ratio=demand_ratio if demand_ratio is not None else cp["demand_ratio"],
                        json_hr=cp["json_hr"], sd=0, json_tstep=tstep, tf=tf)
        env = AMoD(scen, cfg=Cfg(cplexpath="None", directory="p7", name="macro"),
                   beta=beta if beta is not None else cp["beta"])
    finally:
        os.chdir(cwd)
    return env


class Arrays:
    """Dense numpy views of the static scenario (regions, OD pairs, times, prices, nominal rates)."""
    def __init__(self, env, horizon_pad=30):
        self.n = env.nregion
        self.regions = list(env.region)
        assert self.regions == list(range(self.n))
        self.tf = env.tf
        Tm = env.tf + horizon_pad
        self.Tm = Tm
        sc = env.scenario
        self.od = [(i, j) for i in range(self.n) for j in range(self.n)]
        self.reb = [(i, j) for (i, j) in env.G.edges]           # no self loops (as in reb_step)
        n = self.n
        self.lam = np.zeros((Tm, n, n)); self.price = np.zeros((Tm, n, n)); self.dt = np.zeros((Tm, n, n), int)
        for (i, j) in self.od:
            di = sc.demand_input.get((i, j), {})
            for t in range(Tm):
                self.lam[t, i, j] = di.get(t, 0.0) if hasattr(di, "get") else 0.0
                self.price[t, i, j] = sc.p[i, j].get(t, 0.0) if (i, j) in sc.p else 0.0
                self.dt[t, i, j] = sc.demandTime[i, j].get(t, 0) if (i, j) in sc.demandTime else 0
        self.lam[self.dt == 0] = 0.0                           # no trip data -> no demand
        self.rt = np.ones((Tm, n, n), int)
        for (i, j) in self.reb:
            for t in range(Tm):
                self.rt[t, i, j] = max(1, int(sc.rebTime[i, j].get(t, sc.rebTime[i, j].get(0, 1))))
        self.beta = env.beta
        self.zone_lam = self.lam.sum(2)                         # nominal departures per origin zone


# ---------------------------------------------------------------- scenarios
def multiplier(kind, n, T, zones, t_shock=15, rng=None):
    """Return (m_real[T,n], m_forecast_profile[T,n]).
    m_real multiplies the nominal rate to produce realised demand.
    m_forecast_profile multiplies the nominal rate to produce the *historical profile* the
    forecaster is given (only differs in the 'wrong_forecast' scenario)."""
    m = np.ones((T, n)); mf = np.ones((T, n))
    A, B = zones["surge"], zones["collapse"]
    if kind == "stationary":
        pass
    elif kind == "surge":
        m[t_shock:, A] = 3.0
    elif kind == "collapse":
        m[t_shock:, B] = 0.25
    elif kind == "drift":
        ramp = np.clip((np.arange(T) - 5) / (T - 5), 0, 1)
        for z in A: m[:, z] = 1 + 2.0 * ramp
    elif kind == "shock_drift":
        m[t_shock:, A[:1]] = 3.0
        ramp = np.clip((np.arange(T) - t_shock) / (T - t_shock), 0, 1)
        for z in A[1:]: m[:, z] = 1 + 2.0 * ramp
    elif kind == "false_spike":
        m[t_shock:t_shock + 2, A] = 4.0
    elif kind == "wrong_forecast":               # history says an event will happen; it does not
        mf[t_shock:, A] = 3.0
    elif kind == "correlated":
        m[t_shock:, zones["corr"]] = 1.8
    else:
        raise ValueError(kind)
    return m, mf


def draw_demand(arr, m_real, seed):
    """Exogenous realised demand D[t,i,j] ~ Poisson(lam*m_i(t)); RNG independent of any policy."""
    rng = np.random.default_rng(10_000 + seed)
    T = m_real.shape[0]
    rate = arr.lam[:T] * m_real[:, :, None]
    return rng.poisson(rate).astype(float)


def fixed_pax_step(self, paxAction=None, CPLEXPATH=None, PATH='', platform='linux'):
    """Verbatim copy of RL4AMOD macro_env.AMoD.pax_step with ONE semantic fix (marked FIX):
    upstream writes `paxFlow[i,j][t+demandTime] = flow`, so two departures on the same OD that
    arrive at the same step overwrite each other and vehicles disappear
    (tests/test_upstream_conservation.py). Here the arrival flow is accumulated, and dacc is
    incremented by this step's flow only."""
    t = self.time
    self.reward = 0
    for i in self.region:
        self.acc[i][t+1] = self.acc[i][t]
    self.info['served_demand'] = 0
    self.info['revenue'] = 0
    self.info['profit'] = 0
    if paxAction is None:
        paxAction = self.matching(CPLEXPATH=CPLEXPATH, PATH=PATH, platform=platform)
    self.paxAction = paxAction
    for k in range(len(self.edges)):
        i, j = self.edges[k]
        if (i, j) not in self.demand or t not in self.demand[i, j] or self.paxAction[k] < 1e-3:
            continue
        self.paxAction[k] = min(self.acc[i][t+1], paxAction[k])
        self.servedDemand[i, j][t] = self.paxAction[k]
        arr_t = t + self.demandTime[i, j][t]
        self.paxFlow[i, j][arr_t] = self.paxFlow[i, j].get(arr_t, 0.0) + self.paxAction[k]   # FIX (was "=")
        self.info["operating_cost"] += self.demandTime[i, j][t]*self.beta*self.paxAction[k]
        self.acc[i][t+1] -= self.paxAction[k]
        self.info['served_demand'] += self.servedDemand[i, j][t]
        self.dacc[j][arr_t] += self.paxAction[k]                                              # FIX (was += paxFlow[...])
        self.reward += self.paxAction[k]*(self.price[i, j][t] - self.demandTime[i, j][t]*self.beta)
        self.info['revenue'] += self.paxAction[k]*(self.price[i, j][t])
        self.info['profit'] += self.paxAction[k]*(self.price[i, j][t] - self.demandTime[i, j][t]*self.beta)
    self.obs = (self.acc, self.time, self.dacc, self.demand)
    return self.obs, max(0, self.reward), False, self.info


def install_demand(env, arr, D, fix_conservation=True):
    """Overwrite env.demand / env.price after RL4AMOD's reset_old() with the fixed trace D."""
    T = D.shape[0]
    env.demand = defaultdict(dict); env.price = defaultdict(dict)
    for (i, j) in arr.od:
        for t in range(arr.Tm):
            env.demand[i, j][t] = D[t, i, j] if t < T else 0.0
            env.price[i, j][t] = arr.price[t, i, j]
    for (i, j) in env.demand:
        env.servedDemand[i, j] = defaultdict(float)
        if (i, j) not in env.paxFlow:
            env.paxFlow[i, j] = defaultdict(float)
    if fix_conservation:
        import types
        env.pax_step = types.MethodType(fixed_pax_step, env)
