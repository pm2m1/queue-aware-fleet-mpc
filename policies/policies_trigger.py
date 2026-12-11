"""Timer-triggered control for the event-triggered hybrid (decisions/trigger_plan.md, 21 Nov 2026).

MultiAgent (policies_v4.py, kind "ma") = zone agents serve their own queues locally and follow the last fleet plan; the
coordinator re-plans when any zone's shift detector alarms OR K steps have passed since the last plan (event trigger).
TimerMA is IDENTICAL except for WHEN the coordinator is called: at evenly spaced steps with long-run rate r
(step t is a call iff floor(r*t + 1) > floor(r*(t-1) + 1), t = 0 always a call). Detectors, plan, local service and
plan-following are the same code. Same call budget, different timing: this isolates whether calling at the moment a
shift is detected matters."""
import math
import numpy as np
from policies.policies import greedy_match
from policies.policies_v4 import MultiAgent


class TimerMA(MultiAgent):
    def __init__(self, rate=0.6, **kw):
        kw.pop("K", None); kw.pop("event", None)
        super().__init__(K=10**9, event=False, **kw); self.rate = float(rate)

    def _is_call(self, t):
        r = self.rate
        return t == 0 or math.floor(r * t + 1) > math.floor(r * (t - 1) + 1)

    def plan(self, env, o):
        self.update(o); n = o.arr.n                                   # detectors run exactly as in MultiAgent
        if self.t_sync is None or self._is_call(o.t):
            pax, reb, info = self.solve(o, return_plan=True)
            self.planR = info.get("reb_plan"); self.t_sync = o.t; self.stats["syncs"] += 1
            self.msgs += 2 * n; self.rounds.append(1)
            return pax, reb
        self.rounds.append(0)                                         # below: verbatim MultiAgent local step
        pax = greedy_match(o.acc, o.Dnow, o.arr.price[o.t])
        idle = o.acc - pax.sum(1); k = o.t - self.t_sync
        R = self.planR[k] if self.planR is not None and k < len(self.planR) else np.zeros((n, n))
        out = R.sum(1); scale = np.where(out > idle, idle / np.maximum(out, 1e-9), 1.0)
        reb = R * np.maximum(scale, 0.0)[:, None]
        return pax, reb
