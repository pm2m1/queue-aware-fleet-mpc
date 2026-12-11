"""Stale-plan loss diagnostic (re-run 24 Nov 2026 of the lost 26 Oct diagnostic; October DiagMA recovered verbatim from
the chat history, turn 198, and placed on the rebuilt coordinator, whose stale-plan variant reproduces October exactly).
DIAGNOSTIC only, not a deployable policy: the LP is solved at EVERY step. The coordinator's plan is refreshed every K
steps as usual; between refreshes one of the two decisions is taken from the fresh solve and the other stays stale:
  dmode "pax_fresh": passenger service from the fresh LP, repositioning from the stale plan row
  dmode "reb_fresh": passenger service greedy (local), repositioning from the fresh LP
Both repositioning rows are scaled to the idle vehicles left after service (as October).
Compare with the plain stale-plan variant (kind psm, serve "greedy": greedy service + stale plan row)."""
import numpy as np
from policies.policies import greedy_match
from policies.policies_v8 import PriceServeMA


class DiagMA(PriceServeMA):
    def __init__(self, dmode="pax_fresh", **kw):
        kw.setdefault("serve", "greedy"); super().__init__(**kw); self.dmode = dmode

    def plan(self, env, o):
        self.update(o); n = o.arr.n
        sync = self.t_sync is None or (o.t - self.t_sync) >= self.K or (o.t - self.t_sync) >= self.H - 1
        pax_f, reb_f, info = self.solve_state(o)                      # fresh solve every step (diagnostic)
        if sync:
            self.planR = info.get("reb_plan"); self.t_sync = o.t; self.stats["syncs"] += 1; self.rounds.append(1)
            return pax_f, reb_f
        self.rounds.append(0); k = o.t - self.t_sync
        R = self.planR[k] if self.planR is not None and k < len(self.planR) else np.zeros((n, n))
        if self.dmode == "pax_fresh":
            pax = pax_f; idle = o.acc - pax.sum(1); reb = R
        else:
            pax = greedy_match(o.acc, o.Dnow, o.arr.price[o.t]); idle = o.acc - pax.sum(1); reb = reb_f
        out = reb.sum(1); reb = reb * np.where(out > idle, idle / np.maximum(out, 1e-9), 1.0)[:, None]
        return pax, reb
