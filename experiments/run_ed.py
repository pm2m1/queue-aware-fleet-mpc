"""run_v8 + one extra policy kind 'ed_fluid' (20 Nov 2026, decisions/ed_plan.md).
ed_fluid = RL4AMOD EqualDistribution with the vehicle total taken as sum(floor(acc_i)), exactly the fix that
ReactiveFluid (policies_v3.py) already applies to Reactive. In the queue environment fluid service makes idle counts
fractional; verbatim ED then asks the integer rebalancing LP for more vehicles than it sees, the LP is infeasible and
no rebalancing happens that step (dev seed 20, surge: 10/50 steps). Nothing else in run_v8 changes."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import experiments.run_v8 as R
from policies.policies import ED


class EDFluid(ED):
    name = "ed_fluid"
    def rebalance(self, env, o):
        from src.algos.reb_flow_solver import solveRebFlow_pulp
        n = env.nregion; tot = sum(np.floor(env.acc[i][o.t + 1]) for i in range(n))
        return solveRebFlow_pulp(env, {i: int(tot / n) for i in range(n)})


_orig = R.make_v3
R.make_v3 = lambda spec, seed: EDFluid() if spec.get("kind") == "ed_fluid" else _orig(spec, seed)

if __name__ == "__main__":
    R.main()
