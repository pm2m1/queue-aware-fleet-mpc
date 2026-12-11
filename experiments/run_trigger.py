"""run_v8 + one extra policy kind 'ma_timer' (policies/policies_trigger.py; decisions/trigger_plan.md). Nothing else changes."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import experiments.run_v8 as R
from policies.policies_trigger import TimerMA

_orig = R.make_v3


def _make(spec, seed):
    if spec.get("kind") != "ma_timer": return _orig(spec, seed)
    s = dict(spec); s.pop("kind")
    return TimerMA(seed=seed, **s)


R.make_v3 = _make
if __name__ == "__main__":
    R.main()
