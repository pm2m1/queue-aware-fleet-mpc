"""run_v8 + policy kind 'pso' (policies/policies_oct.py, October-recovery). Nothing else changes."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import experiments.run_v8 as R
from policies.policies_oct import PriceServeOct
_orig = R.make_v3
def _make(spec, seed):
    if spec.get("kind") != "pso": return _orig(spec, seed)
    s = dict(spec); s.pop("kind"); return PriceServeOct(seed=seed, **s)
R.make_v3 = _make
if __name__ == "__main__":
    R.main()
