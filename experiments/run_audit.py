"""run_v8 + policy kind 'dma' (policies/policies_diag.py). Nothing else changes. Used by decisions/auditfix_plan.md."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import experiments.run_v8 as R
from policies.policies_diag import DiagMA
_orig = R.make_v3
def _make(spec, seed):
    if spec.get("kind") != "dma": return _orig(spec, seed)
    s = dict(spec); s.pop("kind"); return DiagMA(seed=seed, **s)
R.make_v3 = _make
if __name__ == "__main__":
    R.main()
