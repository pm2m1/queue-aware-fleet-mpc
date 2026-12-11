"""TimerMA(rate=1/K) must reproduce MultiAgent(K, event=False) exactly: same code path, only the call schedule is new.
Also reports how many event-triggered calls the stationary dev episode makes (alarms can move the schedule)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import experiments.run_trigger  # installs the ma_timer kind
from experiments.run_v8 import run_episode
base = {"est": "cusum", "cusum_h": 5.0, "H": 20, "S": 5, "sigma": 0.1, "unc": "fixed", "p_plan": 0.3, "wait_cost": 4.0}
cfg = dict(city="nyc_brooklyn", tstep=3, tf=50, fleet_scale=1.0, shock_mag=1.0, queue_p=0.3, balk_kappa=None)
ok = True
for sc in ["stationary", "surge"]:
    a = run_episode((sc, 20, "periodic", dict(base, kind="ma", K=5, event=False), cfg))
    b = run_episode((sc, 20, "timer", dict(base, kind="ma_timer", rate=0.2), cfg))
    pa, pb = sum(r["profit"] for r in a[0]), sum(r["profit"] for r in b[0])
    same = pa == pb and a[1]["q_abandoned"] == b[1]["q_abandoned"] and a[1]["syncs"] == b[1]["syncs"]
    ok &= same
    print(f"{sc}: MultiAgent(K=5, no events) profit {pa:.6f} syncs {a[1]['syncs']} | TimerMA(0.2) profit {pb:.6f} syncs {b[1]['syncs']} -> {'IDENTICAL' if same else 'DIFFERENT'}")
print("TIMER EQUIVALENCE: PASS" if ok else "TIMER EQUIVALENCE: FAIL"); sys.exit(0 if ok else 1)
