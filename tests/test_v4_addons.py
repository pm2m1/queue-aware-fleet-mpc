"""v4 add-on smoke + parity tests (one surge episode each, queue env p=0.3)."""
import sys, os, time; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
import experiments.run_v3 as R3, experiments.run_v4 as R4
C = {"est": "cusum", "cusum_h": 5.0, "H": 20, "S": 5, "sigma": 0.1, "unc": "fixed"}
cfg = dict(city="nyc_brooklyn", tstep=3, tf=50, queue_p=0.3)
tot = lambda r: round(sum(x["profit"] for x in r), 4)
r3, _ = R3.run_episode(("surge", 20, "c", {"kind": "mpc", **C}, cfg)); r4, m4 = R4.run_episode(("surge", 20, "c", {"kind": "mpc", **C}, cfg))
print("(a) run_v4 == run_v3 for CUSUM-SMPC (no balking):", tot(r3), tot(r4), tot(r3) == tot(r4))
specs = {"q2": {"kind": "q2", **C, "p_plan": 0.3, "wait_cost": 4.0},
         "lbl": {"kind": "lbl", **C, "p_plan": 0.3, "wait_cost": 4.0, "prior": 0.5},
         "ma_K5": {"kind": "ma", **C, "p_plan": 0.3, "wait_cost": 4.0, "K": 5},
         "pat": {"kind": "pat", **C, "p_plan": 0.3, "wait_cost": 4.0}}
for k, sp in specs.items():
    t0 = time.time(); r, m = R4.run_episode(("surge", 20, k, sp, cfg))
    print(k, tot(r), "aband", round(m["q_abandoned"]), "fails", m["solver_failures"], "qcons", f'{m["q_conservation_err"]:.1e}',
          "syncs", m.get("syncs"), "lbl_p", m.get("lbl_p_mean"), "p_hat", m.get("p_hat_final"), f"{time.time()-t0:.0f}s")
cb = dict(cfg, balk_kappa=0.3)
for k, sp in {"q2_balk": specs["q2"], "cens_balk": {"kind": "cens", **C, "p_plan": 0.3, "wait_cost": 4.0, "kappa": 0.3}}.items():
    r, m = R4.run_episode(("surge", 20, k, sp, cb))
    print(k, tot(r), "aband", round(m["q_abandoned"]), "balked", round(m["q_balked"]), "fails", m["solver_failures"], "qcons", f'{m["q_conservation_err"]:.1e}')
