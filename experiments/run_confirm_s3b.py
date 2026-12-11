"""S3b (preregistered in decisions/preregistration_s3b.md): Shenzhen re-confirmation of QueueAware-MPC with the solver fix
(HiGHS interior point, 60 s limit; control step is 180 s), fresh seeds 710-719 x 8 scenarios, reference = frozen q_cusum_smpc
(simplex, unchanged). Frozen files are monkeypatched in-process (queue LP only), not edited. Resumable per scenario."""
import os, sys, subprocess, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); os.chdir(ROOT)
SC = ["stationary", "surge", "collapse", "drift", "shock_drift", "false_spike", "wrong_forecast", "correlated"]
WORKER = r'''
import os, sys
ROOT = sys.argv[1]; sys.path.insert(0, ROOT)
import scipy.optimize as so, policies.mpc_lp_queue as MQ
_lp = so.linprog
MQ.linprog = lambda *a, **k: _lp(*a, **{**k, "method": "highs-ipm", "options": {"time_limit": 60.0}})
import experiments.run_v3 as R
sys.argv = ["run_v3.py"] + sys.argv[2:]
R.main()
'''
if __name__ == "__main__":
    limit = float(sys.argv[1]) if len(sys.argv) > 1 else 6000; t0 = time.time()
    for sc in SC:
        for pol in ["q_qmpc_wc4", "q_cusum_smpc"]:
            out = f"raw_results/confirm_s3b/s3b_{pol}_{sc}.csv"
            if os.path.exists(out.replace(".csv", "_manifest.json")): continue
            if time.time() - t0 > limit: print("time limit; re-launch", flush=True); sys.exit(0)
            cmd = [sys.executable, "-c", WORKER, ROOT, "--policies", f"configs/confirm_queue_shenzhen.json:{pol}", "--scenarios", sc,
                   "--seeds", "710-719", "--queue-p", "0.3", "--city", "shenzhen_downtown_west", "--out", out, "--jobs", "2"]
            t1 = time.time(); r = subprocess.run(cmd, capture_output=True, text=True)
            print(f"{pol} {sc} rc={r.returncode} {time.time()-t1:.0f}s", flush=True)
            if r.returncode: print(r.stderr[-2000:], flush=True); sys.exit(1)
    print("S3B DONE", flush=True)
