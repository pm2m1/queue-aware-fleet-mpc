"""Resumable driver for the Stage-4 runs listed in decisions/preregistration_stage4.md.
It does NOT change any frozen code: it calls experiments/run_v3.py once per (job, scenario, 10-seed block) and skips blocks whose
output CSV already exists. This makes container restarts cost at most one block.
usage: python experiments/run_confirm_resumable.py [max_seconds]"""
import os, sys, subprocess, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); os.chdir(ROOT)
SC = ["stationary", "surge", "collapse", "drift", "shock_drift", "false_spike", "wrong_forecast", "correlated"]
# (output prefix, policies arg, scenarios, seed range, extra args)
JOBS = [("c_queue_qmpc_C2", "configs/confirm_queue.json:q_qmpc_wc4", ["correlated"], (600, 649), ["--queue-p", "0.3"]),
        ("c_queue_base", "configs/confirm_queue.json:q_cusum_smpc,q_sw10", SC, (600, 649), ["--queue-p", "0.3"]),
        ("r_queue_p06", "configs/confirm_queue_robust.json", SC, (650, 659), ["--queue-p", "0.6"]),
        ("sz_queue", "configs/confirm_queue_shenzhen.json", SC, (700, 709), ["--queue-p", "0.3", "--city", "shenzhen_downtown_west"]),
        ("c_fair", "configs/confirm_fairdebt.json", SC, (600, 649), [])]
t0 = time.time(); limit = float(sys.argv[1]) if len(sys.argv) > 1 else 6600
for pref, pol, scens, (a, b), extra in JOBS:
    for sc in scens:
        for s0 in range(a, b + 1, 10):
            s1 = min(s0 + 9, b); out = f"raw_results/confirm/{pref}_{sc}_{s0}-{s1}.csv"
            if os.path.exists(out) and os.path.exists(out.replace(".csv", "_manifest.json")): continue
            if time.time() - t0 > limit: print("time limit reached; re-launch to resume", flush=True); sys.exit(0)
            cmd = [sys.executable, "experiments/run_v3.py", "--policies", pol, "--scenarios", sc, "--seeds", f"{s0}-{s1}", "--out", out, "--jobs", "2"] + extra
            t1 = time.time(); r = subprocess.run(cmd, capture_output=True, text=True)
            print(f"{pref} {sc} {s0}-{s1} rc={r.returncode} {time.time()-t1:.0f}s", flush=True)
            if r.returncode != 0: print(r.stderr[-2000:], flush=True); sys.exit(1)
print("ALL CONFIRM BLOCKS DONE", flush=True)
