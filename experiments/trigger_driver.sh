#!/bin/bash
# Trigger test (decisions/trigger_plan.md). Portable: run from the repo root after `source env.sh`:
#     bash experiments/trigger_driver.sh
# Resumable: a finished regime file is skipped; re-run the same command after any interruption.
set -e
cd "$(dirname "$0")/.."
[ -n "$RL4AMOD_DIR" ] || { echo "run: source env.sh"; exit 1; }
SEEDS=1800-1819
REG="stationary surge collapse drift shock_drift false_spike wrong_forecast correlated"
JOBS=${JOBS:-$( (sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || getconf _NPROCESSORS_ONLN) | head -1)}
mkdir -p raw_results/trigger statistics
python - <<'PY' || { echo "HASH MISMATCH: frozen files changed, stop"; exit 1; }
import hashlib, sys
bad = [f for h, f in (l.split() for l in open("decisions/trigger_plan.sha256") if l.strip())
       if hashlib.sha256(open(f, "rb").read()).hexdigest() != h]
print("frozen files:", "all hashes match" if not bad else "CHANGED: " + ", ".join(bad)); sys.exit(1 if bad else 0)
PY
python -c "import platform,os;print(platform.platform(),platform.machine(),platform.processor(),'python',platform.python_version(),'jobs',os.environ.get('JOBS','auto'))" > raw_results/trigger/machine.txt
echo "machine: $(cat raw_results/trigger/machine.txt) | jobs $JOBS"
run () {  # $1 config:policies  $2 prefix
  for sc in $REG; do
    out="raw_results/trigger/${2}_${sc}.csv"; [ -f "$out" ] && continue
    rm -f raw_results/trigger/${2}_${sc}_tmp*
    python -W ignore experiments/run_trigger.py --policies "$1" --scenarios $sc --seeds $SEEDS --queue-p 0.3 --jobs $JOBS \
      --out "raw_results/trigger/${2}_${sc}_tmp.csv"
    mv "raw_results/trigger/${2}_${sc}_tmp_meta.csv" "raw_results/trigger/${2}_${sc}_meta.csv"
    mv "raw_results/trigger/${2}_${sc}_tmp_manifest.json" "raw_results/trigger/${2}_${sc}_manifest.json"
    mv "raw_results/trigger/${2}_${sc}_tmp.csv" "$out"
    echo "$(date +%H:%M) done $2 $sc"
  done
}
echo "== phase 1: central planner + event-triggered hybrid =="
run configs/trigger/phase1.json:final_qA,ma_event tr
echo "== timer rate from phase 1 (frozen rule) =="
python -W ignore experiments/trigger_make_timer.py
echo "== phase 2: timer-triggered hybrid at the same call rate =="
run configs/trigger/phase2_timer.json:ma_timer tm
echo "== analysis =="
python -W ignore experiments/analyze_trigger.py statistics/trigger.json | tee raw_results/trigger/analysis_output.txt
echo ALLDONE
