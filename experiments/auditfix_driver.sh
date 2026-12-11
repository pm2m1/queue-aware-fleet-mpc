#!/bin/bash
# Audit fixes: look-ahead vs reactive, and stale-service diagnostic (decisions/auditfix_plan.md). From the repo root, after `source env.sh`:
#     bash experiments/auditfix_driver.sh        (resumable: re-run the same command after an interruption)
set -e
cd "$(dirname "$0")/.."
[ -n "$RL4AMOD_DIR" ] || { echo "run: source env.sh"; exit 1; }
SEEDS=2100-2119
REG="stationary surge collapse drift shock_drift false_spike wrong_forecast correlated"
JOBS=${JOBS:-$( (sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || getconf _NPROCESSORS_ONLN) | head -1)}
mkdir -p raw_results/auditfix statistics
python - <<'PY' || { echo "HASH MISMATCH: frozen files changed, stop"; exit 1; }
import hashlib, sys
bad = [f for h, f in (l.split() for l in open("decisions/auditfix_plan.sha256") if l.strip())
       if hashlib.sha256(open(f, "rb").read()).hexdigest() != h]
print("frozen files:", "all hashes match" if not bad else "CHANGED: " + ", ".join(bad)); sys.exit(1 if bad else 0)
PY
python -c "import platform;print(platform.platform(),platform.machine(),'python',platform.python_version())" > raw_results/auditfix/machine.txt
echo "machine: $(cat raw_results/auditfix/machine.txt) | jobs $JOBS"
for sc in $REG; do
  out="raw_results/auditfix/af_${sc}.csv"; [ -f "$out" ] && continue
  rm -f raw_results/auditfix/af_${sc}_tmp*
  python -W ignore experiments/run_audit.py --policies configs/auditfix/auditfix.json:reactive,q_cusum_smpc,final_qA,stale_K5,diag_pax_fresh_K5,diag_reb_fresh_K5 --scenarios $sc \
    --seeds $SEEDS --queue-p 0.3 --jobs $JOBS --out "raw_results/auditfix/af_${sc}_tmp.csv"
  mv raw_results/auditfix/af_${sc}_tmp_meta.csv raw_results/auditfix/af_${sc}_meta.csv
  mv raw_results/auditfix/af_${sc}_tmp_manifest.json raw_results/auditfix/af_${sc}_manifest.json
  mv raw_results/auditfix/af_${sc}_tmp.csv "$out"
  echo "$(date +%H:%M) done $sc"
done
python -W ignore experiments/analyze_auditfix.py | tee raw_results/auditfix/analysis_output.txt
echo ALLDONE
