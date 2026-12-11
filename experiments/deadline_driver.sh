#!/bin/bash
# usage: deadline_driver.sh CONFIG POLICIES SEEDS OUTDIR D1 [D2 ...]   (resumable: skips (p, scenario) whose csv exists)
# Deadline-style abandonment: a rider waits at most (D-1) steps of 3 min, then leaves. Planner still assumes geometric p_plan = 0.3.
cd /home/claude/tourn/perceptron_p7_innovation_tournament
export RL4AMOD_DIR=/home/claude/work/RL4AMOD
CFG=$1; POL=$2; SEEDS=$3; OUT=$4; shift 4
mkdir -p "$OUT"
for d in "$@"; do
  for sc in stationary surge collapse drift shock_drift false_spike wrong_forecast correlated; do
    base="$OUT/d${d}_${sc}"
    [ -f "${base}.csv" ] && continue
    /home/claude/work/.venv311/bin/python -W ignore experiments/run_v9.py --policies "$CFG:$POL" --scenarios $sc --seeds $SEEDS --queue-p 0.3 --queue-deadline $d --jobs 2 --out "${base}_tmp.csv" \
      && mv "${base}_tmp_meta.csv" "${base}_meta.csv" && mv "${base}_tmp_manifest.json" "${base}_manifest.json" && mv "${base}_tmp.csv" "${base}.csv"
    echo "$(date -u +%H:%M) done D=$d $sc"
  done
done
echo ALLDONE
