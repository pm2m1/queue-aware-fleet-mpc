#!/bin/bash
# usage: patience_driver.sh CONFIG POLICIES SEEDS OUTDIR P1 [P2 ...]   (resumable: skips (p, scenario) whose csv exists)
# Runs the queue environment at each true abandonment rate p. The planner's own p_plan stays as set in CONFIG (0.3),
# so p != 0.3 is a deliberately misspecified patience model.
cd /home/claude/tourn/perceptron_p7_innovation_tournament
export RL4AMOD_DIR=/home/claude/work/RL4AMOD
CFG=$1; POL=$2; SEEDS=$3; OUT=$4; shift 4
mkdir -p "$OUT"
for p in "$@"; do
  for sc in stationary surge collapse drift shock_drift false_spike wrong_forecast correlated; do
    base="$OUT/p${p}_${sc}"
    [ -f "${base}.csv" ] && continue
    /home/claude/work/.venv311/bin/python -W ignore experiments/run_v8.py --policies "$CFG:$POL" --scenarios $sc --seeds $SEEDS --queue-p $p --jobs 2 --out "${base}_tmp.csv" \
      && mv "${base}_tmp_meta.csv" "${base}_meta.csv" && mv "${base}_tmp_manifest.json" "${base}_manifest.json" && mv "${base}_tmp.csv" "${base}.csv"
    echo "$(date -u +%H:%M) done p=$p $sc"
  done
done
echo ALLDONE
