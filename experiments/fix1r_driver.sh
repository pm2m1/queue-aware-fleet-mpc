#!/bin/bash
# usage: fix1r_driver.sh CONFIG POLICIES SEEDS OUTPREFIX   (resumable: skips scenarios whose csv exists)
cd /home/claude/tourn/perceptron_p7_innovation_tournament
export RL4AMOD_DIR=/home/claude/work/RL4AMOD
for sc in stationary surge collapse drift shock_drift false_spike wrong_forecast correlated; do
  out="$4_${sc}.csv"
  [ -f "$out" ] && continue
  /home/claude/work/.venv311/bin/python -W ignore experiments/run_v8.py --policies "$1:$2" --scenarios $sc --seeds $3 --queue-p 0.3 --jobs 2 --out "${4}_${sc}_tmp.csv" \
    && mv "${4}_${sc}_tmp_meta.csv" "${4}_${sc}_meta.csv" && mv "${4}_${sc}_tmp_manifest.json" "${4}_${sc}_manifest.json" && mv "${4}_${sc}_tmp.csv" "$out"
  echo "$(date -u +%H:%M) done $sc"
done
echo ALLDONE
