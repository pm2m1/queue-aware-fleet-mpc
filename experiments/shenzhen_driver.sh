#!/bin/bash
# usage: shenzhen_driver.sh CONFIG POLICIES SEEDS OUTPREFIX [REGIMES...]   (resumable: skips regimes whose csv exists)
# Same as fix1r_driver.sh, with --city shenzhen_downtown_west. Default: all 8 regimes.
cd /home/claude/tourn/perceptron_p7_innovation_tournament
export RL4AMOD_DIR=/home/claude/work/RL4AMOD
REG="${@:5}"; [ -z "$REG" ] && REG="stationary surge collapse drift shock_drift false_spike wrong_forecast correlated"
for sc in $REG; do
  out="$4_${sc}.csv"
  [ -f "$out" ] && continue
  /home/claude/work/.venv311/bin/python -W ignore experiments/run_v8.py --city shenzhen_downtown_west --policies "$1:$2" --scenarios $sc --seeds $3 --queue-p 0.3 --jobs 2 --out "${4}_${sc}_tmp.csv" \
    && mv "${4}_${sc}_tmp_meta.csv" "${4}_${sc}_meta.csv" && mv "${4}_${sc}_tmp_manifest.json" "${4}_${sc}_manifest.json" && mv "${4}_${sc}_tmp.csv" "$out"
  echo "$(date -u +%H:%M) done $sc"
done
echo ALLDONE
