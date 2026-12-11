"""Phase 2 config, by the rule frozen in decisions/trigger_plan.md: the timer's rate r = mean coordinator calls per step
of ma_event over ALL its phase-1 episodes (syncs / 50), rounded to 3 decimals. Everything else = ma_event's spec."""
import os, sys, json, glob
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
M = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("raw_results/trigger/tr_*_meta.csv"))], ignore_index=True)
m = M[M.policy == "ma_event"]
if len(m) != 160: sys.exit(f"phase 1 incomplete: {len(m)} ma_event episodes, need 160")
r = round(float((m.syncs / 50).mean()), 3)
spec = dict(json.load(open("configs/trigger/phase1.json"))["ma_event"]); spec.pop("K"); spec.update(kind="ma_timer", rate=r)
json.dump({"ma_timer": spec}, open("configs/trigger/phase2_timer.json", "w"), indent=1)
print(f"ma_event mean call rate over 160 episodes = {r} -> configs/trigger/phase2_timer.json")
print("by regime:", (m.groupby("scenario").syncs.mean() / 50).round(3).to_dict())
