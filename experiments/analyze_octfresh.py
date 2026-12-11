"""Fresh-seed confirmation of the recovered October agents (decisions/octfresh_plan.md).
usage: python experiments/analyze_octfresh.py   -> statistics/octfresh.json  (analyze_fix1r unchanged: bars F1-1..F1-4)"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
from analyze_fix1r import main
main("raw_results/octfresh/of", "statistics/octfresh.json")
r = json.load(open("statistics/octfresh.json")); d = r["psm_K3_vs_central"]
r["machine"] = open("raw_results/octfresh/machine.txt").read().strip() if os.path.exists("raw_results/octfresh/machine.txt") else None
json.dump(r, open("statistics/octfresh.json", "w"), indent=1)
print("\n=== Recovered October agents, FRESH seeds 1900-1919 ===\nmachine:", r["machine"])
print(f"  price-guided keeps {100*(1+d['profit_rel']['mean']):.2f}% of central [{100*(1+d['profit_rel']['lo']):.2f}, {100*(1+d['profit_rel']['hi']):.2f}];"
      f" lost riders {100*d['lost_rel']['mean']:+.1f}% [{100*d['lost_rel']['lo']:+.1f}, {100*d['lost_rel']['hi']:+.1f}]; calls {r['means']['psm_K3']['calls']:.2f}")
print("  vs reactive:", round(r["psm_K3_vs_reactive"]["profit"]["mean"]), "per episode")
print("VERDICT:", "ALL 4 FIX-1 BARS PASS on fresh seeds" if r["PASS"] else "NOT ALL BARS PASS", r["bars"])
