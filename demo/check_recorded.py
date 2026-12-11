"""Check: every recorded demo episode that also exists in our stored results has exactly the same totals.
(Brooklyn seed 1400 vs raw_results/fix1r; Shenzhen seed 1700 vs raw_results/shenzhen.) No simulation, runs in seconds."""
import os, json, csv, collections
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ok, bad = 0, []
for city, seed, pre in [("brooklyn", "1400", "raw_results/fix1r/fresh_"), ("shenzhen", "1700", "raw_results/shenzhen/sz_")]:
    f = os.path.join(ROOT, "demo", "data", f"{city}.json")
    if not os.path.exists(f): print(f"skip {city}: no recorded data"); continue
    d = json.load(open(f))
    for reg, v in d["regimes"].items():
        S = collections.defaultdict(lambda: [0.0, 0.0])
        for r in csv.DictReader(open(os.path.join(ROOT, f"{pre}{reg}.csv"))):
            S[(r["seed"], r["policy"])][0] += float(r["profit"]); S[(r["seed"], r["policy"])][1] += float(r["abandoned"])
        for p, pd in v["policies"].items():
            if (seed, p) not in S: continue
            fin = pd["steps"][-1]; sp, sa = S[(seed, p)]
            if abs(fin["cum_profit"] - sp) < 0.02 and abs(fin["cum_abandoned"] - sa) < 0.002: ok += 1
            else: bad.append(f"{city} {reg} {p}: demo {fin['cum_profit']:.2f}/{fin['cum_abandoned']:.3f} stored {sp:.2f}/{sa:.3f}")
print(f"{ok} recorded episodes match stored results exactly; {len(bad)} differ")
for b in bad: print("  ", b)
