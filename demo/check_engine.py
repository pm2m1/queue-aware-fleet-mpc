"""Check: a demo episode gives exactly the totals of the stored experiment episode (same city, regime, seed, policy).
Exact on x86 Linux (where the stored episodes were run); on other CPUs within ~0.5% (see docs/reproduce.md)."""
import os, sys, csv, collections, platform
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from demo.sim_stream import stream_episode, ROOT

CASES = [("brooklyn", "surge", 1400, "reactive", "raw_results/fix1r/fresh_surge.csv"),
         ("brooklyn", "surge", 1400, "final_qA", "raw_results/fix1r/fresh_surge.csv")]
if "--shenzhen" in sys.argv:
    CASES += [("shenzhen", "surge", 1700, p, "raw_results/shenzhen/sz_surge.csv") for p in ("reactive", "q_cusum_smpc")]


def stored(path, seed, pol):
    s = collections.defaultdict(float)
    for r in csv.DictReader(open(os.path.join(ROOT, path))):
        if r["seed"] == str(seed) and r["policy"] == pol:
            s["profit"] += float(r["profit"]); s["abandoned"] += float(r["abandoned"])
    return s


X86 = platform.machine() in ("x86_64", "AMD64")
TOL = 1e-6 if X86 else 0.01          # exact on x86; other CPUs drift up to ~0.3% (docs/reproduce.md)
ok = True
for city, reg, seed, pol, path in CASES:
    for kind, x in stream_episode(city, reg, seed, pol):
        if kind == "done": d = x
    s = stored(path, seed, pol)
    dp = abs(d["profit"] - s["profit"]) / abs(s["profit"]); da = abs(d["abandoned"] - s["abandoned"]) / max(s["abandoned"], 1e-9)
    good = dp < TOL and da < TOL; ok &= good
    print(f"{city:9s} {reg} {seed} {pol:13s} demo {d['profit']:.2f} / {d['abandoned']:.3f}  stored {s['profit']:.2f} / {s['abandoned']:.3f}  {('EXACT' if dp < 1e-6 and da < 1e-6 else f'within {100*max(dp, da):.2f}%') if good else f'diff {100*dp:.3f}% / {100*da:.3f}%'}")
print(("ENGINE MATCHES STORED EPISODES" + ("" if X86 else " (within 1%: non-x86 CPU)")) if ok else "ENGINE DIFFERS: see docs/reproduce.md")
