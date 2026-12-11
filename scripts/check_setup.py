"""Checks that this machine reproduces the project. Run after `source env.sh`:
    python -W ignore scripts/check_setup.py           # full check, about 3 min
    python -W ignore scripts/check_setup.py --quick   # skips the planner episode, about 2 min
1. packages and RL4AMOD commit; 2. the two correctness tests; 3. re-runs stored experiment episodes
(Brooklyn, surge, seed 1400, queue environment) and compares totals with the stored results.
On the original machine the match is exact; on another CPU type it is within ~1% (see docs/reproduce.md)."""
import os, sys, json, time, subprocess, importlib
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT); os.chdir(ROOT)
PIN = "76bea1bae350dd76eccad163051d9fed8f8817d3"
# Stored totals from raw_results/fix1r/fresh_surge*.csv (release data-2026-11-20): profit summed over 50 steps, q_abandoned.
EXPECTED = {"reactive": (121257.695322, 2787.624338), "final_qA": (145315.562456, 2465.322624)}
ok = True


def say(flag, msg):
    global ok
    ok &= flag
    print(("  PASS  " if flag else "  FAIL  ") + msg)


print("1. Environment")
say(sys.version_info[:2] == (3, 11), f"Python {sys.version.split()[0]} (need 3.11)")
for m, want in [("numpy", "1.26.4"), ("scipy", "1.13.0"), ("pandas", "2.2.1"), ("networkx", "3.3"), ("pulp", "2.9.0"),
                ("torch", "2.3.0"), ("torch_geometric", "2.5.3")]:
    try:
        v = importlib.import_module(m).__version__
        say(v.split("+")[0] == want, f"{m} {v}" + ("" if v.split("+")[0] == want else f" (pinned {want})"))
    except Exception as e:
        say(False, f"{m} not importable: {e}")
rl = os.environ.get("RL4AMOD_DIR", "")
say(os.path.isdir(os.path.join(rl, "src")), f"RL4AMOD_DIR = {rl or '(not set: run `source env.sh`)'}")
try:
    head = subprocess.run(["git", "-C", rl, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    say(head == PIN, f"RL4AMOD commit {head[:7] or '?'} (pinned {PIN[:7]})")
except Exception as e:
    say(False, f"RL4AMOD commit unknown: {e}")
if not ok:
    sys.exit("\nFix the items above first (re-run `bash setup.sh`).")

print("2. Correctness tests")
for t in ["tests/test_lp_v3_parity.py", "tests/test_v3_stage0.py"]:
    s = time.time(); r = subprocess.run([sys.executable, "-W", "ignore", t], capture_output=True, text=True)
    say(r.returncode == 0 and "PASS" in r.stdout, f"{t} ({time.time() - s:.0f} s)")
    if r.returncode != 0: print(r.stdout[-800:], r.stderr[-1500:])

print("3. Re-run stored experiment episodes (Brooklyn, surge, seed 1400, queue p = 0.3)")
# Same machine: results must be bit-identical run to run. Across machines (x86 vs Apple Silicon) floating-point details
# differ slightly; the planner's LPs have tied optima, so a tiny difference can pick a different, equally good plan and
# the 50-step episode drifts a little. Tolerance: 1% per episode (seed-to-seed spread on this regime is ~0.5% profit,
# ~3% lost riders), and the planner's gain over reactive must match the stored gain within 10%.
from experiments.run_v8 import run_episode
specs = json.load(open("configs/fix1r/fresh.json"))
cfg = dict(city="nyc_brooklyn", tstep=3, tf=50, fleet_scale=1.0, shock_mag=1.0, queue_p=0.3, balk_kappa=None)
got = {}
for p in (["reactive"] if "--quick" in sys.argv else ["reactive", "final_qA"]):
    s = time.time(); rows, meta = run_episode(("surge", 1400, p, specs[p], cfg))
    prof = sum(r["profit"] for r in rows); lost = meta["q_abandoned"]; ep, el = EXPECTED[p]; got[p] = (prof, lost)
    d = max(abs(prof - ep) / ep, abs(lost - el) / el)
    tag = "exact match" if d < 1e-9 else f"differs by {100 * d:.2f}%: normal across different CPUs"
    say(d < 0.01, f"{p}: profit ${prof:,.2f} vs stored ${ep:,.2f}; lost riders {lost:.1f} vs {el:.1f} ({tag}, {time.time() - s:.0f} s)")
rows2, meta2 = run_episode(("surge", 1400, "reactive", specs["reactive"], cfg))
same = sum(r["profit"] for r in rows2) == got["reactive"][0] and meta2["q_abandoned"] == got["reactive"][1]
say(same, "same machine, same run twice: bit-identical (determinism)")
if "final_qA" in got:
    g, gs = got["final_qA"][0] - got["reactive"][0], EXPECTED["final_qA"][0] - EXPECTED["reactive"][0]
    c, cs = got["final_qA"][1] - got["reactive"][1], EXPECTED["final_qA"][1] - EXPECTED["reactive"][1]
    say(abs(g - gs) / abs(gs) < 0.10 and abs(c - cs) / abs(cs) < 0.10,
        f"planner vs reactive: +${g:,.0f} profit, {c:+.0f} lost riders (stored +${gs:,.0f}, {cs:+.0f})")

print("\nSETUP OK: this machine reproduces the stored results." if ok else "\nSETUP NOT OK: see FAIL lines above.")
sys.exit(0 if ok else 1)
