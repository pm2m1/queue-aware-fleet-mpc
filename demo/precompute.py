"""Record demo episodes with the real simulator: every regime x every controller, one seed per city.

    python -W ignore demo/precompute.py --city brooklyn --jobs 4
    python -W ignore demo/precompute.py --city shenzhen --jobs 4      (slower: the planner takes ~2-5 s per step)

Seeds are stored experiment seeds (Brooklyn 1400 from raw_results/fix1r, Shenzhen 1700 from raw_results/shenzhen), so a
demo episode is the same episode as in our results (demo/check_engine.py checks this). Resumable: finished
(city, regime, controller) parts are kept in demo/data/parts/ and skipped on a re-run.
Output: demo/data/<city>.json (layout + every regime + every controller, every 3-minute step).
"""
import os, sys, json, time, argparse
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from demo.sim_stream import stream_episode, city_layout, REGIMES, POLICY_ORDER, POLICY_LABELS, ROOT

SEEDS = {"brooklyn": 1400, "shenzhen": 1700}
OUT = os.path.join(ROOT, "demo", "data")
REGIME_TEXT = {
    "stationary": "Normal demand all episode (no shift).",
    "surge": "From minute 45, demand in two busy zones jumps to 3x and stays there.",
    "collapse": "From minute 45, demand in the busiest zone drops to a quarter.",
    "drift": "Demand in two zones climbs slowly, reaching 3x by the end.",
    "shock_drift": "From minute 45, one zone jumps to 3x while another climbs slowly to 3x.",
    "false_spike": "At minute 45, two zones spike to 4x for 6 minutes, then return to normal.",
    "wrong_forecast": "The forecast predicts a 3x surge from minute 45 that never comes.",
    "correlated": "From minute 45, the four busiest zones all rise to 1.8x together.",
}


def run_part(job):
    city, reg, pol = job
    path = os.path.join(OUT, "parts", f"{city}_{reg}_{pol}.json")
    if os.path.exists(path): return job, "kept"
    t0 = time.time(); init = None; steps = []; done = None
    for kind, x in stream_episode(city, reg, SEEDS[city], pol):
        if kind == "init": init = x
        elif kind == "step": steps.append(x)
        else: done = x
    json.dump(dict(init=init, steps=steps, done=done), open(path + ".tmp", "w"), separators=(",", ":"))
    os.replace(path + ".tmp", path)
    return job, f"{time.time() - t0:.0f} s"


def assemble(city):
    lay = city_layout(city); regs = {}
    for reg in REGIMES:
        parts = {}
        for pol in POLICY_ORDER:
            p = os.path.join(OUT, "parts", f"{city}_{reg}_{pol}.json")
            if os.path.exists(p): parts[pol] = json.load(open(p))
        if not parts: continue
        init = next(iter(parts.values()))["init"]
        regs[reg] = dict(text=REGIME_TEXT[reg], affected=init["affected"], multiplier=init["multiplier"],
                         policies={k: dict(steps=v["steps"], done=v["done"]) for k, v in parts.items()})
    any_init = next(iter(next(iter(regs.values()))["policies"].values()))
    first = json.load(open(os.path.join(OUT, "parts", f"{city}_{next(iter(regs))}_{next(iter(regs[next(iter(regs))]['policies']))}.json")))["init"]
    data = dict(city=city, seed=SEEDS[city], zones=first["n"], fleet=first["fleet"], step_min=first["tstep_min"],
                steps=len(any_init["steps"]), layout=lay, labels=POLICY_LABELS, order=POLICY_ORDER, regimes=regs)
    json.dump(data, open(os.path.join(OUT, f"{city}.json"), "w"), separators=(",", ":"))
    print(f"wrote demo/data/{city}.json: {len(regs)} regimes, {os.path.getsize(os.path.join(OUT, f'{city}.json')) / 1e6:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--city", default="brooklyn"); ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--regimes", default=",".join(REGIMES)); ap.add_argument("--assemble-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.join(OUT, "parts"), exist_ok=True)
    if not a.assemble_only:
        # slowest controllers first so the pool stays busy
        order = ["final_qA", "q_cusum_smpc", "ma_event", "pso", "reactive"]
        jobs = [(a.city, r, p) for p in order for r in a.regimes.split(",")]
        with Pool(a.jobs) as pool:
            for i, (job, msg) in enumerate(pool.imap_unordered(run_part, jobs), 1):
                print(f"{time.strftime('%H:%M')} {i}/{len(jobs)} {job[1]:14s} {job[2]:13s} {msg}", flush=True)
    assemble(a.city)
