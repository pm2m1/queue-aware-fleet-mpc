# Reproducing the results

Three levels, from minutes to days:

1. **Check your setup** re-runs two stored episodes (about 3 minutes).
2. **Recompute every statistic** from the stored episode data (about 5 minutes, no simulation).
3. **Re-run the experiments** from scratch (hours to days on a laptop).

## Setup

Works on macOS (Intel or Apple Silicon) and Linux; on Windows use WSL (Ubuntu). Needs about 2 GB of disk and an
internet connection the first time.

```bash
git clone https://github.com/pm2m1/queue-aware-fleet-mpc.git
cd queue-aware-fleet-mpc
bash setup.sh
```

`setup.sh`:
1. installs [`uv`](https://github.com/astral-sh/uv) if it is missing;
2. on Apple Silicon, installs Rosetta 2 if it is missing (the CBC solver bundled with PuLP is an Intel binary);
3. creates `.venv` with Python 3.11 and the pinned packages in `requirements.txt`
   (on Linux it installs the CPU build of PyTorch, which RL4AMOD imports but this project never uses; set `PYPI_TORCH=1` for the default build);
4. downloads RL4AMOD at commit `76bea1b` into `third_party/RL4AMOD`;
5. writes `env.sh` and runs `scripts/check_setup.py`.

It must end with `SETUP OK: this machine reproduces the stored results.` In every new terminal run `source env.sh`.

`scripts/check_setup.py` checks package versions and the RL4AMOD commit, runs two correctness tests, re-runs the
Brooklyn surge episode for seed 1400 with the reactive rule and the full system, and compares profit and riders lost
with the stored values. `--quick` skips the planner episode.

### Small differences across CPUs
The stored episodes were produced on x86 Linux, where every episode re-runs exactly. On another CPU type (for example
Apple Silicon) floating-point details differ in the last digits; the planner's LPs often have several equally good
solutions, so a tiny difference can pick another one and a 49-step episode drifts slightly. On an M-series Mac the
reactive episode differs by 0.002% and the planner by 0.3% in profit, against a seed-to-seed spread of about 0.5%.
Every conclusion is about averages over 10 to 50 seeds, so this changes no result. Do not mix episodes from different
machines in one comparison.

### Troubleshooting
| Problem | Fix |
|---|---|
| `uv: command not found` after setup | open a new terminal, or `export PATH="$HOME/.local/bin:$PATH"` |
| `Bad CPU type in executable` or a PuLP solver error on a Mac | `softwareupdate --install-rosetta --agree-to-license`, then `bash setup.sh` again |
| `RL4AMOD_DIR ... not set` | `source env.sh` |
| profit differs from the stored value by more than 1% | check the package versions printed by `check_setup.py` against `docs/environment.txt` |

## Tests

```bash
for t in tests/test_*.py; do python -W ignore "$t" || echo "FAILED: $t"; done
```

| Test | Checks | Time |
|---|---|---|
| `test_bocpd_exact.py` | BOCPD run-length posterior against brute-force enumeration of every change-point configuration | 1 s |
| `test_lp_queue_v3_duals.py` | LP dual prices V and W against finite differences of the optimum | 3 s |
| `test_lp_v2_parity.py` | the vectorised LP gives the same optimum as the reference LP on real mid-episode states | 1 min |
| `test_lp_v3_parity.py` | the extended LP equals the base LP when no option is used; each option behaves as specified | 10 s |
| `test_timer_equivalence.py` | timer-triggered agents reproduce the zone agents exactly when called every K steps | 40 s |
| `test_v3_stage0.py` | queue with `p = 1` equals no queue; rider conservation; queue LP with `p = 1` equals the base LP | 30 s |
| `test_v4_addons.py` | each planner variant runs a full surge episode; with every option off it reproduces the base planner | 4 min |

## Recompute every statistic

The analysis scripts read the per-step episode data in `raw_results/` (about 190 MB unpacked, 75 MB compressed).
It is not in Git; download it from the release:

```bash
gh release download v1.0 --pattern raw_results.tar.gz   # or download it from the Releases page
tar xzf raw_results.tar.gz
```

Then, each command rewrites one file in `statistics/`:

```bash
python experiments/analyze_confirm.py                                                  # confirm_results.json, confirm_primary.csv, confirm_by_scenario.csv
python experiments/analyze_s3b.py                                                      # s3b_results.json
python experiments/analyze_auditfix.py                                                 # auditfix.json
python experiments/analyze_trigger.py                                                  # trigger.json
python experiments/analyze_octfresh.py                                                 # octfresh.json
python experiments/analyze_szpso.py                                                    # szpso.json
python experiments/analyze_shenzhen.py raw_results/shenzhen/sz statistics/shenzhen.json
python experiments/analyze_patience.py raw_results/patience statistics/patience_sweep.json
python experiments/analyze_deadline.py raw_results/deadline statistics/deadline.json
python experiments/analyze_ed.py statistics/ed.json
python experiments/analyze_gaps.py long                                                # gaps_long.json
python experiments/analyze_gaps.py m1                                                  # gaps_m1.json
python experiments/decision_times.py                                                   # decision_times.json
python experiments/summarize_by_regime.py                                              # by_regime.csv
git diff --stat statistics/                                                            # expect float-formatting noise only
```

Checked in a fresh copy of this repository with newer NumPy, SciPy and pandas than the pinned ones: all 14 JSON files
match the committed ones to a relative difference below 1e-9, and the CSV files differ only in the last printed digit.

Redraw the figures (reads only `statistics/` and `demo/data/`):

```bash
python experiments/make_readme_figures.py      # docs/images/*.png
```

## Re-run experiments

`experiments/run_v8.py` runs any set of controllers on any regimes and seeds:

```bash
# Brooklyn, one regime, two seeds, reactive rule vs full system
python -W ignore experiments/run_v8.py --policies configs/fix1r/fresh.json:reactive,final_qA \
  --scenarios surge --seeds 1400-1401 --queue-p 0.3 --jobs 2 --out my_runs/surge.csv

# Shenzhen (slower: a few seconds per step for the planner)
python -W ignore experiments/run_v8.py --city shenzhen_downtown_west --policies configs/shenzhen/sz.json:reactive,final_qA \
  --scenarios surge --seeds 1700-1700 --queue-p 0.3 --jobs 2 --out my_runs/sz_surge.csv
```

Options: `--scenarios` takes any of `stationary,surge,collapse,drift,shock_drift,false_spike,wrong_forecast,correlated`;
`--queue-p` is the environment's abandonment probability; `--fleet-scale` and `--shock-mag` scale the fleet and the
size of the shift. Write your own runs to a new folder such as `my_runs/`.

The exact launches of every reported test are recorded in `experiments/*_driver.sh` (they contain the original
machine's paths, so read them rather than run them). The 50-seed Brooklyn test took about 9 hours on 2 cores; Shenzhen
episodes take several times longer than Brooklyn ones.

## Determinism and integrity

- Demand: `numpy.random.default_rng(10000 + seed)`, identical for every controller. Controller randomness:
  `default_rng(1_000_000 + seed)`.
- HiGHS is deterministic for a fixed input: on the same machine an episode re-runs bit for bit.
- Every result file in `raw_results/` has a `_manifest.json` with SHA-256 prefixes of the code that produced it.
- `decisions/*.sha256` record the hashes of each plan, its configs and its code before the results existed. Check them with
  `grep -hE '^[0-9a-f]{64}  ' decisions/*.sha256 | sha256sum -c` (run after downloading `raw_results/`, which some records cover).
  One record does not match: `experiments/train_zone_agents.py` in `gaps_plan.sha256`, which changed after that plan was hashed.
