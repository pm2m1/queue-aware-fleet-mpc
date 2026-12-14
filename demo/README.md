# Live demo

Two cities, eight demand shifts, five controllers, all on the real RL4AMOD simulator. Works offline: no internet,
no web fonts, and a standard-library Python server.

![Demo board](../docs/images/demo_light.png)

## Run it
Online (replays only): https://pm2m1.github.io/queue-aware-fleet-mpc/. It is built from this folder by `demo/build_static.py` and published by
`.github/workflows/pages.yml` on every push to `main` that changes the demo.

Locally, with live runs:
```bash
source env.sh
python -W ignore demo/server.py           # then open http://localhost:8007
```
The page fits one screen with no scrolling from 1024×768 up, and scales itself up on large displays (1760 px wide and
above), so leave browser zoom at 100%. Below 960 px wide it stacks into one column.

## Keys
| Key | Does |
|---|---|
| T | start or end the guided tour |
| N or Enter / P | next / previous tour step |
| Space | play or pause |
| ← → / Home / End | one step back or forward / start / end of the episode |
| 1–8 | choose a demand shift |
| C | switch city |
| R | end-of-episode results table |
| D | light or dark theme |

## What is on screen
- **Two maps, A and B.** Pick any controller on each side (default: reactive rule vs the central planner). Zones are
  placed by travel time between them, because the city files have no map coordinates. Number in a zone = idle cars;
  red disc = riders waiting (area proportional to the count); arrows = empty cars sent to another zone, in that
  controller's colour; dashed amber ring = zone hit by the shift; red ring = that zone's detector raised an alarm.
  The badge shows whether the planner ran this step or the zones acted alone.
- **Minute 45 note**: when playback reaches the shift, a short note over the maps says what changed and where.
- **Riders lost so far**: all five controllers, live, with the change against the reactive rule. Gold is the central planner.
- **Over-time chart**: riders lost, profit or riders waiting, drawn up to the current minute. Hover for values, click to jump.
- **When zones called the coordinator**: one cell per 3-minute step for the central, price-guided and event-triggered
  modes; a red underline marks a detector alarm.
- **Results (R)**: profit, share of central profit, riders lost against the reactive rule, share of steps with a
  coordinator call and mean decision time.
- **Run live**: a brand-new episode on any seed, all five controllers in parallel on the real simulator, streamed step
  by step (Brooklyn about 30–60 s, Shenzhen several minutes). One live run at a time.

## The guided tour (T), about 3 minutes
Every number on the tour cards is computed in the page from the recorded episodes, except step 7, which quotes the
averages over fresh seeds from `statistics/`.

1. **Sudden surge, Brooklyn**, reactive vs ours: 2,788 vs 2,465 riders lost (−11.6%), $121k vs $145k.
2. **Strong baseline vs ours**: look-ahead alone earns $144k but loses 3,023 riders, 8.4% more than the reactive rule.
3. **Price-guided agents**: coordinator on 35% of steps, 98.8% of central profit in this episode.
4. **Event-triggered agents**: few calls before the shift, nearly every step after it. In this one episode it beats
   central (100.4%); over 20 fresh seeds it keeps 99.06% with 2.1% more riders lost.
5. **False spike**: the zones call at minutes 45 and 48, then drop back; ours loses 629 riders vs 948.
6. **Shenzhen**: reactive 3,047, strong baseline 2,374, ours 2,077 riders lost.
7. **The evidence**: averages over 20 to 50 fresh seeds for every claim on the board.

## Where the data comes from
`demo/precompute.py` records one episode per shift and controller with the frozen experiment settings: Brooklyn seed
1400 and Shenzhen seed 1700, the same episodes as in the stored results.

```bash
python -W ignore demo/check_recorded.py    # all 40 recorded episodes with a stored counterpart match it exactly (needs raw_results/)
python -W ignore demo/check_engine.py      # re-runs two episodes live; must print ENGINE MATCHES STORED EPISODES
```

`check_engine.py` is exact on x86 Linux and within about 0.5% on Apple Silicon (see [reproducing](../docs/reproduce.md)).
One episode can differ from the averages over many seeds; the tour says so where it matters.

To re-record: `python -W ignore demo/precompute.py --city brooklyn --jobs 8` (about 3 minutes on a laptop), then
`--city shenzhen` (about 20 minutes).

## Files
| File | Role |
|---|---|
| `index.html` | the whole page: layout, maps, charts, tour, live client (no external requests) |
| `server.py` | serves the page and `data/*.json`; `/api/live` streams a live run as server-sent events |
| `sim_stream.py` | the experiment episode loop as a generator, one JSON frame per step |
| `precompute.py` | records every regime × controller for one seed per city into `data/<city>.json` |
| `check_recorded.py`, `check_engine.py` | consistency checks against the stored results |
