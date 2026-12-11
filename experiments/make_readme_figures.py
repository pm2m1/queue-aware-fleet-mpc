"""Figures for the README and docs (docs/images/*.png), drawn only from statistics/ and demo/data/.

    python experiments/make_readme_figures.py

statistics/by_regime.csv comes from experiments/summarize_by_regime.py (needs raw_results/); every other input is
committed. One palette for every figure: gold = ours, grey = baselines, teal/purple = our decentralised variants.
"""
import os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib import font_manager

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ST = os.path.join(ROOT, "statistics"); OUT = os.path.join(ROOT, "docs", "images"); os.makedirs(OUT, exist_ok=True)
J = lambda f: json.load(open(os.path.join(ST, f)))

BG, INK, MUTED, RULE = "#F4F3F0", "#22201D", "#55514B", "#C6C1B7"
OURS, TEAL, PURPLE, STRONG, REACT = "#A8711F", "#008A7F", "#6E50B0", "#35322E", "#8A857C"
if any("Inter" in f.name for f in font_manager.fontManager.ttflist):
    plt.rcParams["font.family"] = "Inter"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": RULE,
                     "font.size": 10.5, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
REG = [("stationary", "No shift"), ("surge", "Sudden surge"), ("collapse", "Demand collapse"), ("drift", "Slow drift"),
       ("shock_drift", "Shock + drift"), ("false_spike", "False spike"), ("wrong_forecast", "Wrong forecast"),
       ("correlated", "Citywide rise")]


M = lambda t: t.replace("-", "\u2212")  # true minus sign in labels


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.25); plt.close(fig); print("wrote docs/images/" + name)


def grid_x(ax):
    ax.grid(axis="x", color=RULE, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.spines["left"].set_visible(False); ax.axvline(0, color=MUTED, lw=1)


def fig_by_regime():
    d = pd.read_csv(os.path.join(ST, "by_regime.csv")); d = d[d.comparison == "ours_vs_strong_baseline"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, city, title in [(axes[0], "brooklyn", "Brooklyn, 50 fresh seeds"), (axes[1], "shenzhen", "Shenzhen, 20 fresh seeds")]:
        x = d[d.city == city].set_index("regime"); y = np.arange(len(REG))[::-1]
        v = [100 * x.loc[k, "lost_rel"] for k, _ in REG]; pr = [100 * x.loc[k, "profit_rel"] for k, _ in REG]
        ax.barh(y, v, color=OURS, height=0.62)
        for yi, vi, pi in zip(y, v, pr):
            ax.text(min(vi, 0) - 0.6, yi, M(f"{vi:+.1f}%"), va="center", ha="right", fontsize=10, fontweight="bold", color=INK)
            ax.text(1.0, yi, M(f"profit {pi:+.2f}%"), va="center", ha="left", fontsize=9, color=MUTED)
        ax.set_yticks(y, [n for _, n in REG]); ax.set_xlim(-30, 9); grid_x(ax)
        ax.set_title(title, pad=10); ax.set_xlabel("Change in riders lost vs the strong baseline (%)")
    fig.suptitle("Fewer riders lost in every demand regime, profit held", x=0.01, ha="left", fontsize=14, fontweight="bold", y=1.03)
    save(fig, "results_by_regime.png")


def fig_vs_reactive():
    d = pd.read_csv(os.path.join(ST, "by_regime.csv")); d = d[d.comparison == "ours_vs_reactive"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True); y = np.arange(len(REG))[::-1]; h = 0.36
    for ax, col, lab in [(axes[0], "profit_rel", "Profit change vs the reactive rule (%)"), (axes[1], "lost_rel", "Riders-lost change vs the reactive rule (%)")]:
        for k, (city, c, name) in enumerate([("brooklyn", OURS, "Brooklyn"), ("shenzhen", TEAL, "Shenzhen")]):
            x = d[d.city == city].set_index("regime"); v = [100 * x.loc[r, col] for r, _ in REG]
            ax.barh(y + (h / 2 if k == 0 else -h / 2), v, height=h - 0.04, color=c, label=name)
        ax.set_yticks(y, [n for _, n in REG]); grid_x(ax); ax.set_xlabel(lab)
    axes[0].set_title("Profit", pad=10); axes[1].set_title("Riders lost", pad=10)
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("Against the reactive rule a dispatcher would write by hand", x=0.01, ha="left", fontsize=14, fontweight="bold", y=1.03)
    save(fig, "vs_reactive.png")


def fig_autonomy():
    oc, sz, tr, m1 = J("octfresh.json"), J("szpso.json"), J("trigger.json"), J("gaps_m1.json")
    tm = tr["means"]
    pts = [  # (label, calls %, % of central profit, riders-lost change vs central %, colour)
        ("Central planner", 100, 100.0, None, OURS),
        ("Event-triggered agents\nBrooklyn", 100 * tr["call_rate"]["ma_event"], 100 * tm["ma_event"]["profit"] / tm["final_qA"]["profit"],
         100 * (tm["ma_event"]["lost"] / tm["final_qA"]["lost"] - 1), PURPLE),
        ("Price-guided agents\nBrooklyn", 100 * oc["means"]["psm_K3"]["calls"], 100 * (1 + oc["psm_K3_vs_central"]["profit_rel"]["mean"]),
         100 * oc["psm_K3_vs_central"]["lost_rel"]["mean"], TEAL),
        ("Price-guided agents\nShenzhen", 100 * sz["means"]["psm_K3"]["calls"], 100 * (1 + sz["psm_K3_vs_central"]["profit_rel"]["mean"]),
         100 * sz["psm_K3_vs_central"]["lost_rel"]["mean"], TEAL),
        ("Learned zone agents\nBrooklyn, no coordinator", 0, 100 * (1 + m1["M1a"]["rel"]), 100 * m1["M1b"]["rel"], STRONG)]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    off = {"Central planner": (-10, 10, "right"), "Event-triggered agents\nBrooklyn": (12, -20, "left"),
           "Price-guided agents\nBrooklyn": (-12, 16, "right"), "Price-guided agents\nShenzhen": (12, -16, "left"),
           "Learned zone agents\nBrooklyn, no coordinator": (12, -4, "left")}
    for lab, x, yv, lost, c in pts:
        ax.scatter([x], [yv], s=90, color=c, edgecolor=BG, linewidth=2, zorder=3)
        dx, dy, ha = off[lab]; txt = lab + ("" if lost is None else M(f"\n{yv:.2f}% profit, riders lost {lost:+.1f}%"))
        ax.annotate(txt, (x, yv), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=9, color=INK)
    ax.set_xlim(-8, 112); ax.set_ylim(97.2, 100.6); ax.set_xlabel("Steps on which the coordinator was called (%)")
    ax.set_ylabel("Profit, % of the central planner"); ax.grid(color=RULE, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.set_title("Price of autonomy: how much profit is kept when zones decide alone", pad=12)
    save(fig, "autonomy.png")


def fig_patience():
    d = J("patience_sweep.json")["by_p"]; ps = sorted(d, key=float)
    x = [d[p]["mean_patience_min"] for p in ps]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, key, lab, col in [(axes[0], "lost_rel", "Riders lost vs strong baseline (%)", OURS), (axes[1], "profit_rel", "Profit vs strong baseline (%)", OURS)]:
        m = np.array([100 * d[p][key]["mean"] for p in ps]); lo = np.array([100 * d[p][key]["lo"] for p in ps]); hi = np.array([100 * d[p][key]["hi"] for p in ps])
        ax.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0); ax.plot(x, m, color=col, lw=2, marker="o", ms=6)
        for k, (xi, mi) in enumerate(zip(x, m)):
            ax.annotate(M(f"{mi:+.1f}%" if key == "lost_rel" else f"{mi:+.2f}%"), (xi, mi), xytext=(-8, 0) if k == 0 else (0, 9),
                        textcoords="offset points", ha="right" if k == 0 else "center", va="center" if k == 0 else "bottom", fontsize=9)
        ax.set_xscale("log"); ax.set_xticks([3, 4, 6, 10, 20, 60], ["3", "4", "6", "10", "20", "60"]); ax.minorticks_off()
        ax.axhline(0, color=MUTED, lw=1); ax.grid(color=RULE, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
        ax.set_xlabel("Mean rider patience (minutes)"); ax.set_title(lab, pad=10)
    fig.suptitle("Robust to how patient riders are (10 seeds per point, 95% CI)", x=0.01, ha="left", fontsize=14, fontweight="bold", y=1.04)
    save(fig, "patience.png")


def fig_surge_episode():
    D = json.load(open(os.path.join(ROOT, "demo", "data", "brooklyn.json"))); R = D["regimes"]["surge"]["policies"]
    names = {"reactive": ("Reactive rule", REACT, "--", 2), "q_cusum_smpc": ("Strong baseline", STRONG, "-", 2),
             "pso": ("Price-guided agents", TEAL, "-", 2), "ma_event": ("Event-triggered agents", PURPLE, "-", 2),
             "final_qA": ("Ours, central", OURS, "-", 3)}
    fig, ax = plt.subplots(figsize=(9, 4.3)); ends = []
    for p in ["reactive", "q_cusum_smpc", "pso", "ma_event", "final_qA"]:
        st = R[p]["steps"]; t = [f["minute"] for f in st]; v = [f["cum_abandoned"] for f in st]
        lab, c, ls, lw = names[p]; ax.plot(t, v, color=c, ls=ls, lw=lw); ends.append([v[-1], v[-1], lab, c, t[-1]])
    ends.sort(key=lambda e: e[0])
    for i in range(1, len(ends)):
        if ends[i][1] - ends[i - 1][1] < 170: ends[i][1] = ends[i - 1][1] + 170
    for v, yl, lab, c, tx in ends:
        ax.annotate(f"{v:,.0f}  {lab}", (tx, v), xytext=(tx + 4, yl), textcoords="data", va="center", fontsize=9.5,
                    color=INK, fontweight="bold" if c == OURS else "normal")
    ax.axvline(45, color="#956110", ls=":", lw=1.3); ax.text(46.5, ax.get_ylim()[1] * 0.96, "minute 45: demand in two zones jumps to 3×", color="#956110", fontsize=9)
    ax.set_xlim(0, 200); ax.set_xticks([0, 30, 60, 90, 120, 144]); ax.set_xlabel("Minute of the episode")
    ax.set_ylabel("Riders who gave up waiting"); ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}")); ax.grid(color=RULE, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.set_title("One recorded episode: Brooklyn, sudden surge, seed 1400", pad=12)
    save(fig, "surge_episode.png")


if __name__ == "__main__":
    fig_by_regime(); fig_vs_reactive(); fig_autonomy(); fig_patience(); fig_surge_episode()
