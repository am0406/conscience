"""Draws figures/main.png from results/neural.csv and results/simple.csv. Needs matplotlib."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = [("conscience_share", "Conscience: share who feel worse cheating unseen than cooperating", "#f47230"),
          ("coop_rate", "Cooperation: share of choices that were to cooperate", "#257de0")]
WORLDS = [("strict", "Strict: police present 90% of the time"),
          ("patchy", "Patchy: police present 30% of the time"),
          ("none", "None: no police at any point")]
OFF, ON, END = 1500, 3000, 3500
# Each version has its own name for the main condition (no control).
VERSIONS = [("neural", "feelings", "Neural version"), ("simple", "selection", "Simple version")]

runs = defaultdict(list)
for version, main, _ in VERSIONS:
    for row in csv.DictReader(open(HERE.parent / f"results/{version}.csv")):
        if row["control"] == main:
            for key, _, _ in SERIES:
                runs[version, row["world"], key, int(row["seed"])].append(
                    (int(row["gen"]), float(row[key])))

plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(3, 2, figsize=(14, 11), sharex=True, sharey=True, facecolor="white")
fig.subplots_adjust(left=0.05, right=0.98, top=0.80, bottom=0.05, hspace=0.32, wspace=0.09)
panels = [(axes[i, j], v[0], *w) for i, w in enumerate(WORLDS) for j, v in enumerate(VERSIONS)]
for ax, version, world, title in panels:
    for key, label, color in SERIES:
        seeds = [runs[k] for k in sorted(runs) if k[:3] == (version, world, key)]
        assert len(seeds) == 10 and len({len(s) for s in seeds}) == 1
        for s in seeds:
            ax.plot(*zip(*s), color=color, lw=0.7, alpha=0.4)
        mean = [(s[0][0], sum(v for _, v in s) / len(s)) for s in zip(*seeds)]
        ax.plot(*zip(*mean), color="white", lw=5)
        ax.plot(*zip(*mean), color=color, lw=2.6, label=label)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=20 if world != "none" else 8)
    if world != "none":
        for x, text in ((OFF, "Policing off"), (ON, "Policing back on")):
            ax.axvline(x, color=MUTED, lw=1.5, dashes=(4, 2.7))
            ax.text(x, 1.05, text, ha="center", va="bottom", fontsize=10, color=INK)
    ax.set(xlim=(0, END), ylim=(-0.02, 1.02), yticks=[0, .25, .5, .75, 1],
           yticklabels=["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
for ax in axes[-1]:
    ax.set_xlabel("Generation")
    ax.set_xticks(range(0, END + 1, 500), [f"{x:,}" for x in range(0, END + 1, 500)])
for ax, (_, _, name) in zip(axes[0], VERSIONS):
    fig.text(ax.get_position().x0, 0.862, name, fontsize=14, fontweight="bold")
fig.suptitle("When strict policing ended, cooperation fell in steps, more slowly in the simple version",
             x=0.05, y=0.985, ha="left", fontsize=15, fontweight="bold")
fig.text(0.05, 0.952, "Thin lines are the 10 seeds; thick lines are their average, which smooths out the steps.",
         color=MUTED)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.043, 0.945), frameon=False)
fig.savefig(HERE / "main.png", dpi=150)
