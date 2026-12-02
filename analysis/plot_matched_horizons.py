import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

import argparse
from pathlib import Path
from statistics import median
parser = argparse.ArgumentParser(description="Plot Figure 1 from five summary.json files.")
parser.add_argument("summaries", type=Path, nargs=5)
parser.add_argument("--out", type=Path, default=Path("results/paper/dmp_matched_horizon_scatter.pdf"))
args = parser.parse_args()
results = [json.loads(p.read_text()) for p in args.summaries]
if {r["replicate"] for r in results} != {f"r{i:02d}" for i in range(5)}:
    raise ValueError("Expected five distinct archived replicates")
for r in results:
    if [v["depth"] for v in r["horizons"]] != list(range(1,21)):
        raise ValueError("Expected depths 1 through 20")
def gain(r):
    row = r["horizons"][11]
    return row["dmp_eventual_rmse"] - row["dmp2_eventual_rmse"]
focus = sorted(results, key=gain)[2]
styles = {"dmp": ("DMP", "#23678d", "o"), "dmp2": ("DMP₂", "#af511b", "s")}
ink, muted = "#20313e", "#4e606d"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "text.color": ink,
    "axes.labelcolor": ink, "axes.spines.right": False, "axes.spines.top": False,
    "xtick.color": muted, "ytick.color": muted, "pdf.fonttype": 42,
})
fig, axes = plt.subplots(1, 2, figsize=(10.9, 5.1), sharey=True)
fig.subplots_adjust(left=.084, right=.968, bottom=.35, top=.788, wspace=.15)
fig.text(.084, .943, "Matched-depth DMP accuracy", fontsize=17, weight="bold")
fig.text(.084, .884,
    "Watts–Strogatz · 5,000 nodes · mean degree 10 · 1% seeds · target diffusion 35%",
    fontsize=9.8, color=muted)
for ax, reference, title in zip(axes, ("finite", "eventual"),
        ("A   Activation by depth t", "B   Eventual activation")):
    ax.set_title(title, loc="left", weight="bold", fontsize=11, pad=9)
    ax.set_xlim(.55, 20.45)
    ax.set_ylim(-.008, .36)
    ax.set_xticks([1, 4, 7, 10, 12, 16, 20])
    ax.yaxis.set_major_locator(MultipleLocator(.05))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e1e7eb", linewidth=.75)
    for depth in (10, 12):
        ax.axvline(depth, color="#81929f", alpha=.6, linewidth=.9,
                   linestyle=(0, (3, 3)), zorder=1)
    for key, (_, color, marker) in styles.items():
        metric = f"{key}_{reference}_rmse"
        for run in results:
            if run is not focus:
                ax.scatter([x["depth"] for x in run["horizons"]],
                           [x[metric] for x in run["horizons"]],
                           s=15, color=color, marker=marker,
                           alpha=.23, linewidths=0, zorder=2)
        rows = focus["horizons"]
        xs, ys = [x["depth"] for x in rows], [x[metric] for x in rows]
        ax.plot(xs, ys, color=color, linewidth=1, alpha=.72, zorder=3)
        ax.scatter(xs, ys, s=27, color=color, marker=marker,
                   edgecolor="white", linewidth=.45, zorder=4)
    ax.set_xlabel("Actual propagation depth t")
axes[0].set_ylabel("RMSE against Monte Carlo")
handles = [Line2D([0], [0], color=c, marker=m, markersize=5,
                 linewidth=1, label=name) for name, c, m in styles.values()]
legend = fig.legend(handles=handles, bbox_to_anchor=(.075, .177), loc="lower left",
           ncol=2, frameon=False, handlelength=2, columnspacing=1.3)
fig.text(.31, .222,
         "Solid markers: replicate with the median eventual RMSE reduction at depth 12",
         fontsize=8.8, color=muted)
fig.text(.31, .186, "Faint markers: four other replicates",
         fontsize=8.8, color=muted)
fig.text(.084, .112,
         "At depth 10, DMP₂ has lower by-time RMSE while DMP has lower eventual RMSE on all five replicates.",
         fontsize=8.5, color=muted)
fig.text(.084, .073,
         "At depth 12, DMP₂ has lower RMSE against both references on all five replicates. Each uses 50,000 shared MC cascades.",
         fontsize=8.5, color=muted)
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
lower_text = [label.get_window_extent(renderer) for label in fig.texts]
lower_text.append(legend.get_window_extent(renderer))
for ax in axes:
    label_bounds = ax.xaxis.label.get_window_extent(renderer)
    if any(label_bounds.padded(5).overlaps(bounds) for bounds in lower_text):
        raise AssertionError("X-axis label overlaps the legend or figure notes")
args.out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.out)
plt.close(fig)
