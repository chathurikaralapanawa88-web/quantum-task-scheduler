"""Draw the README figures from the saved results. Run:  python make_figures.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": MUTED, "figure.dpi": 160})
OUT, DATA = Path("results/figures"), Path("results/processed")
SIZES = (4, 6, 8)


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def grouped(ax, groups, colors):
    """groups: {name: [(mean, low, high) per task count]}"""
    width = 0.8 / len(groups)
    for i, ((name, rows), color) in enumerate(zip(groups.items(), colors)):
        x = np.arange(len(rows)) + (i - (len(groups) - 1) / 2) * width
        mean, low, high = np.array(rows).T
        ax.bar(x, mean, width * 0.92, color=color, label=name)
        ax.errorbar(x, mean, yerr=[mean - low, high - mean], fmt="none", ecolor=INK, elinewidth=1)
        for a, m, h in zip(x, mean, high):
            ax.text(a, h + 0.5, f"{m:.1f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(SIZES)), [f"{n} tasks" for n in SIZES])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    e = json.loads(sorted(DATA.glob("experiment_2*.json"))[-1].read_text())["summary"]
    fig, ax = plt.subplots(figsize=(7.2, 4))
    grouped(ax, {"AI prediction": [e[f"{n}|prediction_error"] for n in SIZES],
                 "Quadratic formula": [e[f"{n}|formula_error"] for n in SIZES],
                 "QAOA": [e[f"{n}|qaoa_error"] for n in SIZES]}, (BLUE, ORANGE, AQUA))
    style(ax, "The formula adds the most delay")
    ax.set_ylabel("Extra finish time (%)")
    ax.set_ylim(0, 25)
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "error_sources.png"); plt.close(fig)

    f = json.loads(sorted(DATA.glob("improved_formula_2*.json"))[-1].read_text())["summary"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4), sharey=True)
    for ax, key, title in zip(axes, ("formula", "qaoa_best", "qaoa"),
                              ("Exact answer to the formula", "QAOA, best of 10 shots", "QAOA, average shot")):
        grouped(ax, {"Original weights": [f[f"{n}|measured|old|{key}"] for n in SIZES],
                     "Tuned weights": [f[f"{n}|measured|new|{key}"] for n in SIZES]}, (ORANGE, BLUE))
        style(ax, title)
    axes[0].set_ylabel("Extra finish time (%)")
    axes[0].set_ylim(0, 45)
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "tuned_formula.png"); plt.close(fig)

    m = json.loads((DATA / "hardware_comparison.json").read_text())["mean_makespan"]
    names = ["Ideal simulator", "IQM Garnet", "Random choice"]
    values = [m["ideal"], m["hardware"], m["random"]]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.barh(names[::-1], values[::-1], 0.6, color=["#b8b8b8", BLUE, "#b8b8b8"])
    ax.errorbar(m["hardware"], 1, xerr=[[m["hardware"] - m["hardware_95"][0]],
                                        [m["hardware_95"][1] - m["hardware"]]], fmt="none", ecolor=INK, elinewidth=1)
    for y, v in enumerate(values[::-1]):
        ax.text(v + 0.3, y, f"{v:.2f} s", va="center", color=INK)
    style(ax, "Average finish time, 4 example tasks (lower is better)")
    ax.yaxis.grid(False); ax.set_xlim(0, 14.5); ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlabel("Seconds")
    fig.tight_layout(); fig.savefig(OUT / "hardware.png"); plt.close(fig)


if __name__ == "__main__":
    main()
