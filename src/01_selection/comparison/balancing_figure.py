"""Figure of what balancing changes: the blunder rate of every bucket in the training games against the month's.

Usage:  uv run python -m src.01_selection.comparison.balancing_figure
Output: data/01_selection/comparison/figures/balancing.pdf and .png
"""
import json

import matplotlib.pyplot as plt
import pandas as pd

from src.config import COMPARISON_DIR
from src.common.plot_style import MONTH_COLOR, MUTED, SELECTION_COLOR, WIDTH, save

RUNS = {"stratified": "Stratified run: as drawn", "stratified_balanced": "Balanced run: games swapped"}
# a bucket is shown only if the training games have at least this many moves in it
MIN_TRAIN_MOVES = 100


def main():
    buckets = pd.read_csv(COMPARISON_DIR / "buckets.csv")
    stats = json.loads((COMPARISON_DIR / "comparison.json").read_text(encoding="utf-8"))["stats"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, WIDTH * .42), sharex=True, sharey=True)
    top = 20
    for ax, (name, title) in zip(axes, RUNS.items()):
        b = buckets[buckets[f"moves_{name}_train"] >= MIN_TRAIN_MOVES]
        ax.plot([0, top], [0, top], color=MONTH_COLOR, lw=1, ls="--", zorder=1)
        ax.scatter(100 * b["rate"], 100 * b[f"rate_{name}_train"], s=9, color=SELECTION_COLOR[name], alpha=.55,
                   edgecolors="white", linewidths=.3, zorder=2)
        s = stats[name]["train"]
        ax.set_title(title, loc="left", fontweight="bold")
        ax.text(.03, .97, f"$\\chi^2$ = {s['chi2']:,.0f} over {s['df']} buckets\n"
                f"mean difference {s['mean_abs_diff_pp']:.3f} points",
                transform=ax.transAxes, va="top", fontsize=7, color=MUTED)
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_xticks(range(0, top + 1, 5))
        ax.set_yticks(range(0, top + 1, 5))
        ax.set_aspect("equal")
        ax.set_xlabel("blunder rate in the whole month (%)")
    axes[0].set_ylabel("blunder rate in the\ntraining games (%)")
    axes[1].annotate("dashed: same rate\nas the month", xy=(14, 14), xytext=(10, 3), fontsize=7, color=MUTED,
                     arrowprops={"arrowstyle": "-", "color": MUTED, "lw": .6})
    fig.tight_layout(w_pad=2)
    save(fig, COMPARISON_DIR / "figures", "balancing")
    print(COMPARISON_DIR / "figures" / "balancing.pdf")


if __name__ == "__main__":
    main()
