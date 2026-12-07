"""
fig_reliability.py - Figure S2: split-half reliability of the out-of-fold scores and the denoising ceiling

Reads the outputs of reliability.py and writes FigS2_reliability_ceiling.png to RESULT_DIR/figures.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import RESULT_DIR

GREEN = "#2a9d8f"
ORANGE = "#e76f51"

plt.rcParams.update({"font.size": 10, "axes.linewidth": 1.0,
                     "xtick.direction": "out", "ytick.direction": "out",
                     "savefig.dpi": 300})


def main():
    base = RESULT_DIR / "subtype" / "pigd_td_reliability_walk"
    rel = pd.read_csv(base / "reliability.csv").set_index("metric")["value"]
    ceil = pd.read_csv(base / "ceiling_by_length.csv")
    sc = pd.read_csv(base / "split_half_scores.csv")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))

    ax = axes[0]
    ax.scatter(sc["score_A"], sc["score_B"], s=26, color=GREEN, alpha=0.8, edgecolor="none")
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color="0.55")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Score, odd windows")
    ax.set_ylabel("Score, even windows")
    ax.set_title("a  Split-half reliability", loc="left", fontweight="bold")
    ax.text(0.96, 0.05, f"Same partition: r = {rel['r_half_same_partition']:.3f}\n"
                        f"Cross-partition: r = {rel['r_half_used_conservative']:.3f}\n"
                        f"$\\rho$ = {rel['rho_full_spearman_brown']:.3f} (full length)",
            transform=ax.transAxes, ha="right", va="bottom")

    ax = axes[1]
    x = np.arange(len(ceil))
    ax.plot(x, ceil["BA_ceiling"], "-o", color=GREEN, lw=1.6, ms=6, label="Ceiling")
    ax.axhline(rel["BA_obs"], ls="--", lw=1.4, color=ORANGE,
               label=f"Observed ({rel['BA_obs']:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels(ceil["factor"])
    lo = rel["BA_obs"] - 0.004
    hi = ceil["BA_ceiling"].max() + 0.003
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Recording-length multiplier")
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("b  Denoising ceiling", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    out_dir = RESULT_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "FigS2_reliability_ceiling.png", bbox_inches="tight")
    print("saved", out_dir / "FigS2_reliability_ceiling.png")


if __name__ == "__main__":
    main()
