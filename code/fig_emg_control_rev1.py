# -*- coding: utf-8 -*-
"""fig_emg_control_rev1.py - Rebuild Figure 3 of the manuscript (direct EMG control on the FoG dataset).

Revision 1 (Reviewer 2, Comment 3): larger fonts, legends moved out of the axes, one line stating the conclusion under each panel title.
Same logic as the original figure code; the data are read directly from the CSV files, no numbers are typed by hand.

Data: results_nomuscle/fog_emg_control/band_correlations.csv, regression_r2.csv
Output: results_nomuscle/figures_manuscript/Fig3_emg_control_rev1.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results_nomuscle" / "fog_emg_control"
OUT = ROOT / "results_nomuscle" / "figures_manuscript"
OUT.mkdir(parents=True, exist_ok=True)

# Canvas width 9.0 in; when reduced to the 15.75 cm column the scale factor is about 0.69:
# base 10 pt -> 6.9 pt, value labels 8.5 pt -> 5.9 pt (the original 9.6 in canvas with 6.2 pt labels gave 4.0 pt)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.linewidth": 0.8,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
})
C_A, C_B, C_C, C_TH = "#B4B2A9", "#1D9E75", "#7F77DD", "#D85A30"
BAND_GREEK = ["δ", "θ", "α", "β", "γ"]

db = pd.read_csv(SRC / "band_correlations.csv")
dr = pd.read_csv(SRC / "regression_r2.csv")
s = db[db["split"] == "all"]
bands = ["delta", "theta", "alpha", "beta", "gamma"]


def per_subj(power, band):
    g = s[(s["power"] == power) & (s["band"] == band)]
    return g.groupby("pid")["rho_diff"].mean()


abs_v = [abs(per_subj("abs", b).mean()) for b in bands]
rel_v = [abs(per_subj("rel", b).mean()) for b in bands]

fig, axes = plt.subplots(1, 3, figsize=(9.0, 4.0))
fig.subplots_adjust(wspace=0.55, top=0.84)
x = np.arange(len(bands)); w = 0.38

# (a) absolute vs relative
ax = axes[0]
ax.bar(x - w / 2, abs_v, w, color=C_A, label="Absolute power", alpha=0.9)
ax.bar(x + w / 2, rel_v, w, color=C_B, label="Relative power", alpha=0.9)
ax.axhline(0.30, ls="--", lw=0.9, color=C_TH)
ax.text(-0.45, 0.305, "0.30 threshold", ha="left", fontsize=8,
        color=C_TH, va="bottom")
ax.set_xticks(x); ax.set_xticklabels(BAND_GREEK, fontsize=11)
ax.set_ylabel("|ρ_diff| with EMG (differenced)", fontsize=9)
ax.set_ylim(0, 0.37)
ax.legend(fontsize=8.5, frameon=False, loc="lower left", ncol=2,
          bbox_to_anchor=(0.0, 1.0), handlelength=1.3, columnspacing=1.0,
          borderaxespad=0.0, handletextpad=0.5)
ax.set_title("a  Absolute vs relative power", loc="left",
             fontweight="bold", fontsize=10, pad=22)
for i, (a_, r_) in enumerate(zip(abs_v, rel_v)):
    ax.text(i - w / 2, a_ + 0.008, f"{a_:.3f}", ha="center", fontsize=8.5)
    ax.text(i + w / 2, r_ + 0.008, f"{r_:.3f}", ha="center", fontsize=8.5)

# (b) region level
ax = axes[1]
rg = s[s["power"] == "rel"].groupby(["pid", "region"])["rho_diff"].mean()
rm = rg.groupby("region").mean()
rs = rg.groupby("region").std(ddof=1)
order = rm.abs().sort_values(ascending=False).index.tolist()
ax.bar(range(len(order)), [rm[o] for o in order], 0.55, color=C_B, alpha=0.9)
ax.errorbar(range(len(order)), [rm[o] for o in order],
            yerr=[rs[o] for o in order], fmt="none",
            ecolor="#2C2C2A", elinewidth=0.9, capsize=3)
ax.axhline(0.05, ls="--", lw=0.9, color=C_TH)
ax.text(len(order) - 0.5, 0.054, "0.05 threshold", ha="right",
        fontsize=8, color=C_TH, va="bottom")
ax.axhline(0, color="#888780", lw=0.7)
ax.set_xticks(range(len(order)))
ax.set_xticklabels(order, rotation=30, ha="right", fontsize=8.5)
ax.set_ylabel("ρ_diff (relative power)", fontsize=9)
ax.set_ylim(-0.07, 0.10)
ax.set_title("b  No regional EMG hotspot", loc="left",
             fontweight="bold", fontsize=10, pad=22)

# (c) residual variance kept
ax = axes[2]
d2 = dr[dr["split"] == "all"]
r2 = [d2[d2["band"] == b]["cv_r2"].mean() for b in bands]
keep = [max(0, 1 - v) for v in r2]
ax.bar(range(len(bands)), keep, 0.55, color=C_C, alpha=0.9)
ax.set_xticks(range(len(bands))); ax.set_xticklabels(BAND_GREEK, fontsize=11)
ax.set_ylim(0.94, 1.004)
ax.set_ylabel("Variance retained after\nregressing out EMG", fontsize=9)
ax.set_title("c  EEG bands are not EMG-driven", loc="left",
             fontweight="bold", fontsize=10, pad=22)
for i, v in enumerate(keep):
    ax.text(i, v - 0.0015, f"{v*100:.1f}%", ha="center", fontsize=8.5, va="top")

for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.suptitle("Direct EMG control on MultimodalFoG (n = 10)", fontsize=9.5, y=1.0)
fig.savefig(OUT / "Fig3_emg_control_rev1.png")
plt.close(fig)
print("saved:", OUT / "Fig3_emg_control_rev1.png")
