# -*- coding: utf-8 -*-
"""fig_loso_subtype.py - Redraw Figure 2 and Figure 5 of the manuscript from the LOSO summary.

Revision 1 (Reviewer 2, Comment 3): larger fonts, legends moved out of the axes, main conclusions annotated directly in the figure.
The original outputs Fig2_subtype_results_LOSO.png / Fig9_microstate_2x2_LOSO.png are left unchanged.

Data: results_nomuscle/loso_main/subtype_summary.csv (AUC, 95% CI and DeLong p per cell)
Output: results_nomuscle/figures_manuscript/Fig2_subtype_results_LOSO_rev1.png
         results_nomuscle/figures_manuscript/Fig5_static_vs_dynamic_LOSO_rev1.png
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results_nomuscle" / "loso_main"
OUT = ROOT / "results_nomuscle" / "figures_manuscript"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    # Revision 1 (Reviewer 2, Comment 3): smaller canvas and larger fonts, so that at the 15.75 cm column width
    # the main text is >= 7.5 pt and the value labels >= 6.5 pt (the original 9.4 in canvas with 6.4 pt labels gave 3.5 pt)
    "font.size": 9,
    "axes.linewidth": 0.8,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
})

S = pd.read_csv(SRC / "subtype_summary.csv")
S["AUC"] = pd.to_numeric(S["AUC"], errors="coerce")
S["dAUC"] = pd.to_numeric(S["dAUC"], errors="coerce")
S["DeLong_p"] = pd.to_numeric(S["DeLong_p"], errors="coerce")

FAM = ["Spectral120", "Spectral30", "MAST15", "MicroDyn11", "Ens30_MAST"]
LAB = {
    "Spectral120": "S120",
    "Spectral30": "S30",
    "MAST15": "MAST15",
    "MicroDyn11": "MicroDyn11",
    "Ens30_MAST": "Ens30",
}
NULL_MEAN = 0.492  # mean of the empirical null distribution for the PIGD/TD walking cell


def parse_ci(txt):
    nums = re.findall(r"-?\d+\.\d+", str(txt))
    return float(nums[0]), float(nums[1])


def auc_cell(fam, cond):
    r = S[(S.task == "PIGD_vs_TD") & (S.condition == cond) & (S.family == fam)]
    r = r[r.AUC.notna()]
    if r.empty:
        return None
    r = r.iloc[0]
    lo, hi = parse_ci(r.CI95)
    return float(r.AUC), lo, hi


def delta_cell(fam):
    r = S[(S.task == "PIGD_vs_TD") & (S.condition == "walk-minus-rest") &
          (S.family == fam)]
    if r.empty:
        return None
    r = r.iloc[0]
    lo, hi = parse_ci(r.CI95)
    p = r.DeLong_p
    return float(r.dAUC), lo, hi, (float(p) if pd.notna(p) else np.nan)


def strip_spines(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fmt_p(p):
    if not np.isfinite(p):
        return "p = n/a"
    if p < 0.01:
        return f"p = {p:.4f}"
    return f"p = {p:.2f}"


# ---------------------------------------------------------------- Fig. 2
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6),
                         gridspec_kw={"width_ratios": [1.6, 1.0],
                                      "wspace": 0.48})

ax = axes[0]
x = np.arange(len(FAM))
w = 0.38
for i, (cond, color, label) in enumerate(
        [("rest", "#9aa4ab", "Resting"), ("walk", "#d35400", "Walking")]):
    vals, err_lo, err_hi = [], [], []
    for f in FAM:
        cell = auc_cell(f, cond)
        if cell is None:
            vals.append(np.nan)
            err_lo.append(0.0)
            err_hi.append(0.0)
        else:
            v, lo, hi = cell
            vals.append(v)
            err_lo.append(v - lo)
            err_hi.append(hi - v)
    pos = x + (i - 0.5) * w
    ax.bar(pos, vals, w, color=color, edgecolor="black", linewidth=0.6,
           label=label, zorder=3)
    ax.errorbar(pos, vals, yerr=[err_lo, err_hi], fmt="none", ecolor="black",
                elinewidth=1.0, capsize=2.6, zorder=4)
    for p, v, eh in zip(pos, vals, err_hi):
        if np.isfinite(v):
            ax.text(p, v + eh + 0.015, f"{v:.2f}", ha="center", fontsize=7.8,
                    va="bottom")

ax.axhline(0.5, ls="--", lw=1.0, color="black", zorder=2)
ax.plot([], [], ls=":", lw=1.0, color="#7f8c8d",
        label=f"permutation null ({NULL_MEAN:.3f})")
ax.axhline(NULL_MEAN, ls=":", lw=1.0, color="#7f8c8d", zorder=2)
ax.set_xticks(x)
ax.set_xticklabels([LAB[f] for f in FAM], fontsize=8.2)
ax.set_ylabel("Macro-AUC (LOSO, PIGD vs TD)", fontsize=9)
ax.set_ylim(0.28, 0.90)
# single-row legend above the axes, no longer covering the bars
ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=3,
          bbox_to_anchor=(0.0, 1.0), handlelength=1.4, columnspacing=0.9,
          borderaxespad=0.0)
ax.set_title("(a) Discrimination by family and condition (n = 87)", fontsize=9.5,
             loc="left", pad=22)
strip_spines(ax)

ax = axes[1]
order = ["Spectral120", "Spectral30", "MAST15", "MicroDyn11"]
ypos = np.arange(len(order))[::-1]
for yy, f in zip(ypos, order):
    cell = delta_cell(f)
    if cell is None:
        continue
    v, lo, hi, p = cell
    col = "#c0392b" if f == "Spectral120" else "#2c3e50"
    ax.plot([lo, hi], [yy, yy], color=col, lw=1.6, solid_capstyle="round")
    ax.plot([lo, lo], [yy - 0.10, yy + 0.10], color=col, lw=1.0)
    ax.plot([hi, hi], [yy - 0.10, yy + 0.10], color=col, lw=1.0)
    ax.plot(v, yy, "o", color=col, ms=7, zorder=4)
    ax.text(hi + 0.02, yy, fmt_p(p), va="center", fontsize=8.5, color=col)

ax.axvline(0, ls="--", lw=1.0, color="black")
ax.set_yticks(ypos)
# the x-axis labels of panel (a) already give the full family names; short names are used here to avoid intruding into the left panel
SHORT = {"Spectral120": "S120", "Spectral30": "S30",
         "MAST15": "MAST15", "MicroDyn11": "MicroDyn11"}
ax.set_yticklabels([SHORT[f] for f in order], fontsize=8.8)
ax.set_xlabel("ΔAUC (walking − resting)", fontsize=9)
ax.set_xlim(-0.26, 0.60)
ax.set_ylim(-0.6, len(order) - 0.4)
ax.set_title("(b) Condition effect (walking − resting)", fontsize=9.5, loc="left")
strip_spines(ax)

fig.savefig(OUT / "Fig2_subtype_results_LOSO_rev1.png")
plt.close(fig)

# ------------------------------------------------------------- Fig. 5
fig, ax = plt.subplots(figsize=(5.6, 3.7))
series = [
    ("Spectral120", "S120 (spectral)", "#c0392b", "o"),
    ("Spectral30", "S30 (relative power)", "#e67e22", "s"),
    ("MicroDyn11", "MicroDyn11 (dynamics)", "#2980b9", "^"),
]
xs = np.array([0.0, 1.0])
for fam, lab, col, mk in series:
    v, lo, hi = [], [], []
    for cond in ("rest", "walk"):
        a = auc_cell(fam, cond)
        v.append(a[0])
        lo.append(a[1])
        hi.append(a[2])
    ax.errorbar(xs, v, yerr=[[v[i] - lo[i] for i in range(2)],
                             [hi[i] - v[i] for i in range(2)]],
                marker=mk, color=col, ls="-", lw=1.8, ms=5.5, capsize=3,
                zorder=3)
    d = delta_cell(fam)
    tag = lab
    if d is not None:
        dv, _, _, dp = d
        tag = f"{lab}\nΔAUC {dv:+.3f}, {fmt_p(dp)}"
    ax.text(1.10, v[1], tag, fontsize=8.5, color=col, va="center",
            linespacing=1.2)

ax.axhline(0.5, ls="--", lw=1.0, color="black")
ax.axhline(NULL_MEAN, ls=":", lw=1.0, color="#7f8c8d")
ax.text(0.40, 0.462, f"empirical null\nmean ({NULL_MEAN:.3f})",
        fontsize=8, color="#7f8c8d", va="top", linespacing=1.25)
# the main conclusion (crossover) is stated in the title; no extra text box inside the figure
ax.set_xticks(xs)
ax.set_xticklabels(["Resting", "Walking"], fontsize=9.5)
ax.set_xlim(-0.36, 2.30)
ax.set_ylim(0.335, 0.845)  # covers the CI ends of S120 rest (0.361) and walk (0.810)
ax.set_ylabel("Macro-AUC (LOSO, PIGD vs TD)", fontsize=9)
ax.set_title("Crossover of static and dynamic feature families under LOSO",
             fontsize=9.5, loc="left")
strip_spines(ax)

fig.savefig(OUT / "Fig5_static_vs_dynamic_LOSO_rev1.png")
plt.close(fig)

print("saved:", OUT / "Fig2_subtype_results_LOSO_rev1.png")
print("saved:", OUT / "Fig5_static_vs_dynamic_LOSO_rev1.png")
