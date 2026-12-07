# -*- coding: utf-8 -*-
"""fig_supp_s9_rev1.py - Supplementary Fig. S5 (panel b of the former Fig. S10, redrawn as a single panel):
sensitivity of the microstate-dynamics family to K and to the classifier (tier S5)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results_nomuscle" / "microstate_2x2" / "microstate_2x2.csv"
OUT = ROOT / "results_nomuscle" / "figures_manuscript" / "FigS9_microstate_sensitivity_rev1.png"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
C_REST, C_WALK, C_SPEC, C_CHANCE = "#3b4cc0", "#d85a30", "#2a2a2a", "#999999"

d = pd.read_csv(CSV)
et, lg = d[d.model == "et"], d[d.model == "logreg"]
ks = sorted(et.K.unique())


def v(df_, k, c):
    return df_.loc[(df_.feature_family == "microstate") & (df_.K == k) & (df_.condition == c),
                   "macro_auc"].iloc[0]


spec = {c: et.loc[(et.feature_family == "spectral") & (et.K == 4) & (et.condition == c),
                  "macro_auc"].iloc[0] for c in ("rest", "walk")}

fig, ax = plt.subplots(figsize=(4.8, 3.5))
styles = [(et, "-", "o", "ExtraTrees"), (lg, "--", "s", "Logistic regression")]
for df_, ls, mk, name in styles:
    ax.plot(ks, [v(df_, k, "rest") for k in ks], ls, color=C_REST, marker=mk, ms=5, lw=1.6,
            label=f"{name}, rest")
    ax.plot(ks, [v(df_, k, "walk") for k in ks], ls, color=C_WALK, marker=mk, ms=5, lw=1.6,
            label=f"{name}, walk")
xr = ks[-1] + 0.12   # the reference lines end here; the space on the right is left for text
for c, col in (("rest", C_REST), ("walk", C_WALK)):
    ax.hlines(spec[c], ks[0] - 0.15, xr, ls=":", lw=1.0, color=col)
ax.text(xr + 0.1, spec["walk"], f"S120, walk {spec['walk']:.3f}", color=C_WALK,
        fontsize=8, va="center")
ax.text(xr + 0.1, spec["rest"], f"S120, rest {spec['rest']:.3f}", color=C_REST,
        fontsize=8, va="center")
ax.hlines(0.5, ks[0] - 0.15, xr, ls="--", lw=0.9, color=C_CHANCE)
ax.text(xr + 0.1, 0.5, "chance", color=C_CHANCE, fontsize=8, va="center")
ax.set_xticks(ks)
ax.set_xlabel("Number of microstates K")
ax.set_ylabel("Macro-AUC (microstate dynamics)")
ax.set_xlim(ks[0] - 0.15, ks[-1] + 1.25)
ax.set_ylim(0.40, 0.82)
ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.0),
          handlelength=1.8, columnspacing=1.2)
fig.tight_layout()
fig.savefig(OUT, dpi=600, facecolor="white")
print("saved:", OUT)
