"""Figure équivalente à la Figure 10 de Zheng & Lu (2017) à partir de results/per_experiment_<tag>.csv.

Barres = moyenne sur les 23 expériences (SVR nested, CCRF, CCNF), barres d'erreur = écart-type.
Traits noirs = valeurs publiées (texte p. 11 : montage frontal ; Table 2/3 pour EOG et EEG postérieur, SVR).
Usage : python plot_figure10.py [tag]   (tag par défaut : de_LDS)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
tag = sys.argv[1] if len(sys.argv) > 1 else "de_LDS"
df = pd.read_csv(os.path.join(HERE, "results", f"per_experiment_{tag}.csv"))

GROUPS = [("EOG ICA-MINUS", "EOG"), ("EEG Posterior 2Hz", "EEG\npostérieur"),
          ("Fusion EOG+Posterior", "EOG +\npostérieur"), ("Fusion EOG+Temporal", "EOG +\ntemporal"),
          ("Fusion EOG+Forehead", "EOG +\nfrontal")]
METHODS = [("SVR", "#257de0"), ("CCRF", "#f47230"), ("CCNF", "#00b894")]
PAPER = {("EOG ICA-MINUS", "SVR"): (0.7773, 0.1188), ("EEG Posterior 2Hz", "SVR"): (0.7001, 0.1327),
         ("Fusion EOG+Forehead", "SVR"): (0.83, 0.10), ("Fusion EOG+Forehead", "CCRF"): (0.84, 0.10),
         ("Fusion EOG+Forehead", "CCNF"): (0.85, 0.09)}

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333", "xtick.color": "#333",
                     "ytick.color": "#333"})
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
w = 0.26
for ax, metric, ylim in ((axes[0], "COR", (0.4, 1.0)), (axes[1], "RMSE", (0.04, 0.18))):
    for gi, (cfg, _) in enumerate(GROUPS):
        for mi, (meth, col) in enumerate(METHODS):
            v = df[(df.config == cfg) & (df.method == meth)][metric]
            if v.empty:
                continue
            x = gi + (mi - 1) * w
            ax.bar(x, v.mean(), w - 0.03, color=col, yerr=v.std(), capsize=2,
                   error_kw=dict(elinewidth=1, ecolor="#666"), label=meth if gi == 0 else None)
            if (cfg, meth) in PAPER:
                p = PAPER[(cfg, meth)][0 if metric == "COR" else 1]
                ax.plot([x - w / 2 + 0.02, x + w / 2 - 0.02], [p, p], color="black", lw=2.2,
                        label="Article" if (gi, mi) == (0, 0) else None, solid_capstyle="butt")
    ax.set_xticks(range(len(GROUPS)), [g[1] for g in GROUPS])
    ax.set_ylim(*ylim)
    ax.set_ylabel(metric + (" (↑ mieux)" if metric == "COR" else " (↓ mieux)"))
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    ax.axvline(1.5, color="#bbb", lw=0.8, ls=":")
    ax.text(0.5, ylim[1], "Modalité seule", ha="center", va="top", color="#666", fontsize=9)
    ax.text(3.0, ylim[1], "Fusion", ha="center", va="top", color="#666", fontsize=9)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.93), fontsize=9)
fig.suptitle("Reproduction de la Figure 10 (Zheng & Lu 2017) — moyenne ± écart-type sur 23 expériences",
             fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.88))
out = os.path.join(HERE, "results", f"figure10_{tag}.png")
fig.savefig(out, dpi=150)
print(out)
