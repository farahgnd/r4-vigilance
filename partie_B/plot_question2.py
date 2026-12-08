"""Figure question 2 : effet de la purge aux frontières des plis et des plis aléatoires (SVR)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "results", "q2_per_experiment.csv"))
SHORT = {"EOG seul": "EOG", "EEG postérieur (LDS fourni)": "EEG\nLDS",
         "EEG postérieur (DE brute, sans lissage)": "EEG\nbrut", "Fusion EOG + EEG (LDS)": "Fusion"}
SERIES = [("EOG seul", "-", "EOG seul", "#257de0", "-"),
          ("EEG seul", "LDS fourni (non causal)", "EEG postérieur (LDS fourni)", "#f47230", "-"),
          ("EEG seul", "Brut (sans lissage)", "EEG postérieur (DE brute, sans lissage)", "#f47230", "--"),
          ("Fusion EOG+EEG", "LDS fourni (non causal)", "Fusion EOG + EEG (LDS)", "#00b894", "-")]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9c9c9c"})
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [3, 1.3]})
for model, feat, label, col, ls in SERIES:
    d = df[(df.model == model) & (df.features == feat)]
    c = d[d.scheme == "contigu"].groupby("purge").COR.mean()
    axes[0].plot(c.index, c.values, ls, color=col, lw=2, marker="o", ms=8, label=label)
    r = d[d.scheme == "random"].COR.mean()
    axes[1].bar(SHORT[label], r, color=col, hatch="//" if ls == "--" else None,
                edgecolor="white", width=0.7)
    axes[1].bar(SHORT[label], c.loc[0], color="none", edgecolor="#333", lw=1.2, width=0.7)
axes[0].set_xticks([0, 10, 25, 50], ["0\n(article)", "10\n(80 s)", "25\n(200 s)", "50\n(400 s)"])
axes[0].set_xlabel("Purge : échantillons retirés de l'entraînement de chaque côté du pli test")
axes[0].set_ylabel("COR moyenne (23 expériences)")
axes[0].set_title("Plis contigus : la performance baisse quand on s'éloigne du test", fontsize=10)
axes[0].legend(frameon=False, fontsize=9, loc="lower left")
axes[1].set_ylim(0, 1.05)
axes[1].set_title("Plis aléatoires (barres pleines)\nvs contigus (contour)", fontsize=10)
axes[1].tick_params(axis="x", labelsize=9)
for ax in axes:
    ax.yaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
fig.tight_layout()
out = os.path.join(HERE, "results", "figure_question2.png")
fig.savefig(out, dpi=150)
print(out)
