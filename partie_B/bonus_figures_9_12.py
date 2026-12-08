"""Bonus : reproduction des Figures 9 et 12 de Zheng & Lu (2017).

Figure 9  — motifs neuronaux : DE (5 bandes, de_LDS, 17 canaux) des états somnolents (PERCLOS > 0,7)
            moins éveillés (PERCLOS < 0,35). Chaque caractéristique est centrée-réduite dans chaque expérience,
            la différence est calculée par expérience puis moyennée ; test t à un échantillon sur les expériences,
            correction de Benjamini-Hochberg (FDR 5 %).
            Affirmation de l'article : thêta et alpha augmentent (pariétal), gamma diminue (temporal).
Figure 12 — matrices de confusion 3 classes (éveillé / fatigué / somnolent, seuils 0,35 et 0,7) des prédictions
            SVR de l'étape 1 : EOG frontal vs EEG postérieur. Matrice normalisée par ligne pour chaque expérience,
            puis moyenne sur les expériences.
            Affirmation : EOG reconnaît mieux éveillé/somnolent (77 %/76 % vs 65 %/72 %), EEG mieux fatigué (88 % vs 84 %).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io as sio
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

from reproduce_zheng2017 import DATA, OUT, list_experiments

CHANNELS = ["FT7", "FT8", "T7", "T8", "TP7", "TP8", "CP1", "CP2", "P1", "PZ", "P2",
            "PO3", "POZ", "PO4", "O1", "OZ", "O2"]
BANDS = ["delta", "thêta", "alpha", "bêta", "gamma"]
T_AWAKE, T_DROWSY = 0.35, 0.7
CLASSES = ["éveillé", "fatigué", "somnolent"]
DIVERGING = LinearSegmentedColormap.from_list("bleu_gris_rouge", ["#1757ac", "#efefef", "#c62f30"])


def positions():
    pos = {}
    with open(os.path.join(DATA, "channel_62_pos.locs")) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 4:
                th, r = np.deg2rad(float(parts[1])), float(parts[2])
                pos[parts[3].upper()] = (r * np.sin(th), r * np.cos(th))
    return np.array([pos[c] for c in CHANNELS])


def fdr(p):
    p = np.asarray(p).ravel()
    o = np.argsort(p)
    q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q); out[o] = np.minimum(q, 1)
    return out


def figure9():
    diffs = []
    for exp in list_experiments():
        de = sio.loadmat(os.path.join(DATA, "EEG_Feature_5Bands", exp))["de_LDS"]          # (17,885,5)
        y = sio.loadmat(os.path.join(DATA, "perclos_labels", exp))["perclos"].ravel()
        z = (de - de.mean(1, keepdims=True)) / (de.std(1, keepdims=True) + 1e-12)
        a, d = y < T_AWAKE, y > T_DROWSY
        if a.sum() >= 20 and d.sum() >= 20:
            diffs.append(z[:, d].mean(1) - z[:, a].mean(1))                                 # (17,5)
    diffs = np.array(diffs)
    mean = diffs.mean(0)
    t, p = stats.ttest_1samp(diffs, 0, axis=0)
    q = fdr(p).reshape(p.shape)
    pd.DataFrame(mean, index=CHANNELS, columns=BANDS).round(3).to_csv(os.path.join(OUT, "bonus_fig9_diff.csv"))
    pd.DataFrame(q, index=CHANNELS, columns=BANDS).round(4).to_csv(os.path.join(OUT, "bonus_fig9_qvalues.csv"))

    xy = positions()
    vmax = np.abs(mean).max()
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.8))
    for b, ax in enumerate(axes):
        ax.add_patch(plt.Circle((0, 0), 0.55, fill=False, color="#9c9c9c", lw=1.2))
        ax.plot([-0.06, 0, 0.06], [0.545, 0.62, 0.545], color="#9c9c9c", lw=1.2)      # nez
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=mean[:, b], cmap=DIVERGING, vmin=-vmax, vmax=vmax, s=260,
                        edgecolors="white", linewidths=2)
        sig = q[:, b] < 0.05
        ax.scatter(xy[sig, 0], xy[sig, 1], marker="*", s=70, c="black")
        ax.set_title(f"{BANDS[b]}  ({int(sig.sum())}/17 ★)", fontsize=11)
        ax.set_xlim(-0.65, 0.65); ax.set_ylim(-0.65, 0.68); ax.set_aspect("equal"); ax.axis("off")
    cb = fig.colorbar(sc, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label("somnolent − éveillé\n(DE centrée-réduite)")
    fig.suptitle(f"Reproduction de la Figure 9 — {len(diffs)} expériences ayant ≥ 20 fenêtres éveillées et "
                 f"somnolentes ; ★ = FDR < 5 %   (vue de dessus, nez en haut)", fontsize=10)
    fig.savefig(os.path.join(OUT, "figure9_reproduite.png"), dpi=150, bbox_inches="tight")
    return mean, q, len(diffs)


def classes(v):
    return np.digitize(v, [T_AWAKE, T_DROWSY])      # 0 éveillé, 1 fatigué, 2 somnolent


def figure12():
    P = np.load(os.path.join(OUT, "predictions_de_LDS.npz"))
    mats = {}
    for name, key in (("EOG frontal", "EOG ICA-MINUS|SVR"), ("EEG postérieur", "EEG Posterior 2Hz|SVR")):
        per = []
        for exp in list_experiments():
            yt, yp = classes(P[f"{exp}|y|"]), classes(P[f"{exp}|{key}"])
            m = np.full((3, 3), np.nan)
            for i in range(3):
                if (yt == i).sum() >= 10:
                    m[i] = [(yp[yt == i] == j).mean() for j in range(3)]
            per.append(m)
        mats[name] = np.nanmean(per, axis=0)
    paper = {"EOG frontal": [0.77, 0.84, 0.76], "EEG postérieur": [0.65, 0.88, 0.72]}

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    blues = LinearSegmentedColormap.from_list("bleu", ["#f4f8fd", "#1757ac"])
    for ax, (name, m) in zip(axes, mats.items()):
        ax.imshow(m, cmap=blues, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                txt = f"{m[i, j]:.2f}" + (f"\n(article {paper[name][i]:.2f})" if i == j else "")
                ax.text(j, i, txt, ha="center", va="center", fontsize=9,
                        color="white" if m[i, j] > 0.55 else "#222")
        ax.set_xticks(range(3), CLASSES); ax.set_yticks(range(3), CLASSES)
        ax.set_xlabel("classe prédite"); ax.set_ylabel("classe réelle (PERCLOS)")
        ax.set_title(name, fontsize=11)
    fig.suptitle("Reproduction de la Figure 12 — matrices de confusion moyennes (SVR, 23 expériences)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figure12_reproduite.png"), dpi=150)
    rows = [dict(modalite=n, classe=CLASSES[i], reproduction=round(float(m[i, i]), 3), article=paper[n][i])
            for n, m in mats.items() for i in range(3)]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "bonus_fig12_diagonales.csv"), index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    mean, q, n = figure9()
    print(f"Figure 9 ({n} expériences) — différence moyenne somnolent − éveillé :")
    print(pd.DataFrame(mean, index=CHANNELS, columns=BANDS).round(2).to_string())
    print("Électrodes FDR<5 % par bande :", dict(zip(BANDS, (q < 0.05).sum(0))))
    print("\nFigure 12 — diagonales :")
    print(figure12().to_string(index=False))
