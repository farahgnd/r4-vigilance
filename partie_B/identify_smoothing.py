"""Quel lissage SEED-VIG a-t-il appliqué à ses DE (de_LDS, de_movingAve) ?

Idée : on part de notre DE recalculée SANS lissage (raw_de.py), on lui applique des lissages connus
(moyenne glissante centrée ou causale, largeurs W = 1 à 15 fenêtres), et on regarde lequel ressemble
le plus à la version fournie. Ressemblance = corrélation de Pearson entre les deux séries temporelles
(885 fenêtres), moyennée sur les 17 électrodes, les 25 bandes de 2 Hz et les 23 expériences.

- centré : fenêtre t-(W-1)/2 ... t+(W-1)/2  -> utilise le FUTUR (non causal)
- causal : fenêtre t-(W-1) ... t           -> passé seulement

Sorties : results/smoothing_identification.csv (une ligne par variante) et le meilleur choix affiché.
"""
import os

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.ndimage import uniform_filter1d

from raw_de import compute as raw_de
from reproduce_zheng2017 import DATA, OUT, list_experiments

WIDTHS = range(1, 16, 2)          # largeurs impaires, pour que le lissage centré soit symétrique


def smooth(a, w, kind):
    """a : (17, 885, 25). Moyenne glissante de largeur w le long du temps (axe 1)."""
    if w == 1:
        return a
    origin = (w - 1) // 2 if kind == "causal" else 0     # décale la fenêtre pour ne garder que le passé
    return uniform_filter1d(a, w, axis=1, mode="nearest", origin=origin)


def mean_corr(a, b):
    """Corrélation moyenne entre a et b, série par série (électrode × bande), le long du temps."""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    r = (a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
    return float(np.nanmean(r))


def main():
    rows = []
    for exp in list_experiments():
        raw, _ = raw_de(exp)                                                   # (17, 885, 25), non lissée
        ref = sio.loadmat(os.path.join(DATA, "EEG_Feature_2Hz", exp))
        for target in ("de_LDS", "de_movingAve"):
            given = ref[target].astype(float)                                  # (17, 885, 25), lissée par SEED-VIG
            for kind in ("centré", "causal"):
                for w in WIDTHS:
                    rows.append(dict(exp=exp, cible=target, lissage=kind, W=w,
                                     r=mean_corr(smooth(raw, w, kind), given)))
    df = pd.DataFrame(rows)
    summ = df.groupby(["cible", "lissage", "W"])["r"].agg(["mean", "std"]).round(4).reset_index()
    os.makedirs(OUT, exist_ok=True)
    summ.to_csv(os.path.join(OUT, "smoothing_identification.csv"), index=False)

    pd.set_option("display.width", 160)
    print(summ.pivot_table(index="W", columns=["cible", "lissage"], values="mean").to_string())
    print()
    for target in ("de_LDS", "de_movingAve"):
        s = summ[summ.cible == target]
        best = s.loc[s["mean"].idxmax()]
        other = s[s.lissage != best.lissage]["mean"].max()
        print(f"{target:13s} -> meilleur : lissage {best.lissage}, W = {int(best.W)} fenêtres "
              f"({int(best.W) * 8} s), r = {best['mean']:.3f}  (meilleur {'causal' if best.lissage == 'centré' else 'centré'} : r = {other:.3f})")


if __name__ == "__main__":
    main()
