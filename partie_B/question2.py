"""Question 2 de la fiche R4.

(a) Apport de l'EEG face à la baseline EOG seule
    - contrôle « EEG décalé » : EEG décalé circulairement de 442 échantillons (même autocorrélation,
      même dimension, mais plus aligné dans le temps avec le PERCLOS). Si la fusion bat ce contrôle,
      le gain vient du contenu de l'EEG et pas seulement de dimensions supplémentaires.
(b) Fuite d'information entre plis
    - lissage des caractéristiques EEG : LDS fourni (non causal), MA fourni (causal), DE brute recalculée,
      brute + lissage centré sur toute la session, brute + lissage centré DANS chaque session, brute + causal
    - découpe : 5 sessions contiguës (article), avec purge de g échantillons de part et d'autre du pli test
      g in {0, 10, 25, 50}, et 5 plis ALÉATOIRES (échantillons mélangés) pour comparaison.

Modèle : SVR RBF, (C, gamma) réglés à l'intérieur de l'entraînement (grille réduite 3x3), standardisation
apprise sur l'entraînement. COR et RMSE sur la concaténation des 5 plis, puis moyenne sur 23 expériences.
"""
import itertools
import os
import time

import numpy as np
import pandas as pd
import scipy.io as sio
from joblib import Parallel, delayed
from scipy import stats
from scipy.ndimage import uniform_filter1d

from raw_de import compute as raw_de
from reproduce_zheng2017 import DATA, OUT, POSTERIOR, list_experiments, metrics, svr_fit_predict

GRID = list(itertools.product([1.0, 8.0, 64.0], [2.0 ** -5, 2.0 ** -3, 2.0 ** -1]))
W = 9            # largeur du lissage simulé (≈ celle estimée pour de_LDS)
PURGES = [0, 10, 25, 50]
SHIFT = 442


def eeg_matrix(a):           # (ch, 885, bands) -> (885, ch*bands)
    return a.transpose(1, 0, 2).reshape(a.shape[1], -1)


def eeg_variants(exp):
    ref = sio.loadmat(os.path.join(DATA, "EEG_Feature_2Hz", exp))
    raw, _ = raw_de(exp)
    raw = raw[POSTERIOR]
    folds = np.array_split(np.arange(raw.shape[1]), 5)
    within = np.concatenate([uniform_filter1d(raw[:, f], W, axis=1, mode="nearest") for f in folds], axis=1)
    v = {
        "LDS fourni (non causal)": ref["de_LDS"][POSTERIOR],
        "MA fourni (causal)": ref["de_movingAve"][POSTERIOR],
        "Brut (sans lissage)": raw,
        "Brut + centré, toute la session": uniform_filter1d(raw, W, axis=1, mode="nearest"),
        "Brut + centré, par session": within,
        "Brut + causal": uniform_filter1d(raw, W, axis=1, mode="nearest", origin=(W - 1) // 2),
    }
    return {k: eeg_matrix(a) for k, a in v.items()}


def splits(n, scheme, purge=0, seed=0):
    idx = np.arange(n)
    if scheme == "random":
        perm = np.random.default_rng(seed).permutation(n)
        return [(np.setdiff1d(idx, t), np.sort(t)) for t in np.array_split(perm, 5)]
    out = []
    for t in np.array_split(idx, 5):
        lo, hi = t[0] - purge, t[-1] + purge
        out.append((idx[(idx < lo) | (idx > hi)], t))
    return out


def nested_svr(X, y, sp, scheme):
    pred = np.zeros(len(y))
    for tr, te in sp:
        groups = (np.array_split(tr, 4) if scheme != "random"
                  else np.array_split(np.random.default_rng(1).permutation(tr), 4))
        best, best_m = None, np.inf
        for C, g in GRID:
            m = 0.0
            for i, gi in enumerate(groups):
                itr = np.concatenate([h for j, h in enumerate(groups) if j != i])
                m += np.mean((y[gi] - svr_fit_predict(X[itr], y[itr], X[gi], C, g)) ** 2)
            if m < best_m:
                best_m, best = m, (C, g)
        pred[te] = svr_fit_predict(X[tr], y[tr], X[te], *best)
    return pred


def run(exp):
    y = sio.loadmat(os.path.join(DATA, "perclos_labels", exp))["perclos"].ravel().astype(float)
    eog = sio.loadmat(os.path.join(DATA, "EOG_Feature", exp))["features_table_icav_minh"].astype(float)
    eegs = eeg_variants(exp)
    n = len(y)
    rows = []

    def add(feat, model, scheme, purge, X):
        p = nested_svr(X, y, splits(n, scheme, purge), scheme)
        c, r = metrics(y, p)
        rows.append(dict(exp=exp, features=feat, model=model, scheme=scheme, purge=purge, COR=c, RMSE=r))

    for scheme, purge in [("contigu", g) for g in PURGES] + [("random", 0)]:
        add("-", "EOG seul", scheme, purge, eog)
        for feat, E in eegs.items():
            add(feat, "EEG seul", scheme, purge, E)
            add(feat, "Fusion EOG+EEG", scheme, purge, np.hstack([eog, E]))
    # contrôle (a) : EEG décalé dans le temps
    for feat in ("LDS fourni (non causal)", "Brut + causal"):
        add(feat, "Fusion EOG+EEG décalé", "contigu", 0, np.hstack([eog, np.roll(eegs[feat], SHIFT, axis=0)]))
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    res = Parallel(n_jobs=-1, verbose=5)(delayed(run)(e) for e in list_experiments())
    print(f"Terminé en {time.time() - t0:.0f} s")
    df = pd.DataFrame([r for rows in res for r in rows])
    df.to_csv(os.path.join(OUT, "q2_per_experiment.csv"), index=False)

    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
    summ = df.groupby(["model", "features", "scheme", "purge"])[["COR", "RMSE"]].agg(["mean", "std"]).round(4)
    summ.to_csv(os.path.join(OUT, "q2_summary.csv"))
    print(summ.to_string())

    # tests appariés
    key = ["exp"]
    def get(model, feat, scheme="contigu", purge=0):
        d = df[(df.model == model) & (df.features == feat) & (df.scheme == scheme) & (df.purge == purge)]
        return d.set_index("exp")[["COR", "RMSE"]].sort_index()
    tests = []
    def test(name, A, B):
        for m in ("COR", "RMSE"):
            dlt = A[m] - B[m]
            tests.append(dict(comparaison=name, metric=m, diff_moy=dlt.mean(),
                              A_meilleur=int((dlt > 0).sum() if m == "COR" else (dlt < 0).sum()),
                              p_wilcoxon=stats.wilcoxon(A[m], B[m]).pvalue))
    eog0 = get("EOG seul", "-")
    for feat in ("LDS fourni (non causal)", "Brut + causal", "Brut (sans lissage)"):
        test(f"Fusion[{feat}] vs EOG seul", get("Fusion EOG+EEG", feat), eog0)
    for feat in ("LDS fourni (non causal)", "Brut + causal"):
        test(f"Fusion[{feat}] vs Fusion EEG décalé", get("Fusion EOG+EEG", feat), get("Fusion EOG+EEG décalé", feat))
    for model in ("EEG seul", "Fusion EOG+EEG"):
        test(f"{model}: centré session entière vs par session",
             get(model, "Brut + centré, toute la session"), get(model, "Brut + centré, par session"))
        test(f"{model}: LDS fourni vs brut causal", get(model, "LDS fourni (non causal)"), get(model, "Brut + causal"))
        test(f"{model}: LDS purge 0 vs purge 50", get(model, "LDS fourni (non causal)"),
             get(model, "LDS fourni (non causal)", purge=50))
        test(f"{model}: LDS plis aléatoires vs contigus", get(model, "LDS fourni (non causal)", "random"),
             get(model, "LDS fourni (non causal)"))
    test("EOG: purge 0 vs purge 50", eog0, get("EOG seul", "-", purge=50))
    test("EOG: plis aléatoires vs contigus", get("EOG seul", "-", "random"), eog0)
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(OUT, "q2_tests.csv"), index=False)
    print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
