"""Extension 3 (fiche R4) : validation PAR SUJET avec réglage interne groupé.

- 23 expériences, 21 sujets (les sujets 4 et 5 ont deux expériences : regroupées par sujet).
- Boucle externe : leave-one-subject-out (21 plis). Le sujet testé n'est jamais vu à l'entraînement.
- Boucle interne : GroupKFold (3 groupes de sujets) sur les sujets d'entraînement pour choisir (C, gamma).
- Entraînement sous-échantillonné d'un facteur 3 (autocorrélation ~0,97 entre fenêtres voisines : on perd
  très peu d'information et on divise le temps de calcul).
- Deux normalisations des caractéristiques :
    "globale"        : StandardScaler appris sur les sujets d'entraînement (comme l'étape 1)
    "par expérience" : z-score de chaque caractéristique dans chaque expérience (sans étiquettes ;
                       utilise les statistiques de toute la séance du sujet testé -> transductif)
- Baseline triviale : prédire la moyenne du PERCLOS des sujets d'entraînement (RMSE de référence).
COR et RMSE par expérience testée, puis moyenne sur les 23 expériences (comme l'article).
"""
import itertools
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.model_selection import GroupKFold

from reproduce_zheng2017 import OUT, list_experiments, load_features, metrics, svr_fit_predict

CONFIGS = {
    "EOG": ["EOG ICA-MINUS"],
    "EEG postérieur": ["EEG Posterior 2Hz"],
    "EEG frontal": ["EEG Forehead 2Hz"],
    "Fusion EOG+postérieur": ["EOG ICA-MINUS", "EEG Posterior 2Hz"],
    "Fusion EOG+frontal": ["EOG ICA-MINUS", "EEG Forehead 2Hz"],
}
STEP1_NAME = {"EOG": "EOG ICA-MINUS", "EEG postérieur": "EEG Posterior 2Hz", "EEG frontal": "EEG Forehead 2Hz",
              "Fusion EOG+postérieur": "Fusion EOG+Posterior", "Fusion EOG+frontal": "Fusion EOG+Forehead"}
GRID = list(itertools.product([0.5, 4.0, 32.0], [2.0 ** -5, 2.0 ** -3, 2.0 ** -1]))
SUB = 3
INNER = 3
CACHE = os.path.join(OUT, "ext3_cache")


def load_all():
    exps = list_experiments()
    data = {}
    for e in exps:
        f, y = load_features(e)
        data[e] = ({c: np.hstack([f[b] for b in bl]).astype(float) for c, bl in CONFIGS.items()}, y)
    return exps, data


def zscore(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-12)


def one_fold(test_subj, cfg, norm, exps, data):
    path = os.path.join(CACHE, f"{cfg}_{norm}_{test_subj}.json".replace(" ", "_"))
    if os.path.exists(path):
        return pd.read_json(path).to_dict("records")
    rows = _one_fold(test_subj, cfg, norm, exps, data)
    os.makedirs(CACHE, exist_ok=True)
    pd.DataFrame(rows).to_json(path)
    return rows


def _one_fold(test_subj, cfg, norm, exps, data):
    subj = {e: e.split("_")[0] for e in exps}
    get = lambda e: zscore(data[e][0][cfg]) if norm == "par expérience" else data[e][0][cfg]
    train_e = [e for e in exps if subj[e] != test_subj]
    test_e = [e for e in exps if subj[e] == test_subj]
    Xtr = np.vstack([get(e)[::SUB] for e in train_e])
    ytr = np.concatenate([data[e][1][::SUB] for e in train_e])
    gtr = np.concatenate([[subj[e]] * len(data[e][1][::SUB]) for e in train_e])

    best, best_m = None, np.inf
    for C, g in GRID:
        m = 0.0
        for itr, iva in GroupKFold(n_splits=INNER).split(Xtr, ytr, gtr):
            m += np.mean((ytr[iva] - svr_fit_predict(Xtr[itr], ytr[itr], Xtr[iva], C, g)) ** 2)
        if m < best_m:
            best_m, best = m, (C, g)
    rows = []
    for e in test_e:
        y = data[e][1]
        p = svr_fit_predict(Xtr, ytr, get(e), *best)
        c, r = metrics(y, p)
        rows.append(dict(exp=e, subject=test_subj, config=cfg, norm=norm, COR=c, RMSE=r,
                         RMSE_moyenne=float(np.sqrt(np.mean((y - ytr.mean()) ** 2))), C=best[0], gamma=best[1]))
    return rows


def main():
    exps, data = load_all()
    subjects = sorted({e.split("_")[0] for e in exps}, key=int)
    tasks = [(s, c, n) for c in CONFIGS for n in ("globale", "par expérience") for s in subjects]
    t0 = time.time()
    res = Parallel(n_jobs=-1, verbose=10)(delayed(one_fold)(s, c, n, exps, data) for s, c, n in tasks)
    print(f"Terminé en {time.time() - t0:.0f} s")
    df = pd.DataFrame([r for rows in res for r in rows])
    df.to_csv(os.path.join(OUT, "ext3_loso_per_experiment.csv"), index=False)

    # comparaison avec l'intra-séance (étape 1, SVR nested, mêmes expériences)
    intra = pd.read_csv(os.path.join(OUT, "per_experiment_de_LDS.csv"))
    intra = intra[intra.method == "SVR"]
    summ, tests = [], []
    for cfg in CONFIGS:
        a = intra[intra.config == STEP1_NAME[cfg]].set_index("exp").sort_index()
        summ.append(dict(config=cfg, protocole="intra-séance (étape 1)", COR=a.COR.mean(), COR_std=a.COR.std(),
                         RMSE=a.RMSE.mean(), RMSE_std=a.RMSE.std()))
        for norm in ("globale", "par expérience"):
            b = df[(df.config == cfg) & (df.norm == norm)].set_index("exp").sort_index()
            summ.append(dict(config=cfg, protocole=f"par sujet, norm. {norm}", COR=b.COR.mean(), COR_std=b.COR.std(),
                             RMSE=b.RMSE.mean(), RMSE_std=b.RMSE.std(), RMSE_baseline_moyenne=b.RMSE_moyenne.mean()))
            for m in ("COR", "RMSE"):
                tests.append(dict(config=cfg, comparaison=f"par sujet ({norm}) - intra-séance", metric=m,
                                  diff=(b[m] - a[m]).mean(), p_wilcoxon=stats.wilcoxon(b[m], a[m]).pvalue))
    for norm in ("globale", "par expérience"):
        d = df[df.norm == norm].pivot(index="exp", columns="config", values=["COR", "RMSE"])
        for A, B in [("Fusion EOG+frontal", "EOG"), ("Fusion EOG+postérieur", "EOG"), ("EOG", "EEG postérieur"),
                     ("EOG", "EEG frontal")]:
            for m in ("COR", "RMSE"):
                dl = d[m][A] - d[m][B]
                tests.append(dict(config=f"{A} vs {B}", comparaison=f"par sujet ({norm})", metric=m, diff=dl.mean(),
                                  A_meilleur=int((dl > 0).sum() if m == "COR" else (dl < 0).sum()),
                                  p_wilcoxon=stats.wilcoxon(d[m][A], d[m][B]).pvalue))
    summ, tests = pd.DataFrame(summ), pd.DataFrame(tests)
    summ.to_csv(os.path.join(OUT, "ext3_summary.csv"), index=False)
    tests.to_csv(os.path.join(OUT, "ext3_tests.csv"), index=False)
    pd.set_option("display.width", 220)
    print(summ.round(4).to_string(index=False))
    print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
