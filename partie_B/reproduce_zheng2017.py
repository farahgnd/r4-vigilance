"""Reproduction de Zheng & Lu (2017), J. Neural Eng. 14(2) 026017, sur SEED-VIG.

Résultats visés :
  - Table 2  : SVR sur EOG frontal, 3 méthodes de séparation (ICA-MINUS, ICA, MINUS)
  - Table 3  : SVR sur EEG postérieur / temporal / frontal, DE 2 Hz et DE 5 bandes
  - Figure 10: EOG seul, EEG postérieur seul, fusions EOG + EEG {postérieur, temporal, frontal},
               chacun avec SVR, CCRF, CCNF (montage frontal : 0,83/0,10 ; 0,84/0,10 ; 0,85/0,09)

Protocole (article §2.4) : par expérience, 885 échantillons de 8 s découpés en 5 sessions contiguës,
validation croisée à 5 plis ; COR et RMSE calculés sur la concaténation des 5 sessions prédites,
puis moyennés sur les 23 expériences.

Réglage des hyperparamètres SVR (C, gamma par grille), deux variantes rapportées :
  - "nested"  : grille choisie à l'intérieur des 4 sessions d'entraînement (leave-one-session-out) -> honnête
  - "oracle"  : grille choisie a posteriori par expérience sur la performance de test -> optimiste
L'article dit seulement "tuned with grid search" ; l'écart entre les deux encadre le résultat publié.

Usage : python reproduce_zheng2017.py [--quick] [--no-crf]
"""
import argparse
import glob
import itertools
import json
import os
import time

import numpy as np
import pandas as pd
import scipy.io as sio
from joblib import Parallel, delayed
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from crf_models import CCNF, CCRF

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("SEED_VIG_DIR", os.path.join(HERE, "..", "SEED-VIG"))   # dossier des données, modifiable
OUT = os.path.join(HERE, "results")

N_FOLDS = 5
TEMPORAL = slice(0, 6)    # FT7 FT8 T7 T8 TP7 TP8 (vérifié dans Raw_Data/*.mat 'chn')
POSTERIOR = slice(6, 17)  # CP1 CP2 P1 PZ P2 PO3 POZ PO4 O1 OZ O2 (CPZ absent du jeu public)

SVR_GRID = list(itertools.product([2.0 ** k for k in (-3, -1, 1, 3, 5, 7)],   # C
                                  [2.0 ** k for k in (-5, -3, -1, 1)]))       # gamma * n_features
SVR_EPS = 0.01
CCRF_GRID = list(itertools.product([1.0, 10.0, 100.0], [1e-3, 1e-2, 1e-1, 1.0]))           # 10^[0,1,2] x 10^[-3..0]
CCNF_GRID = list(itertools.product([10, 20, 30], [1.0, 10.0, 100.0], [1e-3, 1e-2, 1e-1, 1.0]))

# Résultats publiés (moyenne COR, RMSE) pour comparaison
PAPER = {
    "EOG ICA-MINUS": (0.7773, 0.1188), "EOG ICA": (0.4774, 0.1582), "EOG MINUS": (0.7193, 0.1288),
    "EEG Posterior 2Hz": (0.7001, 0.1327), "EEG Posterior 5Bands": (0.6807, 0.1429),
    "EEG Temporal 2Hz": (0.6678, 0.1385), "EEG Temporal 5Bands": (0.6410, 0.1603),
    "EEG Forehead 2Hz": (0.6502, 0.1463), "EEG Forehead 5Bands": (0.5749, 0.1640),
    ("Fusion EOG+Forehead", "SVR"): (0.83, 0.10), ("Fusion EOG+Forehead", "CCRF"): (0.84, 0.10),
    ("Fusion EOG+Forehead", "CCNF"): (0.85, 0.09),
}


# --------------------------------------------------------------------------- données
def list_experiments():
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(DATA, "perclos_labels", "*.mat")))

#charger LDS ou moving average features pour EEG
def _eeg(folder, exp, sl, key):
    a = sio.loadmat(os.path.join(DATA, folder, exp))[key][sl]          # (ch, 885, bands)
    return a.transpose(1, 0, 2).reshape(a.shape[1], -1)


def load_features(exp, de_key="de_LDS"):
    eog = sio.loadmat(os.path.join(DATA, "EOG_Feature", exp))
    f = {
        "EOG ICA-MINUS": eog["features_table_icav_minh"],
        "EOG ICA": eog["features_table_ica"],
        "EOG MINUS": eog["features_table_minus"],
    }
    for band, folder in (("2Hz", "EEG_Feature_2Hz"), ("5Bands", "EEG_Feature_5Bands")):
        f[f"EEG Posterior {band}"] = _eeg(folder, exp, POSTERIOR, de_key)
        f[f"EEG Temporal {band}"] = _eeg(folder, exp, TEMPORAL, de_key)
        f[f"EEG Forehead {band}"] = _eeg(os.path.join("Forehead_EEG", folder), exp, slice(None), de_key)
    y = sio.loadmat(os.path.join(DATA, "perclos_labels", exp))["perclos"].ravel().astype(float)
    return f, y


def build_configs():
    """nom -> (blocs de caractéristiques concaténés, faire CCRF/CCNF ?)"""
    cfg = {k: ([k], False) for k in ("EOG ICA", "EOG MINUS")}
    cfg["EOG ICA-MINUS"] = (["EOG ICA-MINUS"], True)                        # = "EOG" de la Figure 10
    for area in ("Posterior", "Temporal", "Forehead"):
        for band in ("2Hz", "5Bands"):
            cfg[f"EEG {area} {band}"] = ([f"EEG {area} {band}"], area == "Posterior" and band == "2Hz")
        cfg[f"Fusion EOG+{area}"] = (["EOG ICA-MINUS", f"EEG {area} 2Hz"], True)  # fusion niveau caractéristiques
    return cfg


# --------------------------------------------------------------------------- évaluation
def metrics(y, p):
    return float(np.corrcoef(y, p)[0, 1]), float(np.sqrt(np.mean((y - p) ** 2)))


def svr_fit_predict(Xtr, ytr, Xte, C, g):
    sc = StandardScaler().fit(Xtr)
    m = SVR(kernel="rbf", C=C, gamma=g / Xtr.shape[1], epsilon=SVR_EPS)
    m.fit(sc.transform(Xtr), ytr)
    return m.predict(sc.transform(Xte))


def loso_predict(fit_predict, sessions, X, y):
    """Prédictions leave-one-session-out sur les sessions données (liste d'indices)."""
    out = {}
    for i, te in enumerate(sessions):
        tr = np.concatenate([s for j, s in enumerate(sessions) if j != i])
        out[i] = fit_predict(X[tr], y[tr], X[te])
    return out


def run_experiment(exp, configs, do_crf, de_key):
    feats, y = load_features(exp, de_key)
    folds = np.array_split(np.arange(len(y)), N_FOLDS)
    rows, preds = [], {}
    for name, (blocks, crf_ok) in configs.items():
        X = np.hstack([feats[b] for b in blocks]).astype(float)

        # -- SVR "oracle": CV externe pour chaque point de grille
        grid_pred = np.zeros((len(SVR_GRID), len(y)))
        for gi, (C, g) in enumerate(SVR_GRID):
            for k, te in enumerate(folds):
                tr = np.setdiff1d(np.arange(len(y)), te)
                grid_pred[gi, te] = svr_fit_predict(X[tr], y[tr], X[te], C, g)
        grid_scores = [metrics(y, p) for p in grid_pred]
        best = int(np.argmin([r for _, r in grid_scores]))
        rows.append(dict(exp=exp, config=name, method="SVR-oracle", COR=grid_scores[best][0],
                         RMSE=grid_scores[best][1], params=json.dumps(SVR_GRID[best])))

        # -- SVR "nested" (+ CCRF, CCNF) : tout réglage fait sur les 4 sessions d'entraînement
        p_svr = np.zeros(len(y)); p_ccrf = np.zeros(len(y)); p_ccnf = np.zeros(len(y))
        chosen = []
        for k, te in enumerate(folds):
            tr_sessions = [s for j, s in enumerate(folds) if j != k]
            tr = np.concatenate(tr_sessions)
            inner = []
            for C, g in SVR_GRID:
                oof = loso_predict(lambda a, b, c: svr_fit_predict(a, b, c, C, g), tr_sessions, X, y)
                inner.append((np.mean([np.mean((y[s] - oof[i]) ** 2) for i, s in enumerate(tr_sessions)]), oof))
            bi = int(np.argmin([m for m, _ in inner]))
            C, g = SVR_GRID[bi]
            chosen.append((C, g))
            p_svr[te] = svr_fit_predict(X[tr], y[tr], X[te], C, g)

            if do_crf and crf_ok:
                # CCRF entraîné sur les prédictions SVR hors-pli des sessions d'entraînement
                oof = inner[bi][1]
                blocks_tr = [(oof[i][:, None], y[s]) for i, s in enumerate(tr_sessions)]
                best_l, best_m = None, np.inf
                for la, lb in CCRF_GRID:
                    errs = []
                    for i in range(len(blocks_tr)):
                        m = CCRF(la, lb).fit([b for j, b in enumerate(blocks_tr) if j != i])
                        errs.append(np.mean((blocks_tr[i][1] - m.predict(blocks_tr[i][0])) ** 2))
                    if np.mean(errs) < best_m:
                        best_m, best_l = np.mean(errs), (la, lb)
                p_ccrf[te] = CCRF(*best_l).fit(blocks_tr).predict(p_svr[te][:, None])

                # CCNF entraîné directement sur les caractéristiques
                sc = StandardScaler().fit(X[tr])
                Z = sc.transform(X)
                best_h, best_m = None, np.inf
                for K1, la, lb in CCNF_GRID:
                    errs = []
                    for i, s in enumerate(tr_sessions):
                        trb = [(Z[t], y[t]) for j, t in enumerate(tr_sessions) if j != i]
                        m = CCNF(K1, la, lb).fit(trb)
                        errs.append(np.mean((y[s] - m.predict(Z[s])) ** 2))
                    if np.mean(errs) < best_m:
                        best_m, best_h = np.mean(errs), (K1, la, lb)
                p_ccnf[te] = CCNF(*best_h).fit([(Z[s], y[s]) for s in tr_sessions]).predict(Z[te])

        rows.append(dict(exp=exp, config=name, method="SVR", **dict(zip(("COR", "RMSE"), metrics(y, p_svr))),
                         params=json.dumps(chosen)))
        preds[(name, "SVR")] = p_svr
        if do_crf and crf_ok:
            for meth, p in (("CCRF", p_ccrf), ("CCNF", p_ccnf)):
                rows.append(dict(exp=exp, config=name, method=meth,
                                 **dict(zip(("COR", "RMSE"), metrics(y, p))), params=""))
                preds[(name, meth)] = p
    preds[("y", "")] = y
    return rows, {f"{a}|{b}": v for (a, b), v in preds.items()}


# --------------------------------------------------------------------------- rapport
def summarize(df):
    g = df.groupby(["config", "method"])[["COR", "RMSE"]].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g = g.reset_index()
    pub = []
    for _, r in g.iterrows():
        key = (r.config, r.method) if (r.config, r.method) in PAPER else (r.config if r.method.startswith("SVR") else None)
        pub.append(PAPER.get(key, (np.nan, np.nan)))
    g["COR_paper"], g["RMSE_paper"] = zip(*pub)
    return g


def paired_tests(df, method="SVR"):
    d = df[df.method == method].pivot(index="exp", columns="config", values=["COR", "RMSE"])
    pairs = [("EOG ICA-MINUS", "EEG Posterior 2Hz"), ("EOG ICA-MINUS", "EEG Forehead 2Hz"),
             ("Fusion EOG+Forehead", "EOG ICA-MINUS"), ("Fusion EOG+Posterior", "EOG ICA-MINUS"),
             ("Fusion EOG+Temporal", "EOG ICA-MINUS"), ("Fusion EOG+Forehead", "EEG Forehead 2Hz"),
             ("Fusion EOG+Posterior", "EEG Posterior 2Hz")]
    out = []
    for a, b in pairs:
        for m in ("COR", "RMSE"):
            x, z = d[m][a], d[m][b]
            out.append(dict(A=a, B=b, metric=m, mean_diff=float((x - z).mean()),
                            A_better=int(((x > z) if m == "COR" else (x < z)).sum()), n=len(x),
                            wilcoxon_p=float(stats.wilcoxon(x, z).pvalue),
                            anova_p=float(stats.f_oneway(x, z).pvalue)))   # test utilisé dans l'article
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="3 expériences seulement (test)")
    ap.add_argument("--no-crf", action="store_true", help="ne pas entraîner CCRF/CCNF")
    ap.add_argument("--de", default="de_LDS", choices=["de_LDS", "de_movingAve"])
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    exps = list_experiments()[: 3 if args.quick else None]
    configs = build_configs()
    tag = args.de + ("_quick" if args.quick else "")
    t0 = time.time()
    res = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_experiment)(e, configs, not args.no_crf, args.de) for e in exps)
    print(f"Terminé en {time.time() - t0:.0f} s")

    df = pd.DataFrame([r for rows, _ in res for r in rows])
    df.to_csv(os.path.join(OUT, f"per_experiment_{tag}.csv"), index=False)
    np.savez_compressed(os.path.join(OUT, f"predictions_{tag}.npz"),
                        **{f"{e}|{k}": v for e, (_, p) in zip(exps, res) for k, v in p.items()})
    summ = summarize(df)
    summ.to_csv(os.path.join(OUT, f"summary_{tag}.csv"), index=False)
    tests = paired_tests(df)
    tests.to_csv(os.path.join(OUT, f"paired_tests_{tag}.csv"), index=False)

    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
    print(summ.round(4).to_string(index=False))
    print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
