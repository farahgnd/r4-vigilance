"""Bonus : l'EOG est-il « proche de la cible » ? (question de la fiche R4)

Le PERCLOS = proportion du temps où les yeux sont fermés (clignements + fermetures, mesurés par oculomètre).
Les caractéristiques EOG décrivent... les clignements. On mesure :
  1. la corrélation de Spearman de chacune des 36 caractéristiques EOG avec le PERCLOS (par expérience,
     puis moyenne sur les 23 expériences) ;
  2. la performance d'une SVR n'utilisant que les k meilleures caractéristiques (k choisi parmi 1, 2, 3, 5, 10, 36,
     classement fait UNIQUEMENT sur les sessions d'entraînement de chaque pli) ;
  3. la performance par groupe : caractéristiques de clignement seules vs de saccade seules.
Protocole de l'article (5 sessions contiguës), SVR à hyperparamètres fixés (C=8, gamma=0,125/d) pour isoler
l'effet des caractéristiques.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io as sio
from joblib import Parallel, delayed
from scipy import stats

from reproduce_zheng2017 import DATA, OUT, POSTERIOR, list_experiments, metrics, svr_fit_predict

NAMES = (["blink rate max", "blink rate mean", "blink rate sum",
          "blink amplitude max", "blink amplitude mean", "blink amplitude sum",
          "blink amplitude power", "blink amplitude mean power",
          "blink duration max", "blink duration min", "blink duration mean",
          "saccade rate max", "saccade rate mean", "saccade rate sum",
          "saccade amplitude max", "saccade amplitude mean", "saccade amplitude sum",
          "saccade amplitude power", "saccade amplitude mean power",
          "saccade duration max", "saccade duration min", "saccade duration mean",
          "blink rate var (mean)", "blink amplitude var (mean)", "blink duration var (mean)",
          "saccade rate var (mean)", "saccade amplitude var (mean)", "saccade duration var (mean)",
          "blink number", "saccade number",
          "blink rate var (max)", "blink amplitude var (max)", "blink duration var (max)",
          "saccade rate var (max)", "saccade amplitude var (max)", "saccade duration var (max)"])
BLINK = [i for i, n in enumerate(NAMES) if n.startswith("blink")]
SACCADE = [i for i, n in enumerate(NAMES) if n.startswith("saccade")]
KS = [1, 2, 3, 5, 10, 36]
C, G = 8.0, 0.125


def load(exp):
    eog = sio.loadmat(os.path.join(DATA, "EOG_Feature", exp))["features_table_icav_minh"].astype(float)
    eeg = sio.loadmat(os.path.join(DATA, "EEG_Feature_2Hz", exp))["de_LDS"][POSTERIOR]
    eeg = eeg.transpose(1, 0, 2).reshape(eeg.shape[1], -1)
    y = sio.loadmat(os.path.join(DATA, "perclos_labels", exp))["perclos"].ravel().astype(float)
    return eog, eeg, y


def spearman_cols(X, y):
    r = []
    for j in range(X.shape[1]):
        r.append(0.0 if np.std(X[:, j]) == 0 else stats.spearmanr(X[:, j], y).statistic)
    return np.nan_to_num(np.array(r))


def run(exp):
    eog, eeg, y = load(exp)
    n = len(y)
    folds = np.array_split(np.arange(n), 5)
    rows = []
    corr = spearman_cols(eog, y)
    preds = {f"top{k}": np.zeros(n) for k in KS}
    preds.update({"blink": np.zeros(n), "saccade": np.zeros(n), "EEG": np.zeros(n)})
    first = []
    for te in folds:
        tr = np.setdiff1d(np.arange(n), te)
        order = np.argsort(-np.abs(spearman_cols(eog[tr], y[tr])))   # classement sur l'entraînement seulement
        first.append(int(order[0]))
        for k in KS:
            cols = order[:k]
            preds[f"top{k}"][te] = svr_fit_predict(eog[tr][:, cols], y[tr], eog[te][:, cols], C, G)
        for name, cols in (("blink", BLINK), ("saccade", SACCADE)):
            preds[name][te] = svr_fit_predict(eog[tr][:, cols], y[tr], eog[te][:, cols], C, G)
        preds["EEG"][te] = svr_fit_predict(eeg[tr], y[tr], eeg[te], C, G)
    for k, p in preds.items():
        c, r = metrics(y, p)
        rows.append(dict(exp=exp, features=k, COR=c, RMSE=r))
    return rows, corr, first


def main():
    res = Parallel(n_jobs=-1, verbose=5)(delayed(run)(e) for e in list_experiments())
    df = pd.DataFrame([r for rows, _, _ in res for r in rows])
    df.to_csv(os.path.join(OUT, "bonus_eog_topk_per_experiment.csv"), index=False)
    corr = np.array([c for _, c, _ in res])                          # (23, 36)
    firsts = pd.Series([NAMES[i] for _, _, f in res for i in f]).value_counts()

    feat = pd.DataFrame({"feature": NAMES, "spearman_mean": corr.mean(0),
                         "abs_spearman_mean": np.abs(corr).mean(0),
                         "n_exp_|rho|>0.5": (np.abs(corr) > 0.5).sum(0)}).sort_values("abs_spearman_mean",
                                                                                      ascending=False)
    feat.to_csv(os.path.join(OUT, "bonus_eog_feature_correlations.csv"), index=False)
    summ = df.groupby("features")[["COR", "RMSE"]].agg(["mean", "std"]).round(4)
    summ.to_csv(os.path.join(OUT, "bonus_eog_topk_summary.csv"))
    pd.set_option("display.width", 200)
    print(feat.head(10).round(3).to_string(index=False))
    print("\nCaractéristique classée n°1 (sur les 115 plis) :\n", firsts.head(5).to_string())
    print(summ.to_string())
    d = df.pivot(index="exp", columns="features", values="COR")
    for a, b in (("top1", "EEG"), ("top3", "EEG"), ("top3", "top36"), ("blink", "saccade")):
        print(f"{a} vs {b}: dCOR={(d[a] - d[b]).mean():+.3f}, {int((d[a] > d[b]).sum())}/23, "
              f"p={stats.wilcoxon(d[a], d[b]).pvalue:.4f}")

    # figure
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9c9c9c"})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.25, 1]})
    top = feat.head(12).iloc[::-1]
    colors = ["#257de0" if f.startswith("blink") else "#f47230" for f in top.feature]
    axes[0].barh(top.feature, top.abs_spearman_mean, color=colors, height=0.7)
    axes[0].set_xlabel("|corrélation de Spearman| moyenne avec le PERCLOS (23 expériences)")
    axes[0].set_title("Les 12 caractéristiques EOG les plus liées au PERCLOS", fontsize=10)
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color="#257de0", label="clignement"), Patch(color="#f47230", label="saccade")],
                   frameon=False, loc="lower right")
    axes[0].set_xlim(0, 0.9)
    axes[0].xaxis.grid(True, color="#e6e6e6"); axes[0].set_axisbelow(True)
    m = df.groupby("features").COR.mean()
    axes[1].plot(KS, [m[f"top{k}"] for k in KS], "-o", color="#257de0", lw=2, ms=8,
                 label="SVR sur les k meilleures caractéristiques EOG")
    axes[1].axhline(m["EEG"], color="#f47230", lw=2, ls="--", label="SVR sur l'EEG postérieur (85 caract.)")
    axes[1].set_xscale("log"); axes[1].set_xticks(KS, [str(k) for k in KS])
    axes[1].set_xlabel("k (nombre de caractéristiques EOG)")
    axes[1].set_ylabel("COR moyenne (23 expériences)")
    axes[1].set_title("5 caractéristiques EOG font aussi bien que les 85 de l'EEG", fontsize=10)
    axes[1].legend(frameon=False, loc="lower right", fontsize=9)
    axes[1].yaxis.grid(True, color="#e6e6e6"); axes[1].set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figure_bonus_eog.png"), dpi=150)


if __name__ == "__main__":
    main()
