"""Reproduction de la figure 10 de Zheng et Lu (2017), comparée à notre reproduction (grille v1).

La figure 10 de l'article compare les modalités seules (EEG postérieur, temporal, frontal, EOG
frontal) et les fusions (SVR, CCRF, CCNF). Ses barres ne sont pas lisibles dans le PDF
(graphique vectoriel) : on n'utilise donc que les valeurs écrites dans le texte ou les tableaux
de l'article, avec leur page. Pour CCRF et CCNF, nous n'avons pas de reproduction (non reproduit).

Produit : figures/fig10_comparaison_article.png
Usage : python src/fig10_comparaison.py   (aussi appelé par src/make_figures.py)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RACINE = Path(".")

# Valeurs publiées (COR, RMSE, source)
ARTICLE_SIMPLE = [
    ("EEG post.\n2 Hz", 0.7001, 0.1327, "Tableau 3, p. 9", "eeg_2hz_post"),
    ("EEG temp.\n2 Hz", 0.6678, 0.1385, "Tableau 3, p. 9", "eeg_2hz_temp"),
    ("EEG front.\n2 Hz", 0.6502, 0.1463, "Tableau 3, p. 9", "eeg_2hz_front"),
    ("EOG\nfrontal", 0.7773, 0.1188, "Tableau 2, p. 9", "eog"),
]
ARTICLE_FUSION = [
    ("Fusion\nSVR", 0.83, 0.10, "texte p. 11", "eeg_2hz_front+eog"),
    ("Fusion\nCCRF", 0.84, 0.10, "texte p. 11", None),
    ("Fusion\nCCNF", 0.85, 0.09, "texte p. 11", None),
]


def main() -> None:
    v1 = pd.read_csv(RACINE / "results/grille_v1/tableau_principal.csv")
    v1 = v1[v1.modele == "svr_rbf"].set_index("modalites")

    libelles, article_cor, article_rmse, notre_cor, notre_rmse, err_cor, err_rmse = [], [], [], [], [], [], []
    for nom, cor, rmse, _, cle in ARTICLE_SIMPLE + ARTICLE_FUSION:
        libelles.append(nom)
        article_cor.append(cor)
        article_rmse.append(rmse)
        if cle is None:
            notre_cor.append(np.nan); notre_rmse.append(np.nan)
            err_cor.append(0); err_rmse.append(0)
        else:
            a = v1.loc[cle]
            notre_cor.append(a.COR_moyenne); notre_rmse.append(a.RMSE_moyenne)
            err_cor.append([a.COR_moyenne - a.COR_IC95_bas, a.COR_IC95_haut - a.COR_moyenne])
            err_rmse.append([a.RMSE_moyenne - a.RMSE_IC95_bas, a.RMSE_IC95_haut - a.RMSE_moyenne])

    x = np.arange(len(libelles))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, art, notre, err, titre, ylab in [
        (axes[0], article_cor, notre_cor, err_cor, "Corrélation COR", "COR"),
        (axes[1], article_rmse, notre_rmse, err_rmse, "Erreur RMSE", "RMSE"),
    ]:
        ax.bar(x - 0.2, notre, 0.38, color="#4C72B0", label="Notre reproduction (SVR, v1, moyenne)")
        for i, e in enumerate(err):
            if not np.isnan(notre[i]) and not (isinstance(e, int) and e == 0):
                ax.errorbar(x[i] - 0.2, notre[i], yerr=np.array(e).reshape(2, 1), color="black", capsize=3, lw=1)
        ax.bar(x + 0.2, art, 0.38, color="white", edgecolor="#222222", hatch="//", label="Article (texte ou tableau)")
        ax.set_xticks(x)
        ax.set_xticklabels(libelles, fontsize=7)
        ax.set_title(titre, fontsize=10)
        ax.set_ylabel(ylab)
        ax.set_ylim(0, 1.0 if ylab == "COR" else 0.2)
        ax.axvline(len(ARTICLE_SIMPLE) - 0.5, color="grey", lw=0.6, ls=":")
    axes[0].legend(fontsize=7, loc="upper left", frameon=False)
    fig.suptitle("Figure 10 de l'article reproduite : modalités seules et fusions (SVR intra-sujet)", fontsize=10)
    fig.text(0.5, 0.01, "Sources : article (tableau 2 et 3 p. 9 ; texte p. 11). CCRF et CCNF : valeurs de l'article, "
             "non reproduites. Barres d'erreur : IC 95 % sur 23 sujets (notre SVR, grille v1).", ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/fig10_comparaison_article.png", dpi=150)
    plt.close(fig)
    print("figures/fig10_comparaison_article.png écrite")


if __name__ == "__main__":
    main()
