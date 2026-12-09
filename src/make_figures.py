"""Étape 5 – Régénère TOUTES les figures du rapport, depuis results/, en une commande.

Aucun modèle n'est réentraîné : on lit les CSV déjà produits par les autres scripts.
Seule exception : les trois figures d'EDA sont tracées par src/eda.py à partir des LABELS
(lecture des données, pas d'entraînement), et sont régénérées ici aussi.

Figures (dossier figures/) :
  fig01_article_vs_reproduction.png   COR : article contre reproduction v1 et v2
  fig02_intra_vs_loso.png             COR et RMSE : intra-sujet (v1) contre LOSO (extension)
  fig03_comparaisons_appariees.png    Par sujet : EOG, EEG frontal, fusion (intra et LOSO)
  fig04_decoupage_aleatoire.png       Découpage contigu contre aléatoire, par sujet
  fig05_lissage_alignement.png        Alignement temporel de movingAve et LDS
  fig06_lissage_causal.png            SVR brute contre SVR lissée (approximation CCRF)
  fig07_hyperparametres.png           C choisis (3 sujets) et bords de grille
  fig08_effet_metrique.png            RMSE concaténé contre moyenne des RMSE par pli
  fig09_figure10_article.png          Figure 10 de l'article (SVR, grille v1, 23 sujets, moyenne ± ET)
  eda_distribution.png, eda_evolution.png, eda_autocorrelation.png (via src/eda.py)

Usage :  python src/make_figures.py      (génère aussi reports/tableau_principal.md)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import eda
from make_table import build_table, ecrire_markdown

RACINE = Path(".")
V1 = RACINE / "results/grille_v1"
LOSO = RACINE / "results"
FIG = RACINE / "figures"

C_EOG, C_EEG, C_FUS, C_ART = "#4C72B0", "#DD8452", "#55A868", "#222222"
COULEURS = {"eog": C_EOG, "eeg_2hz_front": C_EEG, "eeg_2hz_front+eog": C_FUS}
NOMS = {"eog": "EOG frontal", "eeg_2hz_front": "EEG frontal 2 Hz", "eeg_2hz_front+eog": "Fusion frontale"}
MODS = ["eog", "eeg_2hz_front", "eeg_2hz_front+eog"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120})


def svr(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["modele"] == "svr_rbf"] if "modele" in df.columns else df


def p_holm(df: pd.DataFrame, comparaison: str, metrique: str) -> float:
    return float(df[(df.comparaison == comparaison) & (df.metrique == metrique)].p_holm.iloc[0])


def txt_p(v: float) -> str:
    return "< 0,001" if v < 0.001 else f"{v:.3f}".replace(".", ",")


def fig01_article_vs_reproduction() -> None:
    # (libellé, clé, COR article, COR CCRF article ou None)
    lignes = [("EOG frontal", "eog", 0.7773, None),
              ("EEG postérieur 2 Hz", "eeg_2hz_post", 0.7001, None),
              ("EEG frontal 2 Hz", "eeg_2hz_front", 0.6502, None),
              ("Fusion frontale (SVR)", "eeg_2hz_front+eog", 0.83, 0.84)]
    v1 = svr(pd.read_csv(V1 / "tableau_principal.csv")).set_index("modalites")
    v2 = svr(pd.read_csv(RACINE / "results/tableau_principal.csv")).set_index("modalites")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    n = len(lignes)
    for i, (nom, cle, art, ccrf) in enumerate(lignes):
        y = n - 1 - i
        a = v1.loc[cle]
        premier = i == 0
        ax.errorbar(a.COR_moyenne, y + 0.12,
                    xerr=[[a.COR_moyenne - a.COR_IC95_bas], [a.COR_IC95_haut - a.COR_moyenne]],
                    fmt="o", color=COULEURS.get(cle, "#777777"), ms=6, capsize=3,
                    label="Reproduction v1 (principale), IC 95 %" if premier else None)
        ax.plot(v2.loc[cle].COR_moyenne, y - 0.12, "x", color="#888888", ms=7,
                label="Reproduction v2 (sensibilité)" if premier else None)
        ax.plot(art, y + 0.30, "D", color=C_ART, ms=6, label="Article (manuscrit)" if premier else None)
        if ccrf is not None:
            ax.plot(ccrf, y + 0.30, "D", mfc="white", color=C_ART, ms=6,
                    label="Article CCRF (non reproduit)" if premier else None)
    ax.set_yticks(range(n))
    ax.set_yticklabels([l[0] for l in lignes][::-1])
    ax.set_xlabel("Corrélation COR (moyenne sur 23 sujets)")
    ax.set_xlim(0.45, 0.92)
    ax.set_title("Article contre reproduction (SVR, intra-sujet)")
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig01_article_vs_reproduction.png")
    plt.close(fig)


def fig02_intra_vs_loso() -> None:
    res = pd.read_csv(LOSO / "extension_resume.csv")
    v1 = svr(pd.read_csv(V1 / "tableau_principal.csv")).set_index("modalites")
    ph = p_holm(pd.read_csv(LOSO / "extension_comparaisons.csv"), "H2 : fusion vs EOG", "RMSE")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, met in zip(axes, ["COR", "RMSE"]):
        for i, cle in enumerate(MODS):
            a = v1.loc[cle]
            mo, lo, hi = a[f"{met}_moyenne"], a[f"{met}_IC95_bas"], a[f"{met}_IC95_haut"]
            ax.errorbar(i - 0.12, mo, yerr=[[mo - lo], [hi - mo]], fmt="o", color=COULEURS[cle], capsize=3,
                        label="Intra-sujet (v1, principal)" if i == 0 else None)
            s = res[(res.modalites == cle) & (res.metrique == met) & (res.protocole.str.startswith("inter"))].iloc[0]
            ax.errorbar(i + 0.12, s.moyenne, yerr=[[s.moyenne - s.IC95_bas], [s.IC95_haut - s.moyenne]], fmt="s",
                        mfc="white", color=COULEURS[cle], capsize=3,
                        label="Inter-sujets (LOSO)" if i == 0 else None)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["EOG", "EEG\nfrontal", "Fusion"])
        ax.set_title(met)
    axes[1].text(0.02, 0.97, "Fusion LOSO : exploratoire\n(moins bonne que l'EOG, p Holm "
                 + f"{ph:.2f}".replace(".", ",") + ")", transform=axes[1].transAxes, fontsize=7, va="top")
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle("Intra-sujet contre inter-sujets (moyenne et IC 95 %, 23 sujets)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig02_intra_vs_loso.png")
    plt.close(fig)


def pentes(ax, valeurs: dict, titre: str, ylabel: str) -> None:
    cles = list(valeurs.keys())
    for k, c in enumerate(cles):
        ax.scatter([k] * len(valeurs[c]), valeurs[c], s=10, color=COULEURS[c], zorder=3)
    for i in range(len(valeurs[cles[0]])):
        ax.plot(range(len(cles)), [valeurs[c][i] for c in cles], color="#999999", lw=0.5, alpha=0.6, zorder=2)
    for k, c in enumerate(cles):
        ax.plot(k, np.mean(valeurs[c]), "_", color="black", ms=18, mew=2, zorder=4)
    ax.set_xticks(range(len(cles)))
    ax.set_xticklabels([NOMS[c] for c in cles], fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(titre, fontsize=9)


def fig03_comparaisons() -> None:
    intra = {m: svr(pd.read_csv(V1 / f"baselines_{m}.csv")).sort_values("sujet") for m in MODS}
    loso = pd.read_csv(LOSO / "loso_par_sujet.csv")
    comp_v1 = pd.read_csv(V1 / "comparaisons_appariees.csv")
    comp_l = pd.read_csv(LOSO / "extension_comparaisons.csv")
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.4))
    for met_i, met in enumerate(["COR", "RMSE"]):
        vals_i = {m: intra[m][met].to_numpy() for m in MODS}
        pentes(axes[0, met_i], vals_i, f"Intra-sujet (v1) – {met}", met)
        vals_l = {m: loso[loso.modalites == m].sort_values("sujet_teste")[met].to_numpy() for m in MODS}
        pentes(axes[1, met_i], vals_l, f"Inter-sujets (LOSO) – {met}", met)
    legende = (
        "Intra-sujet (v1), COR : EEG − EOG p Holm " + txt_p(p_holm(comp_v1, "eeg_2hz_front vs eog", "COR"))
        + " ; fusion − EOG p Holm " + txt_p(p_holm(comp_v1, "eeg_2hz_front+eog vs eog", "COR")) + "\n"
        + "LOSO, COR : EEG − EOG p Holm " + txt_p(p_holm(comp_l, "H1 : EEG frontal vs EOG", "COR"))
        + " ; fusion − EOG p Holm " + txt_p(p_holm(comp_l, "H2 : fusion vs EOG", "COR")) + "\n"
        + "LOSO, RMSE : fusion − EOG p Holm " + txt_p(p_holm(comp_l, "H2 : fusion vs EOG", "RMSE"))
        + " (exploratoire : fusion moins bonne)")
    fig.suptitle("Comparaisons appariées par sujet (trait = un sujet ; trait noir = moyenne)", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.text(0.5, 0.01, legende, ha="center", va="bottom", fontsize=7)
    fig.savefig(FIG / "fig03_comparaisons_appariees.png")
    plt.close(fig)


def fig04_decoupage() -> None:
    df = pd.read_csv(RACINE / "results/decoupage_par_sujet.csv")
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.2))
    for j, m in enumerate(MODS):
        sous = df[df.modalites == m].sort_values("sujet")
        for i, met in enumerate(["COR", "RMSE"]):
            ax = axes[i, j]
            for _, r in sous.iterrows():
                ax.plot([0, 1], [r[f"{met}_contigu"], r[f"{met}_aleatoire"]], color="#999999", lw=0.5, alpha=0.6)
            ax.scatter([0] * len(sous), sous[f"{met}_contigu"], s=10, color=COULEURS[m], zorder=3)
            ax.scatter([1] * len(sous), sous[f"{met}_aleatoire"], s=10, color="#C44E52", zorder=3)
            ax.plot([0, 1], [sous[f"{met}_contigu"].mean(), sous[f"{met}_aleatoire"].mean()], color="black", lw=2)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["contigu\n(protocole)", "aléatoire\n(fuite)"], fontsize=7)
            ax.set_title(f"{NOMS[m]} – {met}", fontsize=8)
    fig.suptitle("Découpage contigu contre aléatoire (grille v1, 23 sujets) : le découpage aléatoire gonfle la COR",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig04_decoupage_aleatoire.png")
    plt.close(fig)


def fig05_lissage_alignement() -> None:
    df = pd.read_csv(RACINE / "results/lissage_alignement.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for nom, col in [("movingAve", "#4C72B0"), ("LDS", "#C44E52")]:
        g = df[df.lissage == nom].groupby("decalage_fenetres")["correlation"]
        mo, sd = g.mean(), g.std()
        ax.plot(mo.index * 8, mo.values, color=col, label=nom)
        ax.fill_between(mo.index * 8, mo.values - sd.values, mo.values + sd.values, color=col, alpha=0.15)
        k = int(mo.idxmax())
        ax.plot(k * 8, mo.max(), "o", color=col)
        ax.annotate(f"{nom} : max à k = {k} ({k * 8:+d} s)", xy=(k * 8, mo.max()),
                    xytext=(-115, 0.66 if nom == "movingAve" else 0.50), fontsize=7, color=col,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=col))
    ax.axvline(0, color="grey", lw=0.6, ls="--")
    ax.set_xlabel("Décalage entre F(t) lissée et P(t + k) brute, en secondes (k < 0 : passé)")
    ax.set_ylabel("Corrélation moyenne")
    ax.set_title("Alignement temporel : movingAve est causal, LDS est centré (3 sujets)", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig05_lissage_alignement.png")
    plt.close(fig)


def fig06_lissage_causal() -> None:
    df = pd.read_csv(V1 / "lissage_causal_par_sujet.csv")
    comp = pd.read_csv(V1 / "lissage_causal_comparaisons.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, met in zip(axes, ["COR", "RMSE"]):
        vals = {m: df[df.modalites == m].sort_values("sujet")[f"{met}_brute"].to_numpy() for m in MODS}
        pentes(ax, vals, f"SVR brute (●) et lissée (×) – {met}", met)
        for x, m in enumerate(MODS):
            s = df[df.modalites == m].sort_values("sujet")
            ax.scatter(np.full(len(s), x + 0.18), s[f"{met}_lissee"], s=8, marker="x", color="#444444", zorder=3)
            ax.plot([x, x + 0.18], [s[f"{met}_brute"].mean(), s[f"{met}_lissee"].mean()], color="black", lw=1.2)
    lignes = []
    for m in MODS:
        r = comp[(comp.modalites == m) & (comp.metrique == "COR")].iloc[0]
        lignes.append(f"{NOMS[m]} : Δ COR {r.diff_moyenne:+.3f}, p Holm {txt_p(r.p_holm)}".replace(".", ",", 1))
    fig.text(0.5, 0.01, "Δ COR (lissée − brute) : " + "\n".join(lignes), ha="center", va="bottom", fontsize=7)
    fig.suptitle("Approximation causale de CCRF : le lissage des prédictions ne gagne pas (grille v1)", fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "fig06_lissage_causal.png")
    plt.close(fig)


def fig07_hyperparametres() -> None:
    df = pd.read_csv(RACINE / "results/hyperparametres_3sujets.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))
    decalage = {"eog": -0.25, "eeg_2hz_front": 0.0, "eeg_2hz_front+eog": 0.25}
    for ax, grille in zip(axes, ["v1", "v2"]):
        s = df[df.grille == grille]
        cs = s.groupby(["modalites", "C"]).size().reset_index(name="n")
        for m in MODS:
            d = cs[cs.modalites == m]
            ax.bar(np.log2(d.C.astype(float)) + decalage[m], d.n, width=0.22, color=COULEURS[m], label=NOMS[m])
        ax.set_xlabel("log2(C) choisi à chaque pli")
        ax.set_ylabel("Nombre de plis (sur 15)")
        ax.set_title(f"Grille {grille} ({'principale' if grille == 'v1' else 'sensibilité'}) : C", fontsize=9)
        ax.legend(fontsize=6.5, frameon=False)
    fig.suptitle("Hyperparamètres retenus (3 sujets, 5 plis) : une part importante des choix tombe sur les bords de la grille",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig07_hyperparametres.png")
    plt.close(fig)


def fig08_effet_metrique() -> None:
    df = pd.read_csv(RACINE / "results/effet_metrique.csv")
    d = df[df.grille == "v1"].set_index("modalites").loc[MODS]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(len(MODS))
    ax.bar(x - 0.18, d.RMSE_concatene_moyenne, 0.36, color="#4C72B0", label="RMSE concaténé (protocole, éq. 9)")
    ax.bar(x + 0.18, d.RMSE_moyenne_des_plis, 0.36, color="#BBBBBB", label="Moyenne des RMSE par pli (ancien code)")
    ax.axhline(0.10, color="#C44E52", ls="--", lw=0.8, label="article, fusion : 0,10")
    ax.set_xticks(x)
    ax.set_xticklabels([NOMS[m] for m in MODS])
    ax.set_ylabel("RMSE (moyenne sur 23 sujets)")
    ax.set_title("Effet du choix de métrique (grille v1) : environ 0,01 de RMSE", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig08_effet_metrique.png")
    plt.close(fig)


def fig09_figure10_article() -> None:
    """Reproduction de la figure 10 de l'article (p. 11 du manuscrit), SVR seule, grille v1.

    Moyenne ± écart-type (ddof = 1) sur les 23 sujets. CCRF et CCNF ne sont pas reproduits.
    Repères de l'article : uniquement les valeurs écrites dans le texte ou les tableaux
    (Tableaux 2 et 3 p. 9, texte p. 11). Les barres de la figure 10 ne sont pas lues.
    """
    # (libellé, clé, couleur, (COR, ET) article ou None, (RMSE, ET) article ou None)
    groupes = [
        ("EEG\npostérieur", "eeg_2hz_post", C_EEG, (0.7001, 0.2250), (0.1327, 0.0303)),
        ("EOG\nfrontal", "eog", C_EOG, (0.7773, 0.1745), (0.1188, 0.0391)),
        ("Postérieur\n+ EOG", "eeg_2hz_post+eog", C_FUS, None, None),
        ("Temporal\n+ EOG", "eeg_2hz_temp+eog", C_FUS, None, None),
        ("Frontal\n+ EOG", "eeg_2hz_front+eog", C_FUS, (0.83, None), (0.10, None)),
    ]
    d = {cle: svr(pd.read_csv(V1 / f"baselines_{cle}.csv")) for _, cle, *_ in groupes}
    n = {len(v) for v in d.values()}
    assert n == {23}, f"23 sujets attendus, trouvé {n}"

    x = np.arange(len(groupes)) + np.array([0, 0, 0.6, 0.6, 0.6])   # espace entre les deux blocs
    fig, axes = plt.subplots(2, 1, figsize=(6.2, 7.2), sharex=True)
    for ax, met, idx_art, ylim in [(axes[0], "COR", 3, (0.3, 1.02)), (axes[1], "RMSE", 4, (0.04, 0.19))]:
        for xi, g in zip(x, groupes):
            v = d[g[1]][met]
            m, sd = v.mean(), v.std()
            ax.bar(xi, m, 0.55, color=g[2], edgecolor="black", linewidth=0.6, zorder=2)
            ax.errorbar(xi, m, yerr=sd, color="black", capsize=4, linewidth=1, zorder=3)
            ax.text(xi - 0.3, m, f"{m:.3f}\n±{sd:.3f}".replace(".", ","), ha="right", va="center",
                    fontsize=6.5, color="#333333")
            art = g[idx_art]
            if art is not None:
                ax.errorbar(xi + 0.38, art[0], yerr=art[1], fmt="D", color=C_ART, markersize=5,
                            capsize=3 if art[1] else 0, linewidth=1, zorder=4)
        sep = (x[1] + x[2]) / 2
        ax.axvline(sep, color="grey", linewidth=0.8, linestyle="--")
        ax.set_ylim(*ylim)
        ax.set_ylabel(met)
        ax.grid(axis="y", linewidth=0.4, alpha=0.5, zorder=0)
        ax.text((x[0] + x[1]) / 2, ylim[1], "Modalité seule", ha="center", va="bottom", fontsize=8)
        ax.text(x[3], ylim[1], "Fusion avec l'EOG frontal", ha="center", va="bottom", fontsize=8)
    axes[0].set_title("(a) COR", fontsize=9, pad=14, loc="left")
    axes[1].set_title("(b) RMSE", fontsize=9, pad=14, loc="left")
    axes[1].set_xticks(x, [g[0] for g in groupes])

    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    axes[1].legend(handles=[Patch(facecolor=C_EEG, edgecolor="black", label="SVR, EEG seul (reproduction)"),
                            Patch(facecolor=C_EOG, edgecolor="black", label="SVR, EOG seul (reproduction)"),
                            Patch(facecolor=C_FUS, edgecolor="black", label="SVR, fusion (reproduction)"),
                            Line2D([], [], marker="D", color=C_ART, linestyle="none",
                                   label="Article, SVR (texte / tableaux)")],
                   fontsize=7, frameon=False, loc="upper right", ncol=2)
    fig.text(0.01, 0.005,
             "Moyenne ± écart-type sur 23 sujets, SVR RBF, grille v1, EEG 2 Hz (de_movingAve), EOG icav_minh. "
             "CCRF et CCNF non reproduits.\nArticle : Tableaux 2 et 3 p. 9 (± ET) ; texte p. 11 pour la fusion "
             "frontale (pas d'ET publié).\nFusions postérieure et temporale : pas de valeur chiffrée dans l'article.",
             fontsize=6, color="#444444")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / "fig09_figure10_article.png", dpi=200)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    t = build_table(RACINE)          # tableau principal : markdown + csv
    ecrire_markdown(t, RACINE)
    eda.main()                       # trois figures EDA (labels seuls)
    fig01_article_vs_reproduction()
    fig02_intra_vs_loso()
    fig03_comparaisons()
    fig04_decoupage()
    fig05_lissage_alignement()
    fig06_lissage_causal()
    fig07_hyperparametres()
    fig08_effet_metrique()
    fig09_figure10_article()
    print("Figures régénérées dans figures/ :")
    for f in sorted(FIG.glob("*.png")):
        print("  ", f.name)


if __name__ == "__main__":
    main()
