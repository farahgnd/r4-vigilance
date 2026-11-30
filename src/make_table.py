"""Étape 5 – Tableau principal, régénéré depuis results/ (sans réentraîner).

Produit :
  - reports/tableau_principal.md : tableau à insérer dans le rapport ;
  - results/tableau_principal_rapport.csv : mêmes chiffres en CSV.

Colonnes : article (valeurs du manuscrit, pages indiquées), reproduction intra-sujet
grille v1 (RÉSULTAT PRINCIPAL), grille v2 (sensibilité), et LOSO inter-sujets (extension).
Les valeurs de l'article ne sont pas des intervalles de confiance : elles sont notées telles quelles.

Usage : python src/make_table.py     (ou via src/make_figures.py)
"""
from pathlib import Path

import pandas as pd

# Valeurs de l'article (manuscrit fourni, pages du manuscrit)
ARTICLE = {
    "eog": ("EOG frontal (ICA-MINUS)", 0.7773, 0.1188, "Tableau 2, p. 9"),
    "eeg_2hz_front": ("EEG frontal 2 Hz", 0.6502, 0.1463, "Tableau 3, p. 9"),
    "eeg_2hz_post": ("EEG postérieur 2 Hz", 0.7001, 0.1327, "Tableau 3, p. 9"),
    "eeg_2hz_temp": ("EEG temporal 2 Hz", 0.6678, 0.1385, "Tableau 3, p. 9"),
    "eeg_5b_front": ("EEG frontal 5 bandes", 0.5749, 0.1640, "Tableau 3, p. 9"),
    "eeg_2hz_front+eog": ("Fusion frontale (SVR)", 0.83, 0.10, "Texte p. 11"),
}
# Lignes sans reproduction directe : CCRF et CCNF (article seulement)
ARTICLE_SEUL = [
    ("Fusion frontale (CCRF)", 0.84, 0.10, "Texte p. 11 ; non reproduit"),
    ("Fusion frontale (CCNF)", 0.85, 0.09, "Texte p. 11 ; non reproduit"),
]
LOSO_NOM = {"eog": "EOG frontal", "eeg_2hz_front": "EEG frontal 2 Hz", "eeg_2hz_front+eog": "Fusion frontale"}
LOSO_CLE = {"eog": "eog", "eeg_2hz_front": "eeg_2hz_front", "eeg_2hz_front+eog": "eeg_2hz_front+eog"}
ORDRE = ["eog", "eeg_2hz_front", "eeg_2hz_post", "eeg_2hz_temp", "eeg_5b_front", "eeg_2hz_front+eog"]


def fmt(m, sd, lo, hi) -> str:
    return f"{m:.3f} ± {sd:.3f} [{lo:.3f} ; {hi:.3f}]"


def build_table(racine: Path = Path(".")) -> pd.DataFrame:
    v1 = pd.read_csv(racine / "results/grille_v1/tableau_principal.csv")
    v2 = pd.read_csv(racine / "results/tableau_principal.csv")
    v1 = v1[v1["modele"] == "svr_rbf"].set_index("modalites")
    v2 = v2[v2["modele"] == "svr_rbf"].set_index("modalites")
    loso = pd.read_csv(racine / "results/extension_resume.csv")
    loso = loso[loso["protocole"].str.startswith("inter")]

    lignes = []
    for cle in ORDRE:
        if cle not in v1.index:
            continue
        nom = ARTICLE[cle][0] if cle in ARTICLE else cle
        r = {"modalite": nom, "cle": cle}
        if cle in ARTICLE:
            r["article_COR"] = ARTICLE[cle][1]
            r["article_RMSE"] = ARTICLE[cle][2]
            r["article_source"] = ARTICLE[cle][3]
        a = v1.loc[cle]
        r["v1_COR"] = fmt(a.COR_moyenne, a.COR_ecart_type, a.COR_IC95_bas, a.COR_IC95_haut)
        r["v1_RMSE"] = fmt(a.RMSE_moyenne, a.RMSE_ecart_type, a.RMSE_IC95_bas, a.RMSE_IC95_haut)
        b = v2.loc[cle]
        r["v2_COR"] = f"{b.COR_moyenne:.3f} ± {b.COR_ecart_type:.3f}"
        r["v2_RMSE"] = f"{b.RMSE_moyenne:.3f} ± {b.RMSE_ecart_type:.3f}"
        if cle in LOSO_CLE:
            sub = loso[loso["modalites"] == LOSO_CLE[cle]]
            c = sub[sub["metrique"] == "COR"].iloc[0]
            e = sub[sub["metrique"] == "RMSE"].iloc[0]
            r["LOSO_COR"] = fmt(c["moyenne"], c["ecart_type"], c["IC95_bas"], c["IC95_haut"])
            r["LOSO_RMSE"] = fmt(e["moyenne"], e["ecart_type"], e["IC95_bas"], e["IC95_haut"])
        else:
            r["LOSO_COR"] = r["LOSO_RMSE"] = "—"
        lignes.append(r)
    for nom, cor, rmse, src in ARTICLE_SEUL:
        lignes.append({"modalite": nom, "cle": "", "article_COR": cor, "article_RMSE": rmse,
                       "article_source": src, "v1_COR": "non reproduit", "v1_RMSE": "non reproduit",
                       "v2_COR": "—", "v2_RMSE": "—", "LOSO_COR": "—", "LOSO_RMSE": "—"})
    df = pd.DataFrame(lignes)
    Path(racine / "results").mkdir(exist_ok=True)
    df.to_csv(racine / "results/tableau_principal_rapport.csv", index=False)
    return df


def ecrire_markdown(df: pd.DataFrame, racine: Path = Path(".")) -> None:
    def cellule(v):
        if pd.isna(v):
            return "—"
        if isinstance(v, float):
            return f"{v:.2f}" if v < 1 else f"{v:.2f}"
        return str(v)

    entete = ("| Modalité | Article COR / RMSE (source) | Reproduction v1 (principale) COR | "
              "v1 RMSE | v2 (sensibilité) COR | v2 RMSE | LOSO (extension) COR | LOSO RMSE |")
    corps = [entete, "|" + " --- |" * 8]
    for _, r in df.iterrows():
        art = (f"{cellule(r.get('article_COR'))} / {cellule(r.get('article_RMSE'))} ({r.get('article_source', '')})"
               if pd.notna(r.get("article_COR")) else "—")
        corps.append(f"| {r['modalite']} | {art} | {r['v1_COR']} | {r['v1_RMSE']} | "
                     f"{r['v2_COR']} | {r['v2_RMSE']} | {r['LOSO_COR']} | {r['LOSO_RMSE']} |")
    texte = (
        "# Tableau principal (généré par src/make_table.py, ne pas éditer à la main)\n\n"
        "SVR RBF, 23 sujets. Moyenne ± écart-type [IC 95 % bootstrap sur les sujets] pour la reproduction. "
        "Les valeurs de l'article n'ont pas d'intervalle : elles sont notées telles quelles.\n\n"
        "**Résultat principal = colonne v1 (intra-sujet).** La v2 est une analyse de sensibilité. "
        "La colonne LOSO est une extension inter-sujets. Le RMSE de la fusion en LOSO est **exploratoire** "
        "(non prévu par la règle de décision, il est significativement moins bon que l'EOG seul).\n\n"
        + "\n".join(corps) + "\n"
    )
    (racine / "reports").mkdir(exist_ok=True)
    (racine / "reports/tableau_principal.md").write_text(texte, encoding="utf-8")


def main():
    df = build_table()
    ecrire_markdown(df)
    print(df[["modalite", "v1_COR", "v1_RMSE", "LOSO_COR", "LOSO_RMSE"]].to_string(index=False))
    print("\nÉcrit : reports/tableau_principal.md et results/tableau_principal_rapport.csv")


if __name__ == "__main__":
    main()
