# Rapport – plan (8 à 10 pages)

Projet R4 – ECUE DMI-BCI, EPISEN (UPEC). Groupe : Farah Guendouci, Fatima Zohra Chadli, Erica Pereira Dias Barreto.
Sujet : une bonne prédiction du PERCLOS vient-elle de l'EEG, ou surtout des signaux oculaires, proches de la cible ?

Ce document est un **plan**, pas le rapport. Chaque section indique les points clés, les figures à insérer (`figures/`) et les fichiers de référence (`results/`, `reports/`). Les chiffres viennent de `reports/tableau_principal.md` (généré) et des CSV cités.

Répartition indicative des pages : 1 problème ; 1 article et données ; 1,5 protocole ; 2,5 résultats et écarts ; 1 faiblesse testée ; 1 extension ; 0,5 limites ; 0,5 conclusion ; annexe en plus.

---

## 1. Problème (≈ 0,5 page)

- Contexte : la vigilance (risque de somnolence au volant) se mesure souvent par le PERCLOS, fraction du temps où les yeux sont fermés.
- Question : l'EEG et l'EOG frontal (4 électrodes sur le front) prédisent-ils le PERCLOS ? La prédiction vient-elle de l'EEG ou des signaux oculaires, plus proches de la cible ?
- Annonce du résultat : l'EOG frontal porte l'essentiel de l'information ; l'EEG n'apporte pas de gain significatif en intra-sujet ni en inter-sujets.

Figures : aucune. Fichiers : `reports/article/R4.pdf` (fiche).

## 2. Article et données (≈ 1 page)

- Zheng et Lu (2017), *J. Neural Eng.* 14 026017. Manuscrit fourni : 16 pages, pagination du manuscrit (les numéros cités sont ceux-là).
- Montage frontal : 4 électrodes partagées, ICA pour l'EEG et séparation VEO/HEO (p. 5–7).
- Chiffres à reproduire : fusion frontale SVR 0,83 / 0,10 ; CCRF 0,84 / 0,10 ; CCNF 0,85 / 0,09 (p. 11, figure 10).
- Données : SEED-VIG, 23 expériences, 885 fenêtres de 8 s, PERCLOS continu, features fournies (non recalculées). Contrôle de l'inventaire : aucune valeur manquante, PERCLOS dans [0 ; 1].
- Point d'attention : `Readme` inexact sur le canal 6 (temporal, vérifié sur les noms de canaux bruts) ; 11 canaux postérieurs disponibles contre 12 dans l'article (CPZ absent).

Figures : aucune dans cette section (le tableau de formes est dans `reports/carte.md`, section 2).
Fichiers : `reports/carte.md`, `results/inventaire.csv`.

## 3. Protocole (≈ 1,5 page)

- Intra-sujet : un modèle par sujet ; 5 blocs contigus ; validation croisée à 5 plis ; réglage interne par validation croisée sur l'apprentissage seulement ; normalisation apprise sur l'apprentissage.
- Modèle : SVR RBF. Grille principale **v1** (C ∈ {0,1 ; 1 ; 10}, gamma ∈ {scale ; 0,01 ; 0,001}). Grille v2 présentée en sensibilité.
- Métriques : COR et RMSE sur les 885 prédictions hors pli concaténées (éq. 9–10 de l'article). Résumé : moyenne ± écart-type, IC 95 % bootstrap sur les sujets.
- Comparaisons : Wilcoxon apparié sur les 23 sujets, correction de Holm.
- Ce qui a été décidé avant les calculs et pourquoi : grille principale, variante EOG (`icav_minh` = ICA-MINUS de l'article, retenue sans re-sélection), `movingAve` pour l'EEG.

Figures : aucune (le schéma du protocole peut être repris de `reports/protocole.md`, section 10).
Fichiers : `reports/protocole.md` (amendement daté du 2026-11-20 et décision du 2026-11-22).

## 4. Résultats et écarts (≈ 2,5 pages)

### 4.1 Reproduction (grille v1, principale)

- EOG frontal : COR 0,764 [0,680 ; 0,835] contre 0,78 dans l'article.
- EEG frontal 2 Hz : COR 0,613 contre 0,65.
- Fusion frontale : COR 0,775 [0,683 ; 0,856] contre 0,83 ; RMSE 0,117 contre 0,10.
- Les écarts (0,05 à 0,10 en COR) sont du même ordre que l'incertitude sur 23 sujets.
- Figure : **fig01_article_vs_reproduction.png** (article contre v1 et v2, avec IC).
- Fichier : `reports/tableau_principal.md`.

### 4.2 Comparaisons appariées (intra-sujet)

- EEG frontal − EOG : COR −0,15, p Holm 0,004 : significatif.
- Fusion − EOG : COR +0,011, p Holm 0,30 : **non significatif**.
- Figure : **fig03_comparaisons_appariees.png** (ligne du haut).
- Fichier : `results/grille_v1/comparaisons_appariees.csv`.

### 4.3 Écarts avec l'article et leurs causes

Chaque écart est expliqué dans `reports/ecarts.md` :

- grille de réglage (v1 et v2 côte à côte ; la v2 dégrade la SVR) → **fig07_hyperparametres.png**, `results/hyperparametres_3sujets.csv` ;
- métrique (RMSE concaténé contre moyenne par pli, environ 0,01) → **fig08_effet_metrique.png**, `results/effet_metrique.csv` ;
- sessions contiguës (non précisées dans l'article) → voir section 5 ;
- lissage `movingAve` (absent de l'article) → voir section 5 ;
- 11 canaux postérieurs au lieu de 12 (CPZ absent) → non isolable, mentionné ;
- CCRF et CCNF non reproduits ; l'approximation causale dégrade légèrement la SVR → **fig06_lissage_causal.png**, `results/grille_v1/lissage_causal_comparaisons.csv`.

**À signaler explicitement** : la fusion en inter-sujets (section 6) a un RMSE significativement moins bon que l'EOG seul. Ce résultat est **exploratoire** : il n'était pas couvert par la règle de décision, qui portait sur la COR.

## 5. Faiblesse testée (≈ 1 page)

Choisie : le **découpage des données** (découpage aléatoire contre blocs contigus), avec le lissage des features comme second test.

- Découpage aléatoire : COR de l'EOG 0,76 → 0,95 ; RMSE divisé par deux ; même effet sur l'EEG et la fusion (tous p < 0,001). **Preuve chiffrée de la fuite** entre fenêtres voisines (autocorrélation 0,999 à 8 s).
- Lissage : `movingAve` est causal (corrélation maximale à −3 fenêtres) ; `LDS` est centré, donc utilise le futur. Remplacer l'un par l'autre ne change pas significativement les résultats (p = 0,10 et p = 0,38). Les features non lissées ne sont pas fournies.
- Figures : **fig04_decoupage_aleatoire.png**, **fig05_lissage_alignement.png**.
- Fichiers : `results/decoupage_comparaisons.csv`, `results/lissage_alignement.csv`, `results/lissage_impact.csv`.

Message clé : un protocole avec fuite gonfle la performance de 0,2 en COR. Le protocole contigu est indispensable.

## 6. Extension : validation inter-sujets (≈ 1 page)

- Hypothèse fixée avant calcul (`reports/extension.md`) : en inter-sujets, l'EOG reste meilleur que l'EEG, et la fusion n'apporte pas de gain significatif.
- Protocole : leave-one-subject-out (23 plis), réglage interne groupé par sujet, grille v1.
- Résultats (COR) : EOG 0,789 ; EEG frontal 0,532 ; fusion 0,810.
  - H1 (EOG > EEG) : **confirmée**, p Holm = 0,0002.
  - H2 (pas de gain de la fusion) : **confirmée pour la COR**, p Holm = 0,80.
- **Point exploratoire, à présenter comme tel** : pour le RMSE, la fusion est significativement moins bonne que l'EOG (0,188 contre 0,154, p Holm = 0,03). Ce critère n'était pas dans la règle de décision.
- Figures : **fig02_intra_vs_loso.png**, **fig03_comparaisons_appariees.png** (ligne du bas).
- Fichiers : `results/extension_resume.csv`, `results/extension_comparaisons.csv`, `results/loso_par_sujet.csv`.

## 7. Limites (≈ 0,5 page)

- 23 sujets : les tests non significatifs ne prouvent pas l'absence d'effet.
- Features fournies, non recalculées ; traitement exact de l'article non reproductible à l'identique.
- Grille de l'article non publiée ; la nôtre est un choix. Hyperparamètres sur les bords de la grille : diagnostic sur 3 sujets seulement.
- CCRF et CCNF non reproduits ; approximation causale partielle.
- Deux durées de calcul non fiables (interruptions de la machine) : annexe, section 5.
- Fusion 5 bandes (COR 0,80 en v1) : résultat **exploratoire**, non prévu au protocole, non présenté comme principal.

## 8. Conclusion (≈ 0,5 page)

- La prédiction du PERCLOS repose surtout sur les signaux oculaires : l'EOG frontal seul est nettement meilleur que l'EEG frontal, et l'ajout de l'EEG n'apporte pas de gain significatif, ni en intra-sujet ni en inter-sujets.
- La reproduction de la fusion (0,775) reste sous l'article (0,83), pour des raisons identifiées mais non toutes mesurées.
- Le protocole de découpage est déterminant : un découpage aléatoire gonfle la performance d'environ 0,2 en COR.

Figures : aucune nouvelle ; reprendre fig01 et fig02.

## 9. Annexe (en plus des 8 à 10 pages)

- Environnement, versions, graines, commandes et durées : **`reports/annexe.md`**.
- Mode d'emploi : **`README.md`** ; régénération des figures et du tableau en une commande : `python src/make_figures.py` (≈ 6 s).
- Relecture par un autre groupe : **`reports/relecture.md`**.

---

## Liste des figures (ordre d'apparition)

| Fichier | Section | Contenu |
| --- | --- | --- |
| fig01_article_vs_reproduction.png | 4.1 | COR article contre v1 et v2 |
| fig03_comparaisons_appariees.png | 4.2, 6 | Pentes appariées par sujet, intra et LOSO |
| fig07_hyperparametres.png | 4.3 | C choisis (3 sujets), bords de grille |
| fig08_effet_metrique.png | 4.3 | RMSE concaténé contre moyenne par pli |
| fig06_lissage_causal.png | 4.3 | Approximation causale de CCRF |
| fig04_decoupage_aleatoire.png | 5 | Contigu contre aléatoire |
| fig05_lissage_alignement.png | 5 | Alignement de movingAve et LDS |
| fig02_intra_vs_loso.png | 6 | Intra contre inter-sujets, IC 95 % |
| eda_distribution.png, eda_evolution.png, eda_autocorrelation.png | 2 (en annexe si besoin) | Distribution, évolution, autocorrélation du PERCLOS |

Toutes les figures sont régénérées par `python src/make_figures.py`.
