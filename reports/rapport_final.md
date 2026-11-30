---
title: "Projet R4 – Vigilance : EEG et EOG"
subtitle: "Reproduction de Zheng et Lu (2017) sur SEED-VIG · ECUE DMI-BCI · EPISEN (UPEC)"
author: "Farah Guendouci, Fatima Zohra Chadli, Erica Pereira Dias Barreto"
date: "30 novembre 2026"
lang: fr-FR
---

# 1. Problème

La somnolence au volant est une cause majeure d'accidents. Une manière de la mesurer est le PERCLOS : la part du temps pendant laquelle les yeux sont fermés sur une fenêtre donnée. Les méthodes classiques le calculent à partir de vidéos du visage. Zheng et Lu (2017) proposent une autre voie : estimer le PERCLOS à partir de l'EEG et de l'EOG enregistrés sur le front, avec quatre électrodes partagées. Le montage est plus simple à porter au quotidien.

Notre question de projet est la suivante : une bonne prédiction du PERCLOS vient-elle de l'EEG, ou surtout des signaux oculaires, plus proches de la cible ? Nous répondons à deux niveaux. D'abord, nous reproduisons les résultats principaux de l'article. Ensuite, nous testons la robustesse du protocole et une extension vers des personnes nouvelles.

En résumé, nos résultats sont les suivants :

- l'EOG frontal porte l'essentiel de l'information ;
- l'EEG frontal seul fait nettement moins bien, en intra-sujet comme en inter-sujets ;
- ajouter l'EEG à l'EOG n'apporte pas de gain significatif ;
- nos scores sont en dessous de ceux de l'article pour la fusion ;
- un découpage aléatoire des fenêtres gonfle fortement les performances.

# 2. Article et données

## 2.1 L'article

Zheng et Lu (2017) décrivent une expérience de conduite simulée avec 23 participants. Les signaux EEG et EOG sont enregistrés en même temps. Les auteurs séparent les composantes oculaires des quatre électrodes frontales, soit par soustraction, soit par analyse en composantes indépendantes (ICA). Ils extraient 36 caractéristiques oculaires, et des densités d'entropie différentielle sur l'EEG. Ils combinent ensuite les deux modalités par concaténation des vecteurs de caractéristiques, puis une régression par SVR à noyau RBF. Ils ajoutent enfin deux modèles temporels, CCRF et CCNF, qui modélisent la séquence de prédictions.

Les chiffres publiés, au moment de notre reproduction, sont les suivants. L'EOG frontal seul atteint une corrélation (COR) de 0,78 et une erreur quadratique moyenne (RMSE) de 0,12 (tableau 2, p. 9). La fusion frontale atteint 0,83 / 0,10 avec une SVR, 0,84 / 0,10 avec CCRF et 0,85 / 0,09 avec CCNF (texte et figure 10, p. 11). Nous citons la référence : W.-L. Zheng et B.-L. Lu, *A multimodal approach to estimating vigilance using EEG and forehead EOG*, J. Neural Eng. 14 (2017) 026017. Les numéros de page renvoient au manuscrit fourni.

## 2.2 Les données SEED-VIG

Le jeu SEED-VIG contient 23 expériences de 885 fenêtres chacune. Une fenêtre dure 8 secondes. Pour chaque fenêtre, nous disposons de features EEG et EOG déjà calculées, et d'un label continu de PERCLOS. Nous n'avons pas recalculé ces features à partir des signaux bruts.

Le contrôle de l'inventaire ne révèle aucune valeur manquante. Le PERCLOS reste dans l'intervalle [0 ; 1]. Il a une moyenne de 0,467. Il est souvent saturé : 7,8 % des fenêtres ont une valeur d'au moins 0,99 (figure 1). L'évolution est très lente, et les fenêtres voisines se ressemblent beaucoup : l'autocorrélation vaut 0,999 pour un décalage de 8 secondes, 0,977 pour 40 secondes et 0,755 pour 160 secondes (figure 2). Ce point est central pour la suite.

Deux détails du jeu de données diffèrent de l'article. Le fichier brut confirme que six canaux sont temporaux et que onze sont postérieurs. L'article décrit douze canaux postérieurs, dont CPZ, absent ici.

![Figure 1 – Distribution du PERCLOS, toutes expériences. La ligne rouge marque le plafond à 1.](../figures/eda_distribution.png){width=10.2cm}

![Figure 2 – Autocorrélation moyenne du PERCLOS sur 23 expériences, en fonction du décalage. Chaque fenêtre dure 8 s.](../figures/eda_autocorrelation.png){width=10.2cm}

# 3. Protocole de reproduction

## 3.1 Principe

Le protocole suit l'article. Pour chaque participant, un modèle est appris sur ses propres données : c'est la validation intra-sujet. Les 885 fenêtres sont découpées en cinq blocs contigus, dans l'ordre du temps. Chaque bloc sert de test une fois, et les quatre autres servent à l'apprentissage. Les prédictions hors pli sont concaténées, puis comparées aux labels.

La normalisation et le réglage des hyperparamètres ne voient que les données d'apprentissage. Le réglage utilise une validation croisée interne sur quatre blocs contigus. Le modèle est une SVR à noyau RBF.

## 3.2 Grilles de réglage

La grille principale, dite v1, comprend trois valeurs de C (0,1 ; 1 ; 10) et trois valeurs de gamma (scale ; 0,01 ; 0,001). L'article ne publie pas sa grille, donc ce choix est le nôtre. Nous l'avons fixé avant les calculs principaux.

Une grille plus large, dite v2, suit une logique de type LIBSVM : C de 2^-5 à 2^10 et gamma de 2^-15 à 2^3, avec un pas de 2 sur l'exposant. Nous l'avons ajoutée à la suite d'un constat : la régression ridge faisait mieux que la SVR sur la fusion. Ce constat repose sur la validation croisée, pas sur le test. La v2 est présentée comme analyse de sensibilité. Elle ne remplace pas la v1.

## 3.3 Mesures et statistiques

Nous calculons la COR et le RMSE sur les 885 prédictions concaténées de chaque participant. Pour le RMSE, cela suit la formule de l'article. Nous donnons la moyenne et l'écart-type sur les 23 participants. Les intervalles de confiance à 95 % sont obtenus par bootstrap sur les participants, avec 10 000 rééchantillonnages et la graine 42.

Les comparaisons entre modalités sont appariées : chaque participant apparaît dans les deux conditions. Nous utilisons le test de Wilcoxon signé. Quand plusieurs comparaisons sont faites, nous corrigeons par la méthode de Holm. Le seuil est fixé à 5 %.

Trois variantes de features sont en jeu. Pour l'EOG, nous utilisons la variante notée `icav_minh`. Elle correspond à la variante ICA-MINUS du tableau 2 de l'article : ICA pour le vertical, soustraction pour l'horizontal. Nous ne l'avons pas choisie sur nos résultats. Pour l'EEG, nous utilisons `de_movingAve` en premier, car l'article ne décrit aucun lissage ; les variantes sont testées plus loin. Pour la fusion, nous concaténons les deux vecteurs.

# 4. Résultats et écarts

## 4.1 Reproduction

Le tableau 1 compare les valeurs publiées aux nôtres. Le résultat principal est la grille v1, en intra-sujet. Le tableau donne la moyenne, l'écart-type et l'intervalle de confiance pour nos valeurs.

**Tableau 1 – Reproduction, SVR, 23 participants (moyenne ± écart-type [IC 95 %]).**

| Modalité | Article COR / RMSE | v1 COR | v1 RMSE | v2 COR (sensibilité) | v2 RMSE (sensibilité) |
| --- | --- | --- | --- | --- | --- |
| EOG frontal | 0,78 / 0,12 | 0,764 ± 0,193 [0,680 ; 0,835] | 0,126 ± 0,041 [0,110 ; 0,143] | 0,747 ± 0,228 | 0,129 ± 0,043 |
| EEG postérieur 2 Hz | 0,70 / 0,13 | 0,647 ± 0,240 [0,549 ; 0,740] | 0,152 ± 0,038 [0,138 ; 0,167] | 0,545 ± 0,351 | 0,159 ± 0,052 |
| EEG frontal 2 Hz | 0,65 / 0,15 | 0,613 ± 0,265 [0,505 ; 0,715] | 0,151 ± 0,038 [0,137 ; 0,167] | 0,571 ± 0,300 | 0,159 ± 0,038 |
| **Fusion frontale (SVR)** | **0,83 / 0,10** | **0,775 ± 0,212 [0,683 ; 0,856]** | **0,117 ± 0,030 [0,106 ; 0,129]** | 0,732 ± 0,281 | 0,126 ± 0,038 |
| Fusion, 5 bandes (exploratoire) | non publié | 0,804 ± 0,168 [0,731 ; 0,863] | 0,116 ± 0,032 [0,104 ; 0,129] | 0,748 ± 0,244 | 0,126 ± 0,036 |

Source : `results/grille_v1/tableau_principal.csv` et `results/tableau_principal.csv`. Les valeurs de l'article sont celles du tableau 2 et du tableau 3 (p. 9), et du texte p. 11. Pour l'EOG, l'article donne 0,7773 ± 0,1745 et 0,1188 ± 0,0391 ; nous arrondissons à deux décimales dans le texte. Le modèle de régression ridge atteint 0,792 de COR sur la fusion, en v1.

La figure 3 montre les mêmes chiffres. Les écarts en COR sont modestes : de 0,02 à 0,06 selon la modalité. Ils restent du même ordre que l'incertitude sur 23 participants. La fusion fait exception : nous restons en dessous de l'article, avec 0,775 contre 0,83.

![Figure 3 – Corrélation COR de l'article (losanges) et de notre reproduction en v1 (cercles avec IC 95 %) et v2 (croix).](../figures/fig01_article_vs_reproduction.png){width=11.0cm}

## 4.2 Comparaisons appariées

Le tableau 2 répond à la question centrale : l'EEG ajoute-t-il quelque chose à l'EOG ? Chaque comparaison porte sur les mêmes 23 participants.

**Tableau 2 – Comparaisons appariées, grille v1, intra-sujet (test de Wilcoxon, correction de Holm).**

| Comparaison | Métrique | Différence moyenne | Participants où le premier est meilleur | p Holm |
| --- | --- | --- | --- | --- |
| EEG frontal − EOG | COR | −0,152 | 4 / 23 | 0,004 |
| EEG frontal − EOG | RMSE | +0,025 | 5 / 23 | 0,022 |
| Fusion − EOG | COR | +0,011 | 14 / 23 | 0,30 |
| Fusion − EOG | RMSE | −0,009 | 15 / 23 | 0,14 |
| Fusion − EEG frontal | COR | +0,162 | 21 / 23 | 0,0001 |
| Fusion − EEG frontal | RMSE | −0,034 | 18 / 23 | 0,0004 |
| EEG postérieur − EOG | COR | −0,117 | 6 / 23 | 0,013 |

Source : `results/grille_v1/comparaisons_appariees.csv`.

La conclusion est nette. L'EEG seul est significativement moins bon que l'EOG seul. La fusion améliore fortement l'EEG seul, mais elle n'améliore pas significativement l'EOG seul (figure 4, partie haute). Le gain de 0,011 en COR n'est pas significatif après correction.

![Figure 4 – Comparaisons appariées par participant. Haut : intra-sujet (grille v1). Bas : inter-sujets (LOSO). Chaque trait relie un participant entre les trois modalités ; le trait noir est la moyenne.](../figures/fig03_comparaisons_appariees.png){width=11.0cm}

## 4.3 Écarts avec l'article et leurs causes

Plusieurs causes expliquent les écarts, sans qu'elles soient toutes mesurées.

**La grille de réglage.** La v1 se rapproche de l'article pour la fusion (0,775 contre 0,83). La v2 l'éloigne (0,732). Les hyperparamètres choisis par la validation interne sont souvent sur les bords de la grille (figure 5). En v1, le gamma vaut 0,001, la plus petite valeur, dans 41 plis sur 45. La SVR se comporte donc presque comme un modèle linéaire, et le noyau RBF apporte peu. C'est un diagnostic sur trois participants seulement. Il ne prouve pas la cause de l'écart.

**La métrique.** Le RMSE calculé sur les 885 prédictions concaténées est plus élevé que la moyenne des RMSE par pli, d'environ 0,01 (figure 6). Pour la fusion, cela ramène la valeur de 0,117 à 0,108, plus près de 0,10. Mais le manuscrit ne précise pas comment il agrège, donc nous ne pouvons pas trancher.

**Les sessions.** L'article parle de cinq sessions sans préciser si elles sont contiguës. Nous avons pris des blocs contigus, comme le demandait la fiche. Une autre découpe pourrait changer les résultats (section 5).

**Le lissage.** Les features EEG fournies sont lissées (`movingAve`), ce que l'article ne mentionne pas. L'effet est traité en section 5.

**Les canaux.** Le jeu de données n'a pas CPZ. Il ne fournit donc que onze canaux postérieurs sur douze. Nous ne pouvons pas isoler cet effet.

**La CCRF.** Notre approximation causale, qui lisse les prédictions passées sur sept fenêtres, dégrade légèrement la COR, de 0,013 pour l'EOG et de 0,015 pour la fusion, avec p Holm ≤ 0,003 (figure 7). Le lissage introduit un retard : la prédiction répond plus lentement aux changements. CCRF exploite la séquence dans les deux sens, ce que notre version ne peut pas faire. Nous n'avons pas reproduit CCRF ni CCNF.

![Figure 5 – Hyperparamètres choisis à chaque pli (3 participants, 5 plis). Chaque barre compte les plis. En v1, C vaut 10 dans 21 plis sur 45 et gamma vaut 0,001 dans 41 plis sur 45.](../figures/fig07_hyperparametres.png){width=11.0cm}

![Figure 6 – Effet du choix de métrique sur le RMSE moyen (grille v1). Le RMSE concaténé est environ 0,01 plus élevé que la moyenne des RMSE par pli.](../figures/fig08_effet_metrique.png){width=9.3cm}

![Figure 7 – Corrélation moyenne de la SVR brute (●) et de la SVR lissée sur sept fenêtres passées (×), grille v1.](../figures/fig06_lissage_causal.png){width=11.0cm}

# 5. Faiblesse testée

Nous testons deux points faibles du protocole. Le premier est le découpage des fenêtres. Le second est le lissage des features. Le premier est le plus important.

## 5.1 Découpage aléatoire contre blocs contigus

Nous refaisons la validation en tirant les cinq plis au hasard parmi les 885 fenêtres, au lieu de blocs contigus. Le réglage interne reste contigu dans les deux cas. Seul le découpage externe change. Les mêmes 23 participants et les mêmes modalités sont utilisés.

**Tableau 3 – Découpage contigu contre aléatoire, grille v1 (moyenne ± écart-type sur 23 participants).**

| Modalité | COR contigu | COR aléatoire | Δ COR [IC 95 %] | RMSE contigu | RMSE aléatoire | Δ RMSE [IC 95 %] |
| --- | --- | --- | --- | --- | --- | --- |
| EOG frontal | 0,764 ± 0,193 | 0,945 ± 0,036 | +0,181 [+0,121 ; +0,252] | 0,126 ± 0,041 | 0,066 ± 0,015 | −0,061 [−0,074 ; −0,048] |
| EEG frontal 2 Hz | 0,613 ± 0,265 | 0,889 ± 0,070 | +0,277 [+0,190 ; +0,367] | 0,151 ± 0,038 | 0,092 ± 0,029 | −0,059 [−0,070 ; −0,048] |
| Fusion frontale | 0,775 ± 0,212 | 0,952 ± 0,030 | +0,177 [+0,108 ; +0,258] | 0,117 ± 0,030 | 0,064 ± 0,012 | −0,053 [−0,063 ; −0,044] |

Source : `results/decoupage_comparaisons.csv`. Les trois différences sont significatives. Pour les six comparaisons, la correction de Holm donne p < 0,001.

Le découpage aléatoire gonfle la COR de 0,18 à 0,28 selon la modalité, et divise le RMSE par deux environ (figure 8). Ce résultat est une preuve chiffrée de fuite : une fenêtre et ses voisines se retrouvent dans l'apprentissage et dans le test. L'autocorrélation élevée de la section 2 rend cet effet attendu. Le découpage contigu est donc indispensable.

![Figure 8 – Découpage contigu (protocole) contre aléatoire (fuite), par participant. Haut : COR. Bas : RMSE.](../figures/fig04_decoupage_aleatoire.png){width=12.8cm}

## 5.2 Lissage des features : movingAve et LDS

Les features EEG existent en deux variantes lissées, `movingAve` et `LDS`. Nous avons d'abord cherché l'alignement temporel de chaque variante. Pour cela, nous avons calculé une proxy de la densité d'entropie à partir des signaux bruts, sur 8 secondes, pour trois participants. Nous avons ensuite cherché le décalage qui maximise la corrélation avec la feature lissée.

Le résultat est clair. `movingAve` atteint son maximum à −3 fenêtres (r = 0,599, contre 0,536 à zéro). Sa valeur à l'instant t résume donc les fenêtres passées : il s'agit d'une moyenne causale sur sept fenêtres. `LDS` atteint son maximum à zéro (r = 0,573) : il est centré et utilise donc des fenêtres futures (figure 9).

Nous avons ensuite comparé les deux variantes en prédiction. Le tableau ci-dessous donne les résultats en SVR v1.

**Tableau 4 – Impact de la variante de lissage (SVR v1, 23 participants).**

| Modalité | COR movingAve | COR LDS | p Holm (COR) | RMSE movingAve | RMSE LDS | p Holm (RMSE) |
| --- | --- | --- | --- | --- | --- | --- |
| EEG frontal 2 Hz | 0,613 | 0,633 | 0,34 | 0,151 | 0,147 | 0,34 |
| Fusion frontale | 0,775 | 0,784 | 0,38 | 0,117 | 0,115 | 0,34 |

Source : `results/lissage_impact.csv`. Les p-values sont corrigées par Holm sur les quatre comparaisons. Aucune n'est significative.

LDS donne des scores un peu plus élevés, mais la différence n'est pas significative. Nous ne pouvons pas conclure que l'utilisation du futur gonfle les scores. En revanche, LDS introduit une dépendance entre le bloc de test et ses voisins d'apprentissage. Nous gardons donc `movingAve`, comme décidé avant les calculs. Les features non lissées ne sont pas fournies : cette comparaison n'est pas possible avec ces données.

![Figure 9 – Corrélation entre la feature lissée et le signal brut, en fonction du décalage. Le maximum de movingAve est avant l'instant courant ; celui de LDS est à zéro.](../figures/fig05_lissage_alignement.png){width=10.2cm}

# 6. Extension : validation inter-sujets

## 6.1 Hypothèses et protocole

En pratique, un système doit souvent prédire pour une personne nouvelle, sans calibration. Nous fixons donc avant calcul deux hypothèses. H1 : en inter-sujets, l'EOG seul reste meilleur que l'EEG seul. H2 : la fusion n'apporte pas de gain significatif sur l'EOG seul.

Le protocole est un leave-one-subject-out. Pour chaque participant testé, le modèle est appris sur les 22 autres, en entier. Le réglage interne groupe les données par participant, de sorte qu'un même participant n'apparaît jamais dans deux groupes. La grille est la v1.

## 6.2 Résultats

**Tableau 5 – Validation inter-sujets (LOSO), 23 participants testés, et comparaisons appariées.**

| Modalité | COR (moyenne ± écart-type) [IC 95 %] | RMSE (moyenne ± écart-type) [IC 95 %] |
| --- | --- | --- |
| EOG frontal | 0,789 ± 0,248 [0,672 ; 0,870] | 0,154 ± 0,065 [0,129 ; 0,182] |
| EEG frontal 2 Hz | 0,532 ± 0,387 [0,368 ; 0,676] | 0,248 ± 0,117 [0,203 ; 0,296] |
| Fusion frontale | 0,810 ± 0,208 [0,717 ; 0,879] | 0,188 ± 0,104 [0,151 ; 0,232] |

| Comparaison | Métrique | Différence moyenne | p Holm | Verdict |
| --- | --- | --- | --- | --- |
| EEG frontal − EOG (H1) | COR | −0,257 | 0,0002 | H1 confirmée |
| Fusion − EOG (H2) | COR | +0,021 | 0,80 | H2 confirmée |
| Fusion − EOG | RMSE | +0,034 | 0,030 | **Exploratoire** : fusion moins bonne |
| Fusion − EEG frontal | COR | +0,278 | < 0,001 | Information |
| Fusion − EEG frontal | RMSE | −0,061 | 0,018 | Information |

Source : `results/extension_resume.csv` et `results/extension_comparaisons.csv`. Les p-values sont corrigées par Holm sur les trois comparaisons de chaque métrique.

**H1 est confirmée.** En inter-sujets, l'EEG frontal est nettement moins bon que l'EOG, en COR comme en RMSE. Le signal oculaire se transfère beaucoup mieux d'une personne à l'autre (figure 10, et partie basse de la figure 4).

**H2 est confirmée pour la COR.** La fusion ne fait pas significativement mieux que l'EOG seul. La COR moyenne de la fusion est tout de même un peu plus élevée (0,810 contre 0,789). Mais la fusion n'est meilleure que pour 10 participants sur 23. La moyenne est tirée par quelques cas.

**Un résultat non prévu, présenté comme exploratoire.** Pour le RMSE, la fusion est significativement moins bonne que l'EOG seul (p Holm = 0,030). La règle de décision ne portait que sur la COR, et ce constat n'était donc pas prévu. Il suggère que l'EEG dégrade l'erreur absolue sur certains participants. Nous ne l'avons pas étudié plus loin.

![Figure 10 – Intra-sujet (v1, cercles pleins) contre inter-sujets (carrés creux), moyenne et IC 95 %. Le RMSE de la fusion en inter-sujets est exploratoire.](../figures/fig02_intra_vs_loso.png){width=11.0cm}

# 7. Limites

- **Taille de l'échantillon.** Nous avons 23 participants. Un test non significatif ne prouve pas l'absence d'effet. La puissance est limitée, surtout pour les petits écarts.
- **Features fournies.** Nous n'avons pas recalculé les features à partir des signaux bruts. Les étapes exactes de l'article ne sont pas toutes décrites, donc une différence de traitement reste possible.
- **Grille de l'article inconnue.** Notre grille v1 est un choix. Les hyperparamètres tombent souvent sur ses bords.
- **CCRF et CCNF non reproduits.** Notre approximation causale n'a pas accès aux fenêtres futures.
- **Fusion 5 bandes.** Son score de 0,80 en intra-sujet est exploratoire : il n'était pas prévu. Nous ne le présentons pas comme résultat principal.
- **Durées de calcul.** Deux durées enregistrées ne sont pas fiables : elles incluent des interruptions de la machine (annexe).

# 8. Conclusion

Dans nos données, le PERCLOS se prédit surtout à partir des signaux oculaires frontaux. L'EOG frontal seul atteint une COR moyenne de 0,76 en intra-sujet et de 0,79 en inter-sujets. L'EEG frontal seul fait nettement moins bien. Ajouter l'EEG ne donne pas de gain significatif sur la COR, ni en intra-sujet ni en inter-sujets.

Notre reproduction de la fusion reste en dessous de l'article (0,775 contre 0,83). Plusieurs causes sont identifiées : la grille, la métrique, le lissage, les canaux et les sessions. Toutes ne sont pas mesurées.

La leçon la plus forte concerne le protocole. Un découpage aléatoire des fenêtres gonfle la COR de 0,18 à 0,28. Ce gain n'a rien de réel : il vient de la fuite entre fenêtres voisines. Un tel protocole donnerait des chiffres flatteurs mais faux.

# Annexe de reproductibilité

## A.1 Environnement

Le calcul a été fait sous Windows 11 Pro, sur un processeur à 8 cœurs, sans GPU. Python est en version 3.11.9. Les versions des bibliothèques sont les suivantes : numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.1, pandas 3.1.1, matplotlib 3.11.2 et h5py 3.16.0. Ces versions sont enregistrées dans les fichiers `results/**/meta_*.json`.

## A.2 Graines et déterminisme

La graine est fixée à 42 (`configs/config.json`). Elle sert aux bootstraps et aux découpages aléatoires. Les SVR et les régressions ridge sont déterministes pour des données et des hyperparamètres donnés. Le réglage parallèle ne change pas les résultats.

## A.3 Commandes principales

Le détail complet est dans `README.md`. Les commandes essentielles sont :

- `python src/verifier_donnees.py` : contrôle des 23 expériences ;
- `python src/baselines.py --modalities <modalités> --grille v1` : résultat principal ;
- `python src/comparaisons.py --dossier results/grille_v1` : tableau et tests appariés ;
- `python src/extension_loso.py --modalites eog eeg_2hz_front eog+eeg` : validation inter-sujets ;
- `python src/make_figures.py` : régénère toutes les figures et le tableau principal, sans réentraîner.

## A.4 Temps de calcul

**Tableau A1 – Durées enregistrées (horloge murale).**

| Calcul | Durée | Remarque |
| --- | --- | --- |
| Baselines v1, EOG | 35 s | |
| Baselines v1, EEG frontal 2 Hz | 62 s | |
| Baselines v1, EEG postérieur 2 Hz | 111 s | |
| Baselines v1, EEG postérieur 5 bandes | 7 060 s | **Non fiable** : interruption probable |
| Baselines v2, EOG | 251 s | |
| Baselines v2, EEG postérieur 2 Hz | 866 s | |
| Baselines v2, EEG frontal 5 bandes | 16 415 s | **Non fiable** : mise en veille vérifiée dans le journal Windows |
| Extension LOSO, EOG | 2 463 s | Somme des 23 plis |
| Extension LOSO, EEG frontal 2 Hz | 5 265 s | Somme des 23 plis |
| Extension LOSO, fusion | 2 063 s | Somme des 23 plis |
| Figures et tableau | 6 s | Mesuré le 30 novembre 2026 |

Deux durées sont signalées comme non fiables. Pour celles-ci, les résultats sont complets (23 participants) et ne sont pas remis en cause. Seule la durée est invalide. Le calcul LOSO s'est déroulé sans interruption.

## A.5 Limites de reproduction

Les features sont celles de SEED-VIG. Les chiffres de notre reproduction peuvent varier selon la version des bibliothèques et l'ordre des opérations flottantes, mais les résultats principaux sont stables.
