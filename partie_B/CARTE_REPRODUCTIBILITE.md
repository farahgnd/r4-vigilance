# Carte de reproductibilité — R4 : Vigilance, EEG et EOG

**Article** : Zheng W.-L. & Lu B.-L. (2017), *A Multimodal Approach to Estimating Vigilance Using EEG and Forehead EOG*, J. Neural Eng. 14(2) 026017 (manuscrit arXiv:1611.08492 fourni).
**Question de la fiche** : une bonne prédiction du PERCLOS vient-elle de l'EEG, ou surtout des signaux oculaires, proches de la cible ?
**Type de reproduction** : fidèle pour la SVR (mêmes données) ; partielle pour CCRF et CCNF (réimplémentés).

---

## 1. Ce que l'article affirme (cible de reproduction)

| Affirmation | Valeur publiée |
|---|---|
| Montage frontal (EOG + EEG frontal), SVR / CCRF / CCNF (p. 11, Fig. 10) | COR/RMSE 0,83/0,10 · 0,84/0,10 · 0,85/0,09 |
| EOG seul, séparation ICA-MINUS / ICA / MINUS (Table 2) | 0,777/0,119 · 0,477/0,158 · 0,719/0,129 |
| EEG postérieur > temporal > frontal ; 2 Hz > 5 bandes (Table 3) | 0,700 · 0,668 · 0,650 (2 Hz) |
| EOG frontal > EEG postérieur ; fusion > modalité seule | Fig. 10, ANOVA |
| Les modèles temporels (CCRF, CCNF) améliorent la SVR | Fig. 10 |

## 2. Disponibilité des ingrédients

| Ingrédient | Statut | Remarque |
|---|---|---|
| Données | ✅ SEED-VIG fourni (accès enseignant) | 23 expériences × 885 fenêtres de 8 s ; caractéristiques EEG/EOG précalculées, PERCLOS, signaux bruts |
| Code des auteurs | ❌ aucun | SVR : scikit-learn ; CCRF/CCNF réimplémentés (numpy/scipy) |
| Protocole d'évaluation | ✅ décrit | 5 sessions contiguës, CV 5 plis, COR sur la concaténation des 5 sessions |
| Hyperparamètres SVR | ⚠️ partiel | « grid search » sur c et g : grille et données de réglage non précisées ; ε non précisé |
| Hyperparamètres CCRF/CCNF | ✅ grilles données | K1 ∈ {10,20,30}, séquences de 7, régularisations 10^[0,1,2] et 10^[−3..0] ; init. et pénalité θ non précisées |
| Lissage des caractéristiques (LDS, moyenne mobile) | ⚠️ non décrit dans l'article | fourni tel quel dans le jeu de données |

**Écarts constatés entre l'article et les données :**
- 21 sujets distincts, pas 23 : les sujets 4 et 5 ont chacun deux expériences (noms de fichiers).
- EEG postérieur : 11 canaux (CPZ absent), pas 12.
- Le Readme indique « canaux 1-5 temporaux » ; les noms de canaux dans `Raw_Data` montrent 1-6 (FT7, FT8, T7, T8, TP7, TP8).

## 3. Environnement

Python 3.11.9, scikit-learn 1.9.1, scipy 1.17.1, numpy 2.3.3, pandas 3.0.3, joblib 1.6.0, matplotlib 3.10.6. CPU uniquement (32 cœurs logiques), Windows 11.
Temps de calcul : étape 1 ≈ 68 min (dont CCNF ≈ 90 %), question 2 ≈ 12 min, extension par sujet ≈ 82 min.

| Script | Rôle |
|---|---|
| `reproduce_zheng2017.py` | Étape 1 : Tables 2, 3 et Figure 10 (SVR, CCRF, CCNF) |
| `crf_models.py` | Implémentation CCRF et CCNF (gradients analytiques vérifiés numériquement) |
| `plot_figure10.py` | Figure 10 reproduite |
| `raw_de.py` | Recalcul de la DE sans lissage depuis `Raw_Data` |
| `identify_smoothing.py` | Identification du lissage fourni (LDS centré, moyenne mobile causale) |
| `question2.py`, `plot_question2.py` | Étape 2 : apport de l'EEG, fuites |
| `extension3_loso.py` | Étape 3 : validation par sujet |
| `bonus_eog_circularity.py`, `bonus_figures_9_12.py` | Bonus : analyse des caractéristiques EOG ; Figures 9 et 12 |
| `run_all.py`, `requirements.txt`, `README.md` | Relance complète en une commande, versions figées |

**Choix de mise en œuvre (non spécifiés par l'article)** : SVR RBF, C ∈ 2^{−3..7}, γ = 2^{−5..1}/d, ε = 0,01, standardisation apprise sur l'entraînement ; caractéristiques EEG `de_LDS` ; EOG `features_table_icav_minh` (= ICA-MINUS) ; réglage des hyperparamètres en validation interne leave-one-session-out sur les 4 sessions d'entraînement (« nested ») ; CCRF entraîné sur des prédictions SVR hors-pli ; CCNF : pénalité θ = 10⁻², 300 itérations L-BFGS-B, initialisation aléatoire fixe.

## 4. Résultats reproduits (moyenne sur 23 expériences)

### Montage frontal (résultat principal)

| Modèle | Article COR / RMSE | Reproduction (nested) | Reproduction (oracle*) |
|---|---|---|---|
| SVR | 0,83 / 0,10 | 0,796 / 0,110 | 0,886 / 0,088 |
| CCRF | 0,84 / 0,10 | 0,803 / 0,107 | — |
| CCNF | 0,85 / 0,09 | 0,831 / 0,106 | — |

\* oracle = hyperparamètres choisis a posteriori sur le test de chaque expérience (optimiste, pour encadrer).

### Tables 2 et 3 (SVR)

| Configuration | Article | Reproduction | Verdict |
|---|---|---|---|
| EOG ICA-MINUS | 0,777 / 0,119 | 0,771 / 0,126 | ✅ |
| EOG MINUS | 0,719 / 0,129 | 0,766 / 0,125 | ≈ |
| EOG ICA | 0,477 / 0,158 | 0,783 / 0,121 | ❌ |
| EEG postérieur 2 Hz / 5 bandes | 0,700 / 0,681 | 0,657 / 0,679 | ≈ |
| EEG temporal 2 Hz / 5 bandes | 0,668 / 0,641 | 0,641 / 0,660 | ≈ |
| EEG frontal 2 Hz / 5 bandes | 0,650 / 0,575 | 0,633 / 0,626 | ≈ |
| Fusion EOG + postérieur / temporal / frontal (SVR) | Fig. 10 (frontal meilleur) | 0,810 / 0,821 / 0,796 | ≈ (temporal meilleur) |

### Verdict de reproduction

- **Reproduit** : ordre de grandeur des résultats (écart 0,02–0,04 en COR, ≈ 0,01 en RMSE) ; EOG > EEG ; fusion > EEG seul ; SVR < CCRF < CCNF au montage frontal ; écart-type plus faible avec CCNF (0,13 vs 0,20).
- **Non reproduit** : faiblesse de la séparation ICA (Table 2) ; supériorité du 2 Hz sur les 5 bandes ; fusion frontale meilleure que les autres fusions.
- **Explication probable de l'écart** : le réglage des hyperparamètres n'est pas décrit ; les valeurs publiées se situent entre un réglage honnête (0,80) et un réglage sur le test (0,89). Les caractéristiques EOG publiques diffèrent peut-être de celles de l'article.

## 5. Vérifications (étape 2)

**Apport de l'EEG face à la baseline EOG seule** (Wilcoxon apparié, 23 expériences, mêmes plis)

| Comparaison | ΔCOR | Fusion meilleure | p |
|---|---|---|---|
| Fusion EOG+frontal vs EOG (SVR) | +0,025 | 15/23 | 0,23 |
| Fusion EOG+postérieur vs EOG (SVR) | +0,039 | 16/23 | 0,06 |
| Fusion EOG+temporal vs EOG (SVR) | +0,050 | 17/23 | 0,04 |
| Fusion EOG+frontal vs EOG (CCNF) | +0,053 | 16/23 | 0,08 |
| Fusion vs fusion avec EEG décalé de 442 fenêtres | +0,125 | 21/23 | < 0,001 |

→ L'EEG porte une information réelle (le contrôle décalé dégrade la performance), mais largement redondante avec l'EOG : gain faible et rarement significatif. Le gain est concentré sur les expériences où l'EOG échoue (corrélation gain / COR de l'EOG : ρ = −0,40 à −0,78). L'EOG est mesuré sur les yeux, comme la cible PERCLOS : sa supériorité est attendue.

**Fuites d'information entre plis** (SVR, EEG postérieur 2 Hz)

| Test | Résultat | Conclusion |
|---|---|---|
| Nature du lissage fourni (DE recalculée depuis `Raw_Data`, `identify_smoothing.py`) | `de_movingAve` ≈ moyenne mobile **causale** de 7 fenêtres (r = 0,90, contre 0,79 au mieux en centré) ; `de_LDS` ≈ lissage **non causal** centré de 9 fenêtres (r = 0,82, contre 0,73 au mieux en causal) | Le LDS utilise le futur : inapplicable en temps réel |
| Lissage centré sur toute la session vs dans chaque session | ΔCOR = +0,01 | Fuite par le lissage : négligeable |
| LDS fourni vs lissage causal recalculé | ΔCOR = +0,02 (EEG, p = 0,13) ; −0,01 (fusion, p = 0,33) | Un lissage causal fait aussi bien |
| Plis aléatoires au lieu de contigus | COR ≈ 0,99 pour toutes les modalités | Fuite massive par autocorrélation ; le découpage contigu de l'article est indispensable |
| Purge de 50 fenêtres (400 s) de chaque côté du pli test | COR : fusion 0,81 → 0,69 ; EOG 0,79 → 0,66 ; EEG 0,71 → 0,52 (p < 0,001) ; même baisse avec la DE brute non lissée | « Effet de proximité » : le modèle profite des minutes voisines ; les scores publiés sont optimistes pour la généralisation dans le temps |

## 6. Extension (étape 3) : validation par sujet

**Protocole** : leave-one-subject-out sur 21 sujets (les deux expériences des sujets 4 et 5 sont testées ensemble) ; réglage de (C, γ) en validation interne groupée par sujets (GroupKFold, 3 groupes) ; SVR entraînée sur les 20 autres sujets (sous-échantillonnage ×3, justifié par l'autocorrélation de 0,97 entre fenêtres voisines). Deux normalisations : **globale** (standardisation apprise sur les sujets d'entraînement) et **par expérience** (z-score de chaque caractéristique dans chaque séance, sans étiquette mais avec les statistiques de toute la séance testée). Baseline triviale : prédire la moyenne du PERCLOS d'entraînement (RMSE = 0,254).

| Configuration (SVR) | Intra-séance (étape 1) COR / RMSE | Par sujet, norm. globale | Par sujet, norm. par expérience |
|---|---|---|---|
| EOG | 0,771 / 0,126 | 0,790 / 0,152 | 0,777 / 0,182 |
| EEG postérieur | 0,657 / 0,145 | 0,623 / **0,246** | 0,627 / 0,215 |
| EEG frontal | 0,633 / 0,151 | 0,589 / 0,231 | 0,623 / 0,213 |
| Fusion EOG + postérieur | 0,810 / 0,110 | 0,865 / 0,163 | 0,825 / 0,170 |
| Fusion EOG + frontal | 0,796 / 0,110 | 0,770 / 0,193 | 0,824 / 0,174 |
| *Baseline « moyenne »* | — | — / 0,254 | — / 0,254 |

**Constats**
- **La corrélation se maintient sur un nouveau sujet** (aucune différence significative avec l'intra-séance, p ≥ 0,07) : le modèle suit bien les **variations** de vigilance d'un conducteur jamais vu.
- **La RMSE se dégrade nettement et de façon significative** (+0,03 à +0,10, p < 0,01 pour toutes les configurations sauf l'EOG en normalisation globale) : le modèle se trompe sur le **niveau absolu** de PERCLOS propre à chaque sujet. Pour l'EEG postérieur seul, la RMSE (0,246) est **presque celle de la baseline triviale** (0,254) : sans calibration, l'EEG seul ne donne pas un niveau de vigilance utilisable chez un nouveau sujet.
- La COR est insensible à un décalage ou à un changement d'échelle des prédictions. **Rapporter la COR seule surestime donc la transférabilité** ; le couple COR/RMSE demandé par la fiche est indispensable.
- **EOG > EEG reste net** entre sujets (ΔCOR +0,15 à +0,20, 18–19 sujets sur 23, p < 0,02). La fusion n'apporte un gain significatif sur l'EOG que pour le montage frontal normalisé par expérience (ΔCOR +0,047, p = 0,048) ; en normalisation globale, ajouter l'EEG frontal **dégrade** la RMSE (+0,041, p < 0,001).
- La normalisation par expérience réduit la variabilité entre sujets (écarts-types plus faibles) et améliore l'EEG, mais elle utilise les statistiques de toute la séance testée : en usage réel, il faudrait une période de calibration au début de la conduite.

**Limites de l'extension** : grille réduite (3×3), sous-échantillonnage ×3 et validation interne à 3 groupes pour tenir dans le temps de calcul ; SVR seulement (pas de CCRF/CCNF).

## 7. Compléments (bonus)

### 7.1 L'EOG est-il « proche de la cible » ?

Le PERCLOS mesure la fermeture des yeux ; les caractéristiques EOG décrivent clignements et saccades. Corrélation de Spearman de chaque caractéristique avec le PERCLOS, puis SVR sur les k meilleures (classement fait sur l'entraînement de chaque pli seulement ; C et γ fixés).

| Caractéristiques utilisées | COR moyenne |
|---|---|
| 1 caractéristique EOG | 0,624 |
| 5 caractéristiques EOG | 0,720 |
| 36 caractéristiques EOG | 0,823 |
| clignements seuls (18) / saccades seules (18) | 0,669 / 0,785 |
| *EEG postérieur, 85 caractéristiques* | *0,718* |

- Les caractéristiques les plus liées au PERCLOS sont l'amplitude moyenne, la fréquence et la durée des clignements, mais aussi la variabilité et la fréquence des saccades (|ρ| ≈ 0,60–0,64, toujours négatif : plus le sujet est somnolent, moins il cligne et bouge les yeux de façon détectable).
- **Une seule caractéristique EOG (0,62) ou cinq (0,72) font aussi bien que les 85 caractéristiques EEG (0,72)** (différence non significative, Wilcoxon p = 0,30 et p = 0,82).
- L'hypothèse d'une « copie » de la cible n'est **pas confirmée telle quelle** : l'information est répartie sur les clignements **et** les saccades, et il faut l'ensemble des 36 caractéristiques pour atteindre 0,82. L'avantage de l'EOG vient donc d'une mesure directe du comportement oculaire, proche de ce que mesure l'oculomètre, plutôt que d'une seule variable redondante.

### 7.2 Reproduction de la Figure 9 (motifs neuronaux)

DE 5 bandes (`de_LDS`), différence somnolent (PERCLOS > 0,7) − éveillé (< 0,35) après centrage-réduction par expérience, 19 expériences ayant les deux états, test t, FDR 5 %.

| Bande | Électrodes significatives | Sens | Article |
|---|---|---|---|
| thêta | 16/17 | ↑ (max pariéto-occipital, +1,4 à +1,5) | ↑ pariétal ✅ |
| alpha | 17/17 | ↑ (max pariéto-occipital, +1,4 à +1,5) | ↑ pariétal ✅ |
| gamma | 11/17 | ↓ (max temporal, −0,9 à −1,2 ; postérieur −0,3 à −0,5) | ↓ temporal ✅ |
| delta / bêta | 0/17 / 2/17 | ≈ 0 | — |

→ **Figure 9 reproduite** : les trois affirmations neurophysiologiques de l'article sont retrouvées et significatives.

### 7.3 Reproduction de la Figure 12 (matrices de confusion)

Prédictions SVR de l'étape 1 discrétisées en 3 classes (seuils 0,35 et 0,7), matrices normalisées par ligne puis moyennées sur les expériences.

| Classe réelle | EOG : reproduction / article | EEG postérieur : reproduction / article |
|---|---|---|
| éveillé | 0,67 / 0,77 | 0,49 / 0,65 |
| fatigué | 0,76 / 0,84 | 0,70 / 0,88 |
| somnolent | 0,61 / 0,76 | 0,43 / 0,72 |

- ✅ L'EOG reconnaît mieux que l'EEG les états éveillé et somnolent ; les confusions se font surtout avec la classe voisine « fatigué », presque jamais entre éveillé et somnolent.
- ❌ L'avantage de l'EEG sur la classe « fatigué » (88 % contre 84 % dans l'article) n'est pas retrouvé : l'EOG est meilleur sur les trois classes.
- Toutes les valeurs sont plus basses que dans l'article (−0,08 à −0,29), cohérent avec un réglage d'hyperparamètres plus strict (section 4).

### 7.4 Reproductibilité de ce travail

Un `README.md`, un `requirements.txt` (versions figées) et `run_all.py` relancent l'ensemble en une commande ; graines fixées ; reprise automatique de l'étape 3 après interruption. Contrairement à l'article, le code et les choix non spécifiés sont donc disponibles.

## 8. Bilan

| Critère | Évaluation |
|---|---|
| Données disponibles | ✅ (avec écarts mineurs de description) |
| Code disponible | ❌ |
| Protocole suffisamment décrit | ⚠️ (réglage des hyperparamètres, lissage) |
| Résultat principal reproduit | ✅ à 0,02–0,04 près ; classement des modèles retrouvé |
| Résultats secondaires reproduits | ⚠️ partiellement (Table 2 ICA, 2 Hz vs 5 bandes) |
| Validité de l'évaluation | ⚠️ intra-séance, optimiste (effet de proximité) ; lissage non causal |
| Généralisation à un nouveau sujet | ⚠️ tendance conservée (COR), niveau absolu dégradé (RMSE) |
| Autres affirmations (Fig. 9, Fig. 12) | ✅ Fig. 9 reproduite ; ⚠️ Fig. 12 en partie (EOG > EEG retrouvé, avantage EEG sur « fatigué » non retrouvé) |

**Réponse à la question de la fiche** : la bonne prédiction du PERCLOS vient **surtout des signaux oculaires**. L'EEG seul prédit moins bien (0,63–0,66 contre 0,77 en intra-séance) et n'ajoute qu'un gain faible et peu significatif à l'EOG, sauf pour les sujets dont l'EOG est peu informatif. Entre sujets, l'écart se creuse : sans calibration, l'EEG seul ne fait guère mieux que prédire la moyenne en RMSE, alors que l'EOG reste informatif.
