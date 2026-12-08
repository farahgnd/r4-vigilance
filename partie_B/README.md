# Partie B : SVR, CCRF et CCNF, lissage et fuites — projet R4

> Ce dossier est la **partie B** du dépôt. La partie A est à la racine (voir le [README principal](../README.md)).
> Les deux parties suivent le même protocole avec des choix différents, et arrivent aux mêmes conclusions.

Reproduction de *A Multimodal Approach to Estimating Vigilance Using EEG and Forehead EOG*
(J. Neural Eng. 14(2) 026017) : estimation continue de la vigilance (PERCLOS) à partir de l'EEG et de l'EOG frontal.

**Le compte rendu complet est dans [CARTE_REPRODUCTIBILITE.md](CARTE_REPRODUCTIBILITE.md).**

## Installation

```bash
python -m pip install -r requirements.txt     # Python 3.11
```

Les données SEED-VIG (accès fourni par l'enseignant, **ne pas redistribuer**, jamais dans Git) sont cherchées
dans `../SEED-VIG/`, c'est-à-dire un dossier `SEED-VIG/` à la racine du dépôt (déjà ignoré par Git) :

```
r4-vigilance/
├── SEED-VIG/                 <- données (EEG_Feature_2Hz, EEG_Feature_5Bands, EOG_Feature, Forehead_EEG,
│                                perclos_labels, Raw_Data)
├── src/, results/, ...       <- partie A
└── partie_B/                 <- ce dossier
```

Ou bien indiquer un autre dossier avec la variable d'environnement `SEED_VIG_DIR`
(PowerShell : `$env:SEED_VIG_DIR = "C:/chemin/vers/SEED-VIG"`).

Ne sont **pas** versionnés (voir `.gitignore`) : `results/raw_de/` (DE recalculée depuis les données brutes) et
`results/*.npz` (prédictions, qui contiennent les labels). `python raw_de.py` et `reproduce_zheng2017.py` les régénèrent.

## Tout relancer

```bash
python run_all.py            # tout (≈ 2 h 45 sur 32 cœurs logiques, CPU seulement)
python run_all.py --fast     # ne recalcule pas les étapes longues déjà faites
python run_all.py --only bonus
```

Les calculs sont parallélisés sur tous les cœurs (joblib). Les graines aléatoires sont fixées (CCNF : `random_state=0`) :
deux exécutions donnent les mêmes chiffres. L'étape 3 met chaque pli en cache (`results/ext3_cache/`) et reprend
là où elle s'est arrêtée en cas d'interruption.

## Scripts

| Étape de la fiche | Script | Durée* | Produit (`results/`) |
|---|---|---|---|
| 1. Reproduire (Tables 2, 3, Fig. 10) | `reproduce_zheng2017.py` | 68 min | `summary_de_LDS.csv`, `per_experiment_de_LDS.csv`, `paired_tests_de_LDS.csv`, `predictions_de_LDS.npz` |
| | `crf_models.py` | — | (module) CCRF et CCNF en numpy/scipy |
| | `plot_figure10.py` | 5 s | `figure10_de_LDS.png` |
| 2. Vérifier (apport EEG, fuites) | `raw_de.py` | 10 s | `raw_de/*.npz` (DE recalculée sans lissage) |
| | `identify_smoothing.py` | 6 s | `smoothing_identification.csv` (LDS = centré 9 fenêtres, movingAve = causal 7) |
| | `question2.py` | 12 min | `q2_summary.csv`, `q2_tests.csv`, `q2_per_experiment.csv` |
| | `plot_question2.py` | 5 s | `figure_question2.png` |
| 3. Étendre (validation par sujet) | `extension3_loso.py` | 82 min | `ext3_summary.csv`, `ext3_tests.csv`, `ext3_loso_per_experiment.csv` |
| Bonus : EOG proche de la cible ? | `bonus_eog_circularity.py` | 1 min | `bonus_eog_*.csv`, `figure_bonus_eog.png` |
| Bonus : Figures 9 et 12 | `bonus_figures_9_12.py` | 5 s | `figure9_reproduite.png`, `figure12_reproduite.png`, `bonus_fig*.csv` |

\* sur un PC à 32 cœurs logiques.

Option utile : `python reproduce_zheng2017.py --quick` (3 expériences, quelques minutes) pour vérifier l'installation.

## Choix principaux (détaillés dans la carte)

- Protocole de l'article : 885 fenêtres de 8 s par expérience, 5 sessions contiguës, validation croisée à 5 plis ;
  COR et RMSE sur la concaténation des 5 sessions, puis moyenne sur les 23 expériences.
- SVR RBF (scikit-learn), hyperparamètres réglés **à l'intérieur** des sessions d'entraînement (nested).
- CCRF et CCNF réimplémentés d'après les équations de l'article (pas de code des auteurs).
- Canaux : 1–6 temporaux, 7–17 postérieurs (vérifié dans `Raw_Data`, le Readme du jeu de données indique 1–5).
