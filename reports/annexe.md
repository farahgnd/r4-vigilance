# Annexe de reproductibilité – R4

Ce document rassemble ce qu'il faut pour refaire le travail : environnement, graines, commandes, durées réelles et anomalies. Le détail scientifique est dans `protocole.md`, `ecarts.md` et `extension.md`.

## 1. Environnement

| Élément | Valeur (mesurée) |
| --- | --- |
| Système | Windows 11 Pro 10.0.26300 |
| Processeur | 8 cœurs logiques (CPU seulement, pas de GPU) |
| Python | 3.11.9 (CPython, installé depuis python.org) |
| numpy | 2.4.6 |
| scipy | 1.17.1 |
| scikit-learn | 1.9.1 |
| pandas | 3.1.1 |
| matplotlib | 3.11.2 |
| h5py | 3.16.0 |

Les versions des bibliothèques sont enregistrées dans chaque `results/**/meta_*.json` (champs `python`, `numpy`, `scikit-learn`, `pandas`).

Installation (PowerShell, depuis la racine du dépôt) :

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` ne fixe pas les versions : les versions ci-dessus sont celles installées le 2026-11-17. Une réinstallation ultérieure peut donner des versions différentes ; dans ce cas, relancer `make_figures.py` ne modifie pas les résultats, qui sont déjà sauvegardés.

## 2. Données

- SEED-VIG : 23 expériences, 885 fenêtres de 8 s chacune. Téléchargé et extrait dans `C:/Users/WIN11/Downloads/SEED-VIG/SEED-VIG` (≈ 3 Go), hors du dépôt, non redistribué.
- Contrôle : `python src/verifier_donnees.py` → `results/inventaire.csv` (885 fenêtres pour les 23 expériences, aucune valeur manquante, PERCLOS dans [0,0221 ; 1,0000]).

## 3. Graines et déterminisme

- Graine : **42** (`configs/config.json`, champ `seed`) ; utilisée pour les bootstraps (`numpy.random.default_rng(42)`) et pour les découpages aléatoires (`KFold(shuffle=True, random_state=42)`).
- Les SVR et Ridge sont déterministes pour des données et des hyperparamètres donnés. Les découpages contigus n'utilisent pas de tirage.
- Le réglage parallèle (`n_jobs=-1`) ne change pas les résultats : il ne modifie que l'ordre d'exécution.

## 4. Commandes et durées

Durées : **réelles**, lues dans les métadonnées (`temps_s`, horloge murale) ou mesurées à la main. Les lignes marquées « non chronométré » n'ont pas de durée enregistrée.

| Étape | Commande | Durée | Sorties |
| --- | --- | --- | --- |
| Contrôle des données | `python src/verifier_donnees.py` | non chronométré | `results/inventaire.csv` |
| Baselines v1 (9 modalités) | `python src/baselines.py --modalities <m> --grille v1` | 35 s à 111 s ; voir anomalie 5.1 | `results/grille_v1/` |
| Baselines v2 (9 modalités) | `python src/baselines.py --modalities <m> --grille v2` | 252 s à 866 s ; voir anomalie 5.2 | `results/` |
| Comparaisons | `python src/comparaisons.py [--dossier …]` | < 10 s | `tableau_principal.csv`, `comparaisons_appariees.csv` |
| Lissage causal | `python src/lissage_causal.py` | < 10 s | `results/grille_v1/lissage_causal_*.csv` |
| Effet de métrique | `python src/effet_metrique.py` | < 10 s | `results/effet_metrique.csv` |
| Découpage aléatoire | `python src/decoupage.py` | non chronométré (≈ 3 min) | `results/decoupage_*.csv` |
| Lissage movingAve / LDS | `python src/lissage_test.py` | non chronométré | `results/lissage_*.csv` |
| Hyperparamètres (3 sujets) | `python src/hyperparametres.py` | non chronométré | `results/hyperparametres_3sujets.csv` |
| Extension LOSO (69 plis) | `python src/extension_loso.py --modalites eog eeg_2hz_front eog+eeg` | 2 h 43 (somme des temps par pli, horloge murale) | `results/loso_par_sujet.csv` |
| Comparaisons LOSO | `python src/extension_comparaisons.py` | < 10 s | `results/extension_*.csv` |
| Tableau principal | `python src/make_table.py` | < 5 s | `reports/tableau_principal.md` |
| Figures | `python src/make_figures.py` | **5,8 s** (mesuré le 2026-11-30) | `figures/*.png` |

Durées LOSO par modalité (somme des temps par pli, horloge murale) : EOG 2 463 s ; EEG frontal 2 Hz 5 265 s ; fusion frontale 2 063 s. Un pli prend environ 90 s (fusion) à 230 s (EEG frontal).

## 5. Anomalies de temps, signalées et non corrigées

Trois durées enregistrées ne sont **pas fiables** comme durées de calcul :

### 5.1. Grille v1, `eeg_5b_post` : 7 059,8 s

Valeur enregistrée dans `results/grille_v1/meta_eeg_5b_post.json`. La même modalité en v2 prend 332 s, et les autres modalités v1 prennent entre 35 et 111 s. L'écart est d'un ordre de grandeur. Hypothèse : interruption de la machine pendant le calcul, qui fait partie de l'horloge murale. **Non vérifié** dans le journal d'événements pour cette date ; le résultat (fichier complet, 23 sujets) n'est pas remis en cause, seule la durée l'est.

### 5.2. Grille v2, `eeg_5b_front` : 16 415,2 s

Valeur enregistrée dans `results/meta_eeg_5b_front.json`. Le journal d'événements Windows le confirme pour la nuit du 20 novembre :

- mise en veille (événement Kernel-Power 42) le 20/11/2026 à 19 h 58 min 22 s, reprise (événement 107) à 19 h 58 min 26 s ;
- séquence d'arrêt et de redémarrage vers 21 h 47 (événements Kernel-Power 506/507/566, Power-Troubleshooter 1).

La durée enregistrée est donc une durée d'horloge murale : elle contient ces interruptions. **Le temps de calcul réel n'est pas mesuré.** Le fichier de résultats est complet (23 sujets, 69 lignes) et n'a pas été relancé.

### 5.3. Extension LOSO : pas d'anomalie

Le calcul LOSO s'est déroulé sans interruption entre 13 h 46 et 16 h 29 le 22 novembre. Le total des temps par pli (≈ 9 790 s = 2 h 43) est cohérent avec cette plage. Aucune erreur, exception ni warning dans le journal.

## 6. Ordre d'exécution et états intermédiaires

1. `verifier_donnees.py` (données)
2. `baselines.py` grille v1, puis `comparaisons.py --dossier results/grille_v1` → **résultat principal**
3. `baselines.py` grille v2, puis `comparaisons.py` → sensibilité
4. `lissage_causal.py` (sur v1), `effet_metrique.py`
5. `decoupage.py`, `lissage_test.py`, `hyperparametres.py`
6. `extension_loso.py`, `extension_comparaisons.py`
7. `make_table.py`, `make_figures.py`

Pendant l'étape 2, la grille v1 a été calculée avant la v2 ; les fichiers sont donc rangés dans `results/grille_v1/` après un `git mv`, sans recalcul.

## 7. Modifications du code au cours du projet (traçabilité)

| Commit (date) | Changement | Effet sur les résultats |
| --- | --- | --- |
| `98ad4e1` (2026-11-17) | Protocole écrit avant les calculs | aucun |
| `abdfaea` | `_to_2d` : axe des fenêtres explicite | aucun (même résultat, plus robuste) |
| `c14f2ed` | RMSE sur les 885 prédictions concaténées, sélection des canaux par zone | résultats de la grille v1 |
| `e0d9a14` (2026-11-20) | Amendement : grille SVR élargie | grille v2 seulement |
| `7ec925d` (2026-11-22) | Décision : grille v1 principale | aucun calcul |
| `44bcadb`, `686aafc` | Extension LOSO et comparaisons | extension |

## 8. Limites connues

- Les durées de trois calculs (5.1, 5.2) ne sont pas fiables.
- Les features sont celles fournies par SEED-VIG : elles ne sont pas recalculées depuis les signaux bruts.
- La grille de l'article n'est pas publiée : la nôtre est un choix, documenté.
- Les tests statistiques portent sur 23 sujets ; les résultats non significatifs ne prouvent pas l'absence d'effet.
