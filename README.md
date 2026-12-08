# R4 – Vigilance : EEG et EOG (Zheng et Lu 2017, SEED-VIG)

Projet ECUE DMI-BCI – EPISEN (UPEC). Groupe : Farah Guendouci, Fatima Zohra Chadli, Erica Pereira Dias Barreto.

Reproduction de : W.-L. Zheng et B.-L. Lu, *A multimodal approach to estimating vigilance using EEG and forehead EOG*, J. Neural Eng. 14 (2017) 026017.

## Organisation du dépôt : deux parties

Le travail a été mené en **deux parties complémentaires**, sur le même protocole (23 expériences, 5 blocs contigus, réglage dans l'entraînement seulement, COR et RMSE sur les 885 prédictions concaténées) mais avec des choix différents. Les deux arrivent aux mêmes conclusions.

| | **Partie A** : racine du dépôt (`src/`, `results/`, `reports/`) | **Partie B** : dossier [`partie_B/`](partie_B/) |
| --- | --- | --- |
| Réalisée par | [noms] | [noms] |
| Caractéristiques EEG | `de_movingAve` (lissage causal) | `de_LDS` (comme l'article) + DE recalculée depuis `Raw_Data` |
| Modèles | SVR, Ridge (repère) | SVR, **CCRF et CCNF** réimplémentés (numpy/scipy) |
| Points forts | Protocole écrit avant calcul, IC bootstrap, Holm, grilles v1/v2, hyperparamètres, effet de la métrique, LOSO | Fig. 10 avec CCRF/CCNF, mesure de la fuite due au lissage, purge, contrôle « EEG décalé », LOSO regroupé par personne, Figures 9 et 12, bonus EOG |
| Point d'entrée | ce README, `reports/` | [`partie_B/README.md`](partie_B/README.md), [`partie_B/CARTE_REPRODUCTIBILITE.md`](partie_B/CARTE_REPRODUCTIBILITE.md) |

| Constat | Partie A | Partie B |
| --- | --- | --- |
| Fusion frontale, SVR (COR / RMSE) | 0,775 / 0,117 | 0,796 / 0,110 |
| Fusion frontale, CCRF / CCNF (COR) | non reproduit | 0,803 / 0,831 |
| Gain de la fusion sur l'EOG seul | +0,011 (p Holm 0,30) | +0,025 (p 0,23) |
| Plis aléatoires (COR de la fusion) | 0,95 | 0,99 |
| Nouveau sujet, EOG (COR / RMSE) | 0,79 / 0,15 | 0,79 / 0,15 |

Le reste de ce README décrit la **partie A**.

**Résultat principal** : grille SVR v1 (protocole d'origine), intra-sujet, 23 sujets. Voir `reports/tableau_principal.md`.
**Points à lire avant tout** : `reports/ecarts.md` (écarts avec l'article), `reports/relecture.md` (document pour relecture).

## Installation

Testé sous Windows 11, Python 3.11.9. Depuis la racine du dépôt :

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Sous Mac/Linux : `source .venv/bin/activate`.

Versions utilisées : numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.1, pandas 3.1.1, matplotlib 3.11.2, h5py 3.16.0 (voir `reports/annexe.md`).

## Données

Les données ne sont **pas** dans le dépôt (accès fourni par l'enseignant, pas de redistribution). Voir `data/README.md`.

Le chemin est dans `configs/config.json`, champ `data_dir`. Il doit pointer vers le dossier qui contient `EEG_Feature_2Hz/`, `EEG_Feature_5Bands/`, `EOG_Feature/`, `Forehead_EEG/`, `perclos_labels/` et `Raw_Data/`. Actuellement : `C:/Users/WIN11/Downloads/SEED-VIG/SEED-VIG`.

## Reproduire le travail complet

Les calculs ne sont **pas** nécessaires pour régénérer les figures et le tableau : ils se lisent dans `results/`. Les durées ci-dessous sont celles enregistrées dans les métadonnées.

### 1. Vérifier les données (≈ 1 min, non chronométré)

```powershell
python src/verifier_donnees.py
```

### 2. Résultat principal : baselines SVR, grille v1 (≈ 1 min par modalité)

```powershell
python src/baselines.py --modalities eog --grille v1
python src/baselines.py --modalities eeg_2hz_front --grille v1
python src/baselines.py --modalities eeg_2hz_front eog --grille v1
python src/baselines.py --modalities eeg_2hz_post --grille v1
python src/baselines.py --modalities eeg_2hz_temp --grille v1
python src/baselines.py --modalities eeg_5b_front --grille v1
python src/baselines.py --modalities eeg_5b_front eog --grille v1
python src/baselines.py --modalities eeg_5b_post --grille v1
python src/baselines.py --modalities eeg_5b_temp --grille v1
python src/comparaisons.py --dossier results/grille_v1
```

Sorties : `results/grille_v1/`. Durées enregistrées : 35 s à 111 s par modalité ; deux valeurs aberrantes, voir l'annexe.

### 3. Sensibilité : grille v2 (≈ 4 à 15 min par modalité)

```powershell
python src/baselines.py --modalities eog --grille v2
# … mêmes modalités qu'au point 2 …
python src/comparaisons.py
```

Sorties : `results/`. Durées : 252 s à 866 s par modalité.

### 4. Analyses complémentaires

```powershell
python src/lissage_causal.py                       # approximation causale de CCRF (grille v1)
python src/effet_metrique.py                       # RMSE concaténé contre moyenne par pli
python src/decoupage.py                            # découpage aléatoire contre contigu (≈ 3 min, non chronométré)
python src/lissage_test.py                         # alignement movingAve / LDS, impact (non chronométré)
python src/hyperparametres.py                      # C et gamma sur 3 sujets (non chronométré)
```

### 5. Extension inter-sujets (leave-one-subject-out)

```powershell
python src/extension_loso.py --modalites eog eeg_2hz_front eog+eeg   # ≈ 2 h 43 (horloge murale, 69 plis)
python src/extension_comparaisons.py
```

Version protégée (sauvegarde après chaque pli, reprise possible) : `python src/extension_loso_reprise.py`. Elle n'a pas été utilisée pour les résultats.

### 6. Tableau principal et figures (≈ 6 s)

```powershell
python src/make_figures.py
```

Cette commande régénère **toutes** les figures de `figures/` et le tableau `reports/tableau_principal.md` depuis `results/`, sans réentraîner. Elle relance aussi `src/eda.py` (lecture des labels seulement).

Le tableau seul : `python src/make_table.py`.

## Scripts

| Script | Rôle |
| --- | --- |
| `src/data.py` | Chargement des features et des labels, sélection des canaux |
| `src/verifier_donnees.py` | Contrôle des 23 expériences (885 fenêtres, NaN, plage PERCLOS) |
| `src/eda.py` | Statistiques et figures sur les labels |
| `src/baselines.py` | Baselines par sujet (moyenne, Ridge, SVR), grille v1 ou v2 |
| `src/comparaisons.py` | Tableau principal, IC bootstrap, Wilcoxon apparié, Holm |
| `src/lissage_causal.py` | Approximation causale de CCRF (lissage des prédictions passées) |
| `src/effet_metrique.py` | Effet du choix de métrique sur le RMSE |
| `src/decoupage.py` | Découpage aléatoire contre contigu (preuve de fuite) |
| `src/lissage_test.py` | Alignement temporel de movingAve et LDS, impact |
| `src/hyperparametres.py` | Hyperparamètres retenus et bords de grille (3 sujets) |
| `src/extension_loso.py` | Validation inter-sujets (leave-one-subject-out) |
| `src/extension_loso_reprise.py` | Version protégée du précédent (reprise possible) |
| `src/extension_comparaisons.py` | Comparaisons appariées inter-sujets |
| `src/make_table.py` | Tableau principal (markdown et CSV) |
| `src/make_figures.py` | Toutes les figures, en une commande |

## Structure

| Dossier | Contenu |
| --- | --- |
| `data/` | Instructions de récupération (pas les données) |
| `src/` | Code |
| `configs/` | Chemins, noms de variables, graine |
| `results/` | Résultats (CSV, JSON) ; `results/grille_v1/` = résultat principal |
| `figures/` | Figures, régénérées par `make_figures.py` |
| `reports/` | Protocole, écarts, extension, relecture, annexe, rapport, carte |
| `reports/article/` | Documents de cours (non versionnés) |

Les prédictions hors pli (`results/**/predictions_*.csv`, ~39 Mo) ne sont pas versionnées : elles sont régénérées par `src/baselines.py`.

## Reproductibilité

Graine : 42 (`configs/config.json`). Toutes les versions et commandes exactes sont dans `reports/annexe.md`.
