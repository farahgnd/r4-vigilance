# Tableau principal (généré par src/make_table.py, ne pas éditer à la main)

SVR RBF, 23 sujets. Moyenne ± écart-type [IC 95 % bootstrap sur les sujets] pour la reproduction. Les valeurs de l'article n'ont pas d'intervalle : elles sont notées telles quelles.

**Résultat principal = colonne v1 (intra-sujet).** La v2 est une analyse de sensibilité. La colonne LOSO est une extension inter-sujets. Le RMSE de la fusion en LOSO est **exploratoire** (non prévu par la règle de décision, il est significativement moins bon que l'EOG seul).

| Modalité | Article COR / RMSE (source) | Reproduction v1 (principale) COR | v1 RMSE | v2 (sensibilité) COR | v2 RMSE | LOSO (extension) COR | LOSO RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EOG frontal (ICA-MINUS) | 0.78 / 0.12 (Tableau 2, p. 9) | 0.764 ± 0.193 [0.680 ; 0.835] | 0.126 ± 0.040 [0.110 ; 0.143] | 0.747 ± 0.228 | 0.129 ± 0.043 | 0.789 ± 0.248 [0.671 ; 0.870] | 0.154 ± 0.065 [0.129 ; 0.182] |
| EEG frontal 2 Hz | 0.65 / 0.15 (Tableau 3, p. 9) | 0.613 ± 0.265 [0.505 ; 0.715] | 0.151 ± 0.038 [0.137 ; 0.167] | 0.571 ± 0.300 | 0.159 ± 0.038 | 0.532 ± 0.387 [0.368 ; 0.676] | 0.248 ± 0.117 [0.203 ; 0.296] |
| EEG postérieur 2 Hz | 0.70 / 0.13 (Tableau 3, p. 9) | 0.647 ± 0.240 [0.549 ; 0.740] | 0.152 ± 0.038 [0.138 ; 0.167] | 0.545 ± 0.351 | 0.159 ± 0.052 | — | — |
| EEG temporal 2 Hz | 0.67 / 0.14 (Tableau 3, p. 9) | 0.633 ± 0.273 [0.522 ; 0.737] | 0.149 ± 0.036 [0.135 ; 0.164] | 0.573 ± 0.315 | 0.157 ± 0.061 | — | — |
| EEG frontal 5 bandes | 0.57 / 0.16 (Tableau 3, p. 9) | 0.605 ± 0.228 [0.514 ; 0.693] | 0.160 ± 0.036 [0.146 ; 0.175] | 0.542 ± 0.297 | 0.168 ± 0.046 | — | — |
| Fusion frontale (SVR) | 0.83 / 0.10 (Texte p. 11) | 0.775 ± 0.212 [0.683 ; 0.856] | 0.117 ± 0.030 [0.106 ; 0.129] | 0.732 ± 0.281 | 0.126 ± 0.038 | 0.810 ± 0.208 [0.716 ; 0.879] | 0.188 ± 0.104 [0.151 ; 0.232] |
| Fusion frontale (CCRF) | 0.84 / 0.10 (Texte p. 11 ; non reproduit) | non reproduit | non reproduit | — | — | — | — |
| Fusion frontale (CCNF) | 0.85 / 0.09 (Texte p. 11 ; non reproduit) | non reproduit | non reproduit | — | — | — | — |
