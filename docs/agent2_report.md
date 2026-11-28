# Agent 2 – Behavioral Analysis Agent : rapport technique

## 1. Rôle
L'Agent 2 apporte du contexte : il analyse une fenêtre de 10 événements consécutifs
pour confirmer ou rejeter les alertes de l'Agent 1. Sa sortie alimente l'Agent 3.

## 2. Données, séquences et modèle
- Même préprocessing que l'Agent 1 (One-Hot + StandardScaler), 43 features par événement.
- Fenêtre glissante de 10 lignes ; les premières lignes sont complétées par des zéros.
- GRU (64 unités) → Dropout (0,3) → Dense(32) → Dense(1, sigmoid), Adam, binary crossentropy.
- Validation sur les 15 % **dernières** lignes de l'entraînement (les fenêtres se
  chevauchent, un split aléatoire ferait fuiter des fenêtres quasi identiques).
- Graine : 42 ; 15 epochs maximum, early stopping sur `val_loss`.

## 3. Contrôles sur les données (ajoutés après revue)
| Contrôle | Valeur |
|---|---:|
| Lignes consécutives de même label — train | 95.34 % (hasard ≈ 56.52 %) |
| Lignes consécutives de même label — test | 100.00 % (hasard ≈ 50.51 %) |
| Doublons internes — train | 74,301 |
| Doublons internes — test | 28,386 |
| Lignes identiques partagées train/test | 1,302 |

L'ordre des fichiers est donc très informatif : dans le jeu de test, presque toutes
les lignes consécutives ont le même label. Le dataset ne contient ni IP ni horodatage :
les « séquences » sont des lignes consécutives du CSV, pas une session réseau réelle.
Les 1,302 lignes identiques partagées sont une source
de fuite potentielle à garder en tête.

## 4. Résultats (jeu de test)

| Modèle | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Agent 2 (GRU seul, fenêtre 10) | 98.55 % | 98.14 % | 99.25 % | 98.69 % |
| Pipeline (Agent 1 signalent ET Agent 2 confirme) | 97.30 % | 98.11 % | 96.96 % | 97.53 % |

Comparaison avec l'Agent 1 seul : accuracy 81.18 %, précision 75.47 %,
rappel 97.52 %, F1 85.09 %. Le pipeline gagne en précision
(75.47 % → 98.11 %) au prix d'un léger coût en rappel.

## 5. Ablation `--window 1`
| Modèle | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| GRU avec fenêtre 1 | 82.97 % | 77.13 % | 98.18 % | 86.39 % |
| Pipeline avec fenêtre 1 | 82.40 % | 77.12 % | 96.76 % | 85.83 % |

La fenêtre de 10 apporte +15.58 points
d'accuracy. Cela prouve que le contexte est utilisé, **mais** comme les labels sont
presque toujours constants d'une ligne à la suivante (100.00 %),
une partie de ce gain vient de l'ordre du fichier plutôt que d'un comportement
temporel réel. Le score de 98.55 % doit être lu avec cette réserve.

## 6. Reproduire
```bash
python -m src.train_agent2 --train data/raw/UNSW_NB15_training-set.csv --test data/raw/UNSW_NB15_testing-set.csv --agent1 outputs/agent1_results.csv
python -m src.train_agent2 --train data/raw/UNSW_NB15_training-set.csv --test data/raw/UNSW_NB15_testing-set.csv --agent1 outputs/agent1_results.csv --window 1 --out outputs/agent2_results_window1.csv --metrics_out docs/agent2_metrics_window1.json
```
Métriques brutes : `docs/agent2_metrics.json` et `docs/agent2_metrics_window1.json`.

## 7. Contrôles complémentaires (détails dans `docs/robustness_report.md`)

Trois tests ont été ajoutés après la revue du projet :

| Contrôle | Résultat | Interprétation |
|---|---:|---|
| GRU, test mélangé | accuracy 62,57 % au lieu de 98,55 % | chute de 35,98 points : le score dépend massivement de l'ordre du fichier |
| Random Forest (200 arbres, événements isolés) | accuracy 88,75 % | la non-linéarité explique déjà l'essentiel ; l'effet séquence reste de +9,80 points |
| Filtrage par l'Agent 1 avant le GRU | 28,85 % d'appels évités, ~37 % de temps gagné | l'Agent 1 est justifié comme filtre rapide, conformément au sujet |

Le catalogue du projet demande explicitement au binôme « Naive Bayes / Régression
Logistique » un *filtrage rapide de paquets*. L'Agent 1 n'est donc pas gardé pour
améliorer l'accuracy (la cascade perd 1,25 point face au GRU seul), mais pour éviter
des inférences GRU coûteuses. Le pipeline actuel appelle encore le GRU sur tout le
monde : le gain de temps ci-dessus est une mesure de conception, pas une optimisation
déjà activée.

`python -m src.evaluate_robustness` reproduit ces trois tests.

## 8. Limites
- Une seule graine (42) ; pas de moyenne sur plusieurs exécutions.
- Séquences = lignes consécutives, sans identifiant d'hôte ni temps.
- Seuil fixé à 0,5, non optimisé.
- Dataset historique (2015), généré en laboratoire.
- La fenêtre de 10 exploite surtout l'ordre du fichier (voir section 7).

## 9. Référence
Moustafa, N. et Slay, J., « UNSW-NB15: a comprehensive data set for network intrusion
detection systems », MilCIS, 2015.
