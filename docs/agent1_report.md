# Agent 1 – Fast Detection : rapport technique

## 1. Rôle
Premier maillon de la chaîne : il juge chaque flux **isolément** et indique
`Normal` ou `Attack` avec une probabilité d'attaque. Deux modèles sont comparés ;
la Logistic Regression est retenue pour alimenter l'Agent 2.

## 2. Données et préprocessing
- UNSW-NB15 : 175 341 lignes d'entraînement, 82 332 de test (voir `data/README.md`).
- Colonnes supprimées : `id`, `attack_cat`. Cible : `label`.
- `proto`, `service`, `state` : One-Hot Encoder ; toutes les colonnes sont ensuite
  normalisées par `StandardScaler` (`src/preprocessing/preprocess.py`).
- Le bundle `saved_models/agent1_logistic_regression.joblib` contient le modèle,
  l'encodeur, le scaler et les colonnes : l'Agent 1 peut ainsi traiter de nouveaux
  événements sans réentraînement (`src.main.predict_agent1`).

## 3. Résultats (jeu de test)

| Modèle | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Gaussian Naive Bayes | 55.59 % | 99.98 % | 19.34 % | 32.41 % |
| Logistic Regression | 81.18 % | 75.47 % | 97.52 % | 85.09 % |

Matrice de confusion de la Logistic Regression (lignes = vérité, colonnes = prédiction) :

```text
[22628, 14372]
[1122, 44210]
```

La Logistic Regression a un rappel élevé (97.52 %) mais une précision
plus faible (75.47 %) : elle signale beaucoup d'alertes, que l'Agent 2
devra confirmer.

## 4. Reproduire
```bash
python -m src.main --train data/raw/UNSW_NB15_training-set.csv --test data/raw/UNSW_NB15_testing-set.csv
```
Métriques brutes : `docs/agent1_metrics.json`. Chaîne complète : `python -m src.run_pipeline`.

## 5. Référence
Moustafa, N. et Slay, J., « UNSW-NB15: a comprehensive data set for network intrusion
detection systems », MilCIS, 2015.
