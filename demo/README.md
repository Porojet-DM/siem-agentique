# `demo/` — démonstrations

## 1. Chaîne complète (recommandée)

```bash
python -m src.run_pipeline \
  --train data/raw/UNSW_NB15_training-set.csv \
  --test  data/raw/UNSW_NB15_testing-set.csv
```

L'orchestrateur enchaîne Agent 1 → Agent 2 → Agent 3 et affiche les fichiers produits.
Ajouter `--ablation_window1` pour relancer l'Agent 2 avec une fenêtre de 1.
Les contrôles de robustesse sont lancables avec `python -m src.evaluate_robustness`.

## 2. Rejeu de quelques événements par l'Agent 3

Après entraînement :

```bash
python demo/agent3_demo.py --test data/raw/UNSW_NB15_testing-set.csv --n 15
```

Le script charge le modèle sauvegardé, choisit quelques événements de chaque décision
et affiche ce que les agents ont dit et la réponse simulée. Aucune action réelle.
La raison exacte de chaque décision est dans la colonne `agent3_reason` de
`outputs/agent3_results.csv` (voir `outputs/README.md`).

## 3. Traitement de nouveaux événements

`demo/predict_new_events.py` montre comment utiliser le bundle de l'Agent 1
(modèle + encodeur + scaler) et les modèles des Agents 2/3 sur un petit CSV brut :

```bash
python demo/predict_new_events.py --events data/nouveaux_evenements.csv
```
