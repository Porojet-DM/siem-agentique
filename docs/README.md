# `docs/` — rapports et métriques vérifiables

| Fichier | Rôle |
|---|---|
| `agent1_report.md`, `agent1_metrics.json` | Rapport et métriques brutes de l'Agent 1 |
| `agent2_report.md`, `agent2_metrics.json` | Rapport et métriques de l'Agent 2 (GRU, pipeline, contrôle d'ordre, doublons) |
| `agent2_metrics_window1.json` | Ablation avec `--window 1` |
| `oof_metrics.json` | Précision des prédictions out-of-fold sur le train (5 plis) |
| `robustness_report.md`, `robustness_metrics.json` | Test du GRU après mélange du test, baseline Random Forest, latence du filtre Agent 1 |
| `agent3_report.md`, `agent3_metrics.json` | Rapport et métriques de l'Agent 3 entraîné sur OOF et évalué sur le test indépendant |
| `agent3_metrics_agents.json` | Comparaison du jeu de features `agents` |
| `agent3_metrics_block.json` | Stress-test sur les 30 % dernières lignes du test |
| `agent3_tree_rules.txt` | Règles lisibles de l'arbre de décision |
| `agent3_confusion_matrix.png`, `agent3_tree.png` | Figures générées par `src/train_agent3.py` |

Les fichiers `*_metrics.json` sont écrits par les scripts d'entraînement et permettent de
reconstruire chaque chiffre du rapport sans relancer les modèles.