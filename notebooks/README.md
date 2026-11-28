# `notebooks/` — parcours pédagogiques

| Notebook | Contenu |
|---|---|
| `Agent1_Fast_Detection.ipynb` | Exploration UNSW-NB15, préprocessing, GaussianNB et Logistic Regression |
| `Agent2_Behavioral_Analysis.ipynb` | Fenêtres glissantes, GRU, pipeline Agent 1 + Agent 2 |
| `Agent3_Decision_Agent.ipynb` | Cible de réponse, features, arbre de décision, évaluation et simulation |

Les notebooks partent du principe que les deux CSV UNSW-NB15 sont dans `data/raw/`
(voir `data/README.md`) et écrivent leurs résultats dans `outputs/`. Ils rejouent la
démarche pas à pas ; pour une exécution reproductible et tous les artifacts,
utiliser `python -m src.run_pipeline`.
Aucun notebook ne contient de chemin personnel ni de montage Google Drive.
