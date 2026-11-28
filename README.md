# SIEM Agentique — Chasse autonome aux cybermenaces

Projet de détection, d'analyse et de réponse à partir du dataset **UNSW-NB15**.
Trois agents spécialisés sont enchaînés par un **orchestrateur unique** ; chacun
sauvegarde son modèle ou son bundle, et un mécanisme d'inférence permet de traiter
de nouveaux événements sans réentraînement.

```text
Flux réseau → Agent 1 (flux isolé) → Agent 2 (séquence de 10 flux) → Agent 3 (décision) → réponse simulée
                 Logistic Regression        GRU                         Decision Tree
```

## 1. Résultats obtenus (vrai jeu UNSW-NB15)

| Agent | Modèle | Accuracy | Précision | Rappel | F1 |
|---|---|---:|---:|---:|---:|
| Agent 1 | Gaussian Bayes | 55,59 % | 99,98 % | 19,34 % | 32,41 % |
| Agent 1 | Logistic Regression | 81,18 % | 75,47 % | 97,52 % | 85,09 % |
| Agent 2 | GRU seul (fenêtre 10) | 98,55 % | 98,14 % | 99,25 % | 98,69 % |
| Pipeline | Agent 1 + Agent 2 | 97,30 % | 98,11 % | 96,96 % | 97,53 % |

Agent 3 (hold-out 70/30, jeu `full`) : **accuracy 93,51 %**, **F1 macro 92,16 %**,
coût moyen 0,162, fausse isolation 0,69 %. En vue binaire sur les mêmes lignes, il
passe le F1 du pipeline de 97,43 % à **98,90 %**.

Deux contrôles sont explicitement documentés dans les rapports :

- `--window 1` fait tomber l'Agent 2 de 98,55 % à 82,97 % : la fenêtre est bien
  utilisée, mais les lignes consécutives ont presque toujours le même label
  (99,995 % dans le test), donc une partie du gain vient de l'ordre du fichier.
- Le passage du jeu `full` au jeu `agents` coûte 16 points de F1 macro à l'Agent 3 :
  le contexte du flux est nécessaire pour distinguer la sévérité.

Tous les chiffres sont reproductibles depuis les fichiers `docs/agent*_metrics.json`.
Rapports détaillés : `docs/agent1_report.md`, `docs/agent2_report.md`,
`docs/agent3_report.md`.

## 2. Installation et données

```bash
pip install -r requirements.txt
```

Versions testées : Python 3.13, numpy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1,
TensorFlow CPU 2.20.0, Keras 3.15.1.

Le dataset n'est pas versionné (les deux CSV font plus de 47 Mo). Voir
`data/README.md` pour le lien de téléchargement, la mise en correspondance des
fichiers et les empreintes SHA-256. Attention : le miroir utilisé inverse les
noms `training` et `testing` ; le fichier de 175 341 lignes est l'entraînement,
celui de 82 332 lignes est le test.

Référence : Moustafa, N. et Slay, J., « UNSW-NB15: a comprehensive data set for
network intrusion detection systems », MilCIS 2015.

## 3. Exécuter la chaîne complète

```bash
python -m src.run_pipeline \
  --train data/UNSW_NB15_training-set.csv \
  --test  data/UNSW_NB15_testing-set.csv
```

L'orchestrateur enchaîne :

1. `src.main.train_agent1` — entraîne Bayes + Logistic Regression, écrit
   `data/agent1_results.csv` et sauvegarde modèle + encodeur + scaler ;
2. `src.train_agent2` — GRU sur fenêtres de 10, écrit `data/agent2_results.csv` ;
3. `src.train_agent3` — arbre de décision, métriques, simulation, artefacts.

Options utiles : `--skip_agent2` (réutiliser le CSV existant),
`--ablation_window1`, `--feature_set agents`, `--split block`, `--no_tune`,
`--seed`, `--epochs`, `--window`.

Commandes individuelles :

```bash
python -m src.main    --train data/UNSW_NB15_training-set.csv --test data/UNSW_NB15_testing-set.csv
python -m src.train_agent2 --train data/UNSW_NB15_training-set.csv --test data/UNSW_NB15_testing-set.csv --agent1 data/agent1_results.csv
python -m src.train_agent3 --agent2 data/agent2_results.csv --test data/UNSW_NB15_testing-set.csv
```

Test de fumée sur données synthétiques (sans dataset) :

```bash
python -m tests.test_agent3_smoke
```

## 4. Traiter de nouveaux événements

L'Agent 1 expose `predict_agent1(bundle, evenements)` avec un bundle contenant
modèle, encodeur et scaler. Le script suivant recharge les trois modèles et
affiche la décision pour un petit CSV brut :

```bash
python demo/predict_new_events.py --events data/nouveaux_evenements.csv
```

Rejeu pédagogique de quelques événements du jeu de test :

```bash
python demo/agent3_demo.py --test data/UNSW_NB15_testing-set.csv --n 15
```

Voir `demo/README.md` et `notebooks/README.md`.

## 5. Structure du dépôt

```text
siem-agentique/
├── data/
│   ├── README.md                     # source, tailles et SHA-256 du dataset
│   ├── agent1_results.csv            # produit par src/main.py
│   ├── agent2_results.csv            # produit par src/train_agent2.py
│   ├── agent3_results.csv            # produit par src/train_agent3.py
│   └── agent3_simulation_summary.json
├── demo/
│   ├── README.md
│   ├── agent3_demo.py                # rejeu d'événements
│   └── predict_new_events.py         # inférence sur nouveaux événements
├── docs/
│   ├── README.md
│   ├── agent1_report.md / agent1_metrics.json
│   ├── agent2_report.md / agent2_metrics.json / agent2_metrics_window1.json
│   ├── agent3_report.md / agent3_metrics.json / agent3_metrics_agents.json
│   │                    / agent3_metrics_block.json / agent3_tree_rules.txt
│   └── agent3_confusion_matrix.png / agent3_tree.png
├── notebooks/
│   ├── README.md
│   ├── Agent1_Fast_Detection.ipynb
│   ├── Agent2_Behavioral_Analysis.ipynb
│   └── Agent3_Decision_Agent.ipynb
├── saved_models/
│   ├── agent1_logistic_regression.joblib   # modèle + encodeur + scaler
│   ├── agent2_gru.keras
│   └── agent3_decision_tree.joblib         # arbre + noms de features + politique
├── src/
│   ├── main.py                       # Agent 1, entraînement et inférence
│   ├── run_pipeline.py               # orchestrateur des 3 agents
│   ├── train_agent2.py / train_agent3.py
│   ├── agent3_config.py
│   ├── models/                       # naive_bayes, logistic_regression, rnn_model, decision_tree
│   ├── preprocessing/                # preprocess, sequences, agent3_features
│   ├── results/                      # evaluation, agent3_evaluation
│   └── simulation/response.py        # réponses simulées (aucune action réelle)
├── tests/
│   ├── make_fake_unsw.py             # données SYNTHÉTIQUES, test uniquement
│   └── test_agent3_smoke.py
├── requirements.txt
├── LICENSE
└── README.md
```

## 6. Limites à connaître avant toute présentation

- Les Agents 1 et 2 sont entraînés sur la partition train ; l'Agent 3 apprend et
  est évalué sur deux morceaux du fichier de test. Il n'existe pas de jeu
  complètement inédit pour le pipeline complet.
- UNSW-NB15 est un dataset de laboratoire de 2015, sans IP ni horodatage : les
  « séquences » sont des lignes consécutives ; 1 302 lignes identiques sont
  partagées entre train et test.
- La cible de l'Agent 3 (`Monitor`/`Alert`/`Isolate`) est une politique de réponse
  choisie dans `src/agent3_config.py`, pas une vérité du dataset.
- `ResponseSimulator` est un jouet pédagogique : hôtes fictifs, coûts d'erreur
  supposés, aucune action réelle.
- L'Agent 2 n'a été lancé qu'avec une graine (42) ; les scores ne sont pas
  moyennés sur plusieurs exécutions.

## 7. Équipe

D'après l'historique Git : Agent 1 — chaimaa-dev26 ; Agent 2 — ilyes-ily ;
Agent 3 et consolidation du dépôt — Bellahcene Malik (`wshmalik`).

## 8. Licence

MIT — voir `LICENSE`.
