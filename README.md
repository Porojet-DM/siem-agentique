# SIEM Agentique – Agent 3 : Decision Agent

Cette branche contient uniquement le travail de l'**Agent 3** (décision par arbre de décision)
du projet SIEM Agentique de chasse autonome aux cybermenaces.

## 1. Rôle de l'Agent 3

L'Agent 1 détecte vite (flux isolé), l'Agent 2 confirme ou rejette en regardant une séquence de 10 flux.
L'Agent 3 est le dernier maillon : à partir de leurs sorties, il **décide de la réponse** à apporter à chaque
événement réseau et simule cette réponse.

```text
Flux réseau → Agent 1 (flux isolé) → Agent 2 (séquence de 10 flux) → Agent 3 (décision) → réponse simulée
```

| Décision | Signification | Réponse simulée |
|---|---|---|
| `Monitor` | rien à faire, on continue la surveillance | `continue_monitoring` |
| `Alert` | menace de sévérité moyenne, on prévient l'analyste SOC | `notify_soc` (ticket P2 / P3) |
| `Isolate` | menace de sévérité élevée, on coupe l'hôte du réseau | `isolate_host` (quarantaine) |

## 2. Lien avec les Agents 1 et 2

L'Agent 3 lit **`data/agent2_results.csv`** (produit par l'Agent 2, disponible dans `main` et dans la branche
`feature/agent2-rnn`). Ce fichier contient déjà la sortie de l'Agent 1, donc l'Agent 3 n'a pas besoin de
`agent1_results.csv`.

| Colonne lue | Origine |
|---|---|
| `agent1_prediction`, `agent1_attack_probability` | Agent 1 (Logistic Regression) |
| `agent2_prediction`, `agent2_attack_probability` | Agent 2 (GRU) |
| `confirmed_attack` | Agent 1 **et** Agent 2 signalent une attaque |

Le fichier de test UNSW-NB15 (mêmes 82 332 lignes, même ordre) apporte en plus le contexte du flux
(volume, débit, TTL, compteurs de connexions, protocole) et la vérité terrain.
Si les deux fichiers n'ont pas le même nombre de lignes, le script s'arrête avec un message d'erreur.

## 3. Méthode

- **Cible (politique de réponse)** : trafic normal → `Monitor` ; attaque `Generic`, `Fuzzers`, `Reconnaissance`,
  `Analysis` → `Alert` ; attaque `Exploits`, `DoS`, `Backdoor`, `Shellcode`, `Worms` → `Isolate`.
  Cette correspondance est une décision de projet, modifiable dans `src/agent3_config.py`.
- **Features** : signaux des deux agents (probabilités, drapeaux, accord, écart) + contexte du flux (jeu `full`),
  ou signaux des agents seuls (jeu `agents`).
- **Découpage** : les Agents 1 et 2 ont été entraînés sur le fichier d'entraînement, leurs sorties sur le fichier de
  test sont donc hors échantillon. L'Agent 3 apprend sur 70 % de ce fichier (découpage stratifié) et est évalué sur les
  30 % restants (hold-out).
- **Modèle** : `DecisionTreeClassifier` ; profondeur, taille minimale des feuilles, critère et pondération des classes
  choisis par validation croisée (5 plis, F1 macro). Un arbre est choisi pour sa lisibilité : chaque décision s'explique
  par une liste de règles (`docs/agent3_tree_rules.txt`).
- **Évaluation** : accuracy, précision / rappel / F1 macro, matrice de confusion 3 × 3, coût moyen par événement,
  erreurs critiques (isolation d'un hôte sain, attaque critique seulement « surveillée »), et vue binaire
  (attaque / pas attaque) comparée à l'Agent 1, à l'Agent 2 et au pipeline sur les mêmes lignes.
- **Simulation** : `ResponseSimulator` (aucune action réelle) met en quarantaine, ouvre des tickets SOC ou continue la
  surveillance. Les hôtes sont simulés car UNSW-NB15 ne contient pas d'adresse IP.

## 4. Résultats (jeu de test, hold-out)

Les résultats chiffrés sont écrits par le script dans `docs/agent3_metrics.json` et résumés dans
`docs/agent3_report.md` après exécution sur le vrai jeu de données.

## 5. Sortie

`data/agent3_results.csv` : 82 332 lignes, dans le même ordre que le jeu de test.

| Colonne | Description |
|---|---|
| `event_id` | numéro de ligne dans le jeu de test |
| `confirmed_attack` | rappel de la sortie de l'Agent 2 |
| `agent3_decision` | `Monitor` / `Alert` / `Isolate` |
| `agent3_confidence` | probabilité de la décision retenue |
| `agent3_prob_monitor`, `agent3_prob_alert`, `agent3_prob_isolate` | probabilité de chaque décision |
| `agent3_action` | réponse simulée associée |
| `agent3_split` | `train` ou `holdout` (ligne vue ou non pendant l'entraînement de l'Agent 3) |

Autres fichiers produits : `data/agent3_simulation_summary.json`, `saved_models/agent3_decision_tree.joblib`,
`docs/agent3_metrics.json`, `docs/agent3_tree_rules.txt`, `docs/agent3_confusion_matrix.png`, `docs/agent3_tree.png`.

## 6. Structure de la branche

```text
siem-agentique/
├── data/
│   ├── agent3_results.csv                 # produit par src/train_agent3.py
│   └── agent3_simulation_summary.json     # produit par src/train_agent3.py
├── demo/
│   └── agent3_demo.py
├── docs/
│   └── agent3_report.md
├── notebooks/
│   └── Agent3_Decision_Agent.ipynb
├── saved_models/
│   └── agent3_decision_tree.joblib        # produit par src/train_agent3.py
├── src/
│   ├── agent3_config.py
│   ├── models/
│   │   └── decision_tree.py
│   ├── preprocessing/
│   │   └── agent3_features.py
│   ├── results/
│   │   ├── agent3_evaluation.py
│   │   └── evaluation.py                  # fichier de l'Agent 1, utilisé pour la vue binaire
│   ├── simulation/
│   │   └── response.py
│   └── train_agent3.py
├── tests/
│   ├── make_fake_unsw.py                  # données SYNTHÉTIQUES, uniquement pour le test
│   └── test_agent3_smoke.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 7. Exécution

1. Installer les dépendances : `pip install -r requirements.txt`
2. Placer dans `data/` : `UNSW_NB15_testing-set.csv` (non inclus dans le dépôt) et `agent2_results.csv`
   (produit par l'Agent 2, disponible dans `main`).
3. (Optionnel) Vérifier le code sur des données synthétiques : `python -m tests.test_agent3_smoke`
4. Lancer depuis la racine du dépôt :

```bash
python -m src.train_agent3 --agent2 data/agent2_results.csv --test data/UNSW_NB15_testing-set.csv
```

   Options : `--feature_set agents` (signaux des agents seuls), `--no_tune` (sans recherche d'hyper-paramètres),
   `--test_size 0.3`, `--seed 42`.

5. Démo de bout en bout :

```bash
python demo/agent3_demo.py --test data/UNSW_NB15_testing-set.csv --n 15
```

Le notebook `notebooks/Agent3_Decision_Agent.ipynb` reproduit la même démarche pas à pas.

## 8. Limites

- La cible dépend de la politique de réponse choisie (`src/agent3_config.py`) : ce n'est pas une vérité du dataset.
- L'Agent 3 est entraîné et évalué sur deux parties du même fichier de test, car les sorties des Agents 1 et 2 n'existent
  que sur ce fichier. Pour aller plus loin : générer des prédictions hors échantillon (validation croisée) des Agents 1 et 2
  sur le fichier d'entraînement.
- Pas d'adresse IP dans UNSW-NB15 : les hôtes de la simulation sont fictifs.
- Les coûts d'erreur (`COST`) sont des hypothèses pédagogiques.

## 9. Technologies

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Joblib, Git et GitHub.
