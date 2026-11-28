# SIEM Agentique – Agent 2 : Behavioral Analysis

Cette branche contient uniquement le travail de l'**Agent 2** (analyse comportementale par RNN)
du projet SIEM Agentique de chasse autonome aux cybermenaces.

## 1. Rôle de l'Agent 2

L'Agent 1 juge chaque flux réseau isolément : il détecte presque toutes les attaques mais génère
beaucoup de fausses alertes. L'Agent 2 analyse des **séquences de 10 événements réseau consécutifs**
à l'aide d'un modèle GRU, afin de confirmer ou de rejeter les alertes de l'Agent 1.

```text
Flux réseau → Agent 1 (flux isolé) → alerte ? → Agent 2 (séquence de 10 flux) → confirmé ? → Agent 3
```

## 2. Méthode

- **Dataset :** UNSW-NB15 (175 341 enregistrements d'entraînement, 82 332 de test).
- **Prétraitement :** identique à l'Agent 1 (One-Hot Encoding + StandardScaler), soit 194 features.
- **Séquences :** fenêtre glissante de 10 événements ; le label est celui du dernier événement.
  Les 9 premières lignes sont complétées par des zéros (padding).
- **Modèle :** GRU (64 unités) → Dropout (0,3) → Dense (32, ReLU) → Dense (1, Sigmoïde).
- **Validation :** les 15 % derniers du jeu d'entraînement (pas de tirage aléatoire, car les
  fenêtres se chevauchent). Early Stopping sur la perte de validation.
- **Pipeline :** un événement est une attaque confirmée (`confirmed_attack`) si l'Agent 1 l'a signalé
  **et** si l'Agent 2 est d'accord.

## 3. Résultats (jeu de test)

| Modèle | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Agent 1 (Logistic Regression) | 81.23% | 75.48% | 97.63% | 85.14% |
| Agent 2 (GRU seul) | 98.58% | 98.22% | 99.22% | 98.72% |
| Pipeline (Agent 1 + Agent 2) | 97.39% | 98.20% | 97.04% | 97.61% |

## 4. Sortie pour l'Agent 3

`data/agent2_results.csv` : 82 332 lignes, dans le même ordre que le jeu de test.

| Colonne | Description |
|---|---|
| `agent1_prediction` | Normal / Attack (Agent 1) |
| `agent1_attack_probability` | Probabilité d'attaque (Agent 1) |
| `agent2_prediction` | Normal / Attack (Agent 2) |
| `agent2_attack_probability` | Probabilité d'attaque (Agent 2) |
| `confirmed_attack` | True si les deux agents signalent une attaque |

## 5. Structure de la branche

```text
siem-agentique/
├── data/
│   └── agent2_results.csv
├── demo/
│   └── README.md
├── docs/
│   └── agent2_report.md
├── notebooks/
│   └── Agent2_Behavioral_Analysis.ipynb
├── saved_models/
│   └── agent2_gru.keras
├── src/
│   ├── models/
│   │   └── rnn_model.py
│   ├── preprocessing/
│   │   ├── preprocess.py        # fichier de l'Agent 1, nécessaire à l'exécution
│   │   └── sequences.py
│   ├── results/
│   │   └── evaluation.py        # fichier de l'Agent 1, nécessaire à l'exécution
│   └── train_agent2.py
├── requirements.txt
└── README.md
```

## 6. Exécution

1. Installer les dépendances : `pip install -r requirements.txt`
2. Placer dans `data/` les fichiers `UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv`
   (non inclus dans le dépôt) et `agent1_results.csv` (produit par l'Agent 1, disponible dans `main`).
3. Lancer depuis la racine du dépôt :

```bash
python -m src.train_agent2 --train data/UNSW_NB15_training-set.csv --test data/UNSW_NB15_testing-set.csv --agent1 data/agent1_results.csv --cell gru
```

Le script affiche les métriques de l'Agent 2 seul et du pipeline, puis écrit `data/agent2_results.csv`
et le modèle dans `saved_models/`.

## 7. Limites

Les fichiers d'entraînement et de test d'UNSW-NB15 ne contiennent ni adresse IP ni horodatage :
les séquences sont des lignes consécutives du fichier, et non le trafic d'une même source dans le temps.
Voir `docs/agent2_report.md` pour le détail.
