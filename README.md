# SIEM Agentique – Chasse autonome aux cybermenaces

## 1. Présentation du projet

Ce projet consiste à développer un système SIEM agentique capable de détecter, analyser et répondre aux cybermenaces à l'aide de trois agents intelligents spécialisés.

Le système utilise le dataset UNSW-NB15 pour l'analyse et la détection des activités réseau.

## 2. Architecture du système

Le projet est composé de trois agents :

### Agent 1 – Fast Detection Agent
- Algorithmes : Gaussian Naive Bayes et Logistic Regression.
- Classification des activités : Normal ou Attack.
- Estimation de la probabilité d'une attaque.
- Évaluation des performances des modèles.

### Agent 2 – Behavioral Analysis Agent
- Utilisation d'un modèle RNN.
- Analyse des séquences d'événements réseau.
- Identification des comportements suspects.

### Agent 3 – Decision Agent
- Utilisation d'un Decision Tree.
- Proposition de décisions : Alert, Monitor ou Isolate.
- Simulation des réponses aux menaces.

## 3. Agent 1 – Fast Detection

Agent 1 est responsable de la détection rapide des cyberattaques.

**Prétraitement :**
- Suppression des colonnes inutiles.
- One-Hot Encoding des variables catégorielles.
- Normalisation avec StandardScaler.

**Modèles utilisés :**
- Gaussian Naive Bayes.
- Logistic Regression.

**Métriques d'évaluation :**
- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion Matrix.

**Résultats obtenus sur le jeu de test :**

| Modèle | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Naive Bayes | 55.59% | 99.98% | 19.34% | 32.41% |
| Logistic Regression | 81.23% | 75.48% | 97.63% | 85.14% |

La Logistic Regression présente actuellement le meilleur résultat global pour la détection des attaques, avec un Recall élevé.

## 4. Agent 2 – Behavioral Analysis

Agent 2 analyse le comportement du trafic réseau à l'aide d'un modèle récurrent (GRU).
Il confirme ou rejette les alertes générées par l'Agent 1.

**Construction des séquences :**
- Fenêtre glissante de 10 événements réseau consécutifs.
- Chaque fenêtre est étiquetée avec le label de son dernier événement.
- Les 9 premiers événements sont complétés par des zéros (padding) afin que chaque
  événement ait une fenêtre complète et que l'ordre reste identique à celui de l'Agent 1.

**Prétraitement :**
- Même prétraitement que l'Agent 1 (One-Hot Encoding + StandardScaler).

**Modèle :**
- GRU (64 unités) → Dropout (0.3) → Dense (32, ReLU) → Dense (1, Sigmoid).
- Validation sur les derniers 15 % du jeu d'entraînement (pour éviter la fuite de données
  entre fenêtres qui se chevauchent).
- Early Stopping sur la perte de validation.

**Pipeline :**
Un événement est confirmé comme attaque uniquement si l'Agent 1 l'a signalé
**et** que l'Agent 2 est d'accord. Le résultat est sauvegardé dans `data/agent2_results.csv`
pour l'Agent 3.

**Résultats obtenus sur le jeu de test :**

| Modèle | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| GRU seul | 98.58% | 98.22% | 99.22% | 98.72% |
| Pipeline (Agent 1 + Agent 2) | 97.39% | 98.20% | 97.04% | 97.61% |

**Exécution :**
```bash
python -m src.train_agent2 --train data/UNSW_NB15_training-set.csv --test data/UNSW_NB15_testing-set.csv --agent1 data/agent1_results.csv --cell gru
```

## 5. Technologies utilisées

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Google Colab
- Visual Studio Code
- Git et GitHub

## 6. Structure du projet

```text
siem-agentique/
├── data/
│   ├── agent1_results.csv
│   └── agent2_results.csv
├── demo/
├── docs/
├── notebooks/
│   └── Agent1_Fast_Detection.ipynb
├── saved_models/
│   └── agent2_gru.keras
├── src/
│   ├── models/
│   │   ├── naive_bayes.py
│   │   ├── logistic_regression.py
│   │   └── rnn_model.py
│   ├── preprocessing/
│   │   ├── preprocess.py
│   │   └── sequences.py
│   ├── results/
│   │   └── evaluation.py
│   ├── main.py
│   └── train_agent2.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 7. Dataset

Le projet utilise le dataset UNSW-NB15.

Les fichiers CSV originaux sont volumineux et ne sont pas inclus dans le dépôt GitHub. Ils doivent être téléchargés séparément pour reproduire l'entraînement.

## 8. Équipe

Projet réalisé par une équipe de trois membres, avec une architecture multi-agents spécialisée dans la détection, l'analyse comportementale et la réponse aux cybermenaces.

