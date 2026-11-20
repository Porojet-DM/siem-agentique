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

## 4. Technologies utilisées

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Google Colab
- Visual Studio Code
- Git et GitHub

## 5. Structure du projet

```text
siem-agentique/
├── data/
│   └── agent1_results.csv
├── demo/
├── docs/
├── notebooks/
│   └── Agent1_Fast_Detection.ipynb
├── src/
│   ├── models/
│   │   ├── naive_bayes.py
│   │   └── logistic_regression.py
│   ├── preprocessing/
│   │   └── preprocess.py
│   ├── results/
│   │   └── evaluation.py
│   └── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 6. Dataset

Le projet utilise le dataset UNSW-NB15.

Les fichiers CSV originaux sont volumineux et ne sont pas inclus dans le dépôt GitHub. Ils doivent être téléchargés séparément pour reproduire l'entraînement.

## 7. Équipe

Projet réalisé par une équipe de trois membres, avec une architecture multi-agents spécialisée dans la détection, l'analyse comportementale et la réponse aux cybermenaces.