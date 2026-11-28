# SIEM Agentique – Agent 1 : Fast Detection

Cette branche contient uniquement le travail de l'**Agent 1** (détection rapide) du projet
SIEM Agentique de chasse autonome aux cybermenaces.

## 1. Rôle de l'Agent 1

L'Agent 1 est le premier filtre du système. Il analyse chaque flux réseau **isolément** et décide
s'il est **Normal** ou une **Attack**, avec une probabilité d'attaque. Ses alertes sont ensuite
confirmées ou rejetées par l'Agent 2 (analyse de séquences).

```text
Flux réseau → Agent 1 (flux isolé) → alerte ? → Agent 2 → Agent 3
```

## 2. Méthode

- **Dataset :** UNSW-NB15 (partition officielle apprentissage / test).
- **Prétraitement :**
  - Suppression des colonnes inutiles.
  - One-Hot Encoding des variables catégorielles (`proto`, `service`, `state`).
  - Normalisation avec StandardScaler.
- **Modèles :** Gaussian Naive Bayes et Logistic Regression.
- **Métriques :** Accuracy, Precision, Recall, F1-score, matrice de confusion.

## 3. Résultats (jeu de test)

| Modèle | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Naive Bayes | 55.59% | 99.98% | 19.34% | 32.41% |
| Logistic Regression | 81.23% | 75.48% | 97.63% | 85.14% |

La Logistic Regression est le meilleur modèle global : son Recall élevé permet de détecter presque
toutes les attaques, mais sa Precision moyenne génère des fausses alertes. Le Naive Bayes est très
précis mais manque la majorité des attaques.

## 4. Sortie pour les agents suivants

`data/agent1_results.csv` : prédiction (`Normal` / `Attack`) et probabilité d'attaque pour chaque
flux du jeu de test (82 332 lignes, dans l'ordre du fichier de test).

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

## 6. Exécution

1. Installer les dépendances : `pip install -r requirements.txt`
2. Télécharger le dataset UNSW-NB15 (fichiers `UNSW_NB15_training-set.csv` et
   `UNSW_NB15_testing-set.csv`) et les placer dans `data/` (non inclus dans le dépôt).
3. Lancer l'entraînement : `python -m src.main` *(à confirmer par le membre 1, auteur de `main.py`)*.
   Le notebook `notebooks/Agent1_Fast_Detection.ipynb` reproduit la même démarche.

## 7. Technologies

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Google Colab, Visual Studio Code, Git et GitHub.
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

