# SIEM Agentique — Chasse autonome aux cybermenaces

Projet de détection, d'analyse et de réponse à partir du dataset **UNSW-NB15**.
Trois agents spécialisés sont enchaînés par un **orchestrateur unique** ; chacun
sauvegarde son modèle ou son bundle, et un mécanisme d'inférence permet de traiter
de nouveaux événements sans réentraînement.

```text
Flux réseau → Agent 1 (flux isolé) → Agent 2 (séquence de 10 flux) → Agent 3 (décision) → réponse simulée
                Logistic Regression        GRU                         Decision Tree
```

Un dashboard statique sombre rejoue ces résultats : cinq pages, graphiques Plotly
embarqués et analyse complète des **82 332 événements** du test (section 5).

## 1. Résultats obtenus (vrai jeu UNSW-NB15)

| Agent | Modèle | Accuracy | Précision | Rappel | F1 |
|---|---|---:|---:|---:|---:|
| Agent 1 | Gaussian Bayes | 55,59 % | 99,98 % | 19,34 % | 32,41 % |
| Agent 1 | Logistic Regression | 81,18 % | 75,47 % | 97,52 % | 85,09 % |
| Agent 2 | GRU seul (fenêtre 10) | 98,55 % | 98,14 % | 99,25 % | 98,69 % |
| Pipeline | Agent 1 + Agent 2 | 97,30 % | 98,11 % | 96,96 % | 97,53 % |

Décision multi-classe de l'Agent 3 (test indépendant, protocole sans fuite OOF) :

| Agent | Modèle | Accuracy | F1 macro | Coût moyen | Fausse isolation |
|---|---|---:|---:|---:|---:|
| Agent 3 | Decision Tree (OOF) | 93,03 % | 91,76 % | 0,168 | 0,72 % |

L'Agent 3 est entraîné et évalué selon un protocole sans fuite :

- les Agents 1 et 2 produisent des prédictions **hors échantillon** sur les
  175 341 lignes du train (5 plis stratifiés, `src/make_oof.py`) ;
- l'Agent 3 apprend sur ces prédictions OOF, **jamais sur le test** ;
- il est jugé sur les 82 332 lignes du test, également jamais vues pendant son
  entraînement : **accuracy 93,03 %**, **F1 macro 91,76 %**, coût moyen 0,168,
  fausse isolation 0,72 %. En vue binaire, le F1 passe de 97,53 % (pipeline)
  à **98,38 %**.

Contrôles documentés dans les rapports :

- OOF Agent 2 sur le train : 97,18 % ; Agent 2 sur le test : 98,55 % ;
- `--window 1` fait tomber l'Agent 2 de 98,55 % à 82,97 % ;
- **test mélangé** : le GRU passe de 98,55 % à **62,57 %** (-35,98 points).
  Le score exploite massivement l'ordre du CSV (99,995 % de lignes
  consécutives de même label), et non un comportement temporel réel ;
- **Random Forest** sur événements isolés : 88,75 %. La non-linéarité explique
  l'essentiel ; l'effet fenêtre n'ajoute que ~9,8 points ;
- jeu `agents` (sans contexte du flux) : F1 macro 65,54 %, soit 26,22 points
  de moins que `full` ; stress-test `block` (30 % dernières lignes du test) :
  F1 macro 87,24 %.

L'Agent 1 est justifié par son rôle de **filtre rapide** demandé dans le sujet, pas
par l'accuracy : filtrer avant le GRU évite 28,85 % d'appels et environ 37 % de temps
de calcul (mesure de conception, le pipeline actuel appelle encore le GRU sur tout).

Tous les chiffres sont reproductibles depuis les fichiers `docs/agent*_metrics.json`
et `docs/oof_metrics.json`. Rapports : `docs/agent1_report.md`,
`docs/agent2_report.md`, `docs/agent3_report.md`, `docs/robustness_report.md`.

## 2. Installation et données

```bash
pip install -r requirements.txt
```

Versions testées : Python 3.13, numpy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1,
TensorFlow CPU 2.20.0, Keras 3.15.1, Plotly 5.24.1.

Le dataset n'est pas versionné (les deux CSV font plus de 47 Mo). Le placer dans
`data/raw/` ; voir `data/README.md` pour le lien de téléchargement, la mise en
correspondance des fichiers et les empreintes SHA-256. Attention : le miroir utilisé
inverse les noms `training` et `testing` ; le fichier de 175 341 lignes est
l'entraînement, celui de 82 332 lignes est le test.

Référence : Moustafa, N. et Slay, J., « UNSW-NB15: a comprehensive data set for
network intrusion detection systems », MilCIS 2015.

## 3. Exécuter la chaîne complète

```bash
python -m src.run_pipeline \
  --train data/raw/UNSW_NB15_training-set.csv \
  --test  data/raw/UNSW_NB15_testing-set.csv
```

L'orchestrateur enchaîne :

1. `src.main.train_agent1` — entraîne Bayes + Logistic Regression, écrit
   `outputs/agent1_results.csv` et sauvegarde modèle + encodeur + scaler ;
2. `src.train_agent2` — GRU sur fenêtres de 10, écrit `outputs/agent2_results.csv` ;
3. `src.make_oof` — prédictions out-of-fold des Agents 1 et 2 sur le train
   (`outputs/agent1_oof_train.csv`, `outputs/agent2_oof_train.csv`) ;
4. `src.train_agent3` — arbre entraîné sur les OOF, évalué sur le test.

Options utiles : `--skip_agent2` (réutiliser le CSV existant), `--skip_oof`
(réutiliser les OOF existants), `--oof_folds 5`, `--ablation_window1`,
`--feature_set agents`, `--split block`, `--no_tune`, `--seed`, `--epochs`,
`--window`.

Commandes individuelles :

```bash
python -m src.main        --train data/raw/UNSW_NB15_training-set.csv --test data/raw/UNSW_NB15_testing-set.csv
python -m src.train_agent2 --train data/raw/UNSW_NB15_training-set.csv --test data/raw/UNSW_NB15_testing-set.csv --agent1 outputs/agent1_results.csv
python -m src.make_oof
python -m src.train_agent3
python -m src.train_agent3 --feature_set agents --tag agents
python -m src.train_agent3 --split block --tag block
```

Test de fumée sur données synthétiques (sans dataset) :

```bash
python -m tests.test_agent3_smoke
```

Contrôles de robustesse de l'Agent 2 (test mélangé, Random Forest, latence) :

```bash
python -m src.evaluate_robustness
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
python demo/agent3_demo.py --test data/raw/UNSW_NB15_testing-set.csv --n 15
```

Voir `demo/README.md` et `notebooks/README.md`.

## 5. Dashboard d'exécution

Le dashboard est une page HTML autonome, générée **après** l'exécution du
pipeline. Il ne parle à aucun SIEM et ne modifie aucun hôte : il rejoue les
artefacts (`outputs/agent*_results.csv`, `docs/*_metrics.json` et le résumé de
simulation) dans une interface sombre à cinq onglets. Plotly est embarqué dans
le fichier : aucun serveur applicatif ni Streamlit n'est nécessaire.

### Lancer le dashboard

```bash
# 1. Installer les dépendances (plotly inclus)
pip install -r requirements.txt

# 2. Exécuter le pipeline si les artefacts ne sont pas déjà présents
python -m src.run_pipeline \
  --train data/raw/UNSW_NB15_training-set.csv \
  --test  data/raw/UNSW_NB15_testing-set.csv

# 3. Générer le dashboard
python -m src.make_dashboard
```

Ouvrez ensuite `docs/dashboard.html` directement dans un navigateur. Pour le
servir localement :

```bash
python -m http.server 8765
# http://127.0.0.1:8765/docs/dashboard.html
```

`src/make_dashboard.py` appelle `src/dashboard_data.py`, qui lit les artefacts,
vérifie les colonnes et aligne les contrats Agent 1 / Agent 2 par position
(`event_id 0` ↔ `id 1`). Le payload intermédiaire `outputs/dashboard_data.json`
est régénéré à chaque exécution et ignoré par Git. Les champs absents sont omis :
aucun horodatage ni durée n'est inventé.

### Les cinq pages

| Page | Contenu |
|---|---|
| Vue d'ensemble | KPI du test, taux de détection, comparaison des agents et répartition des décisions. |
| Analyse des événements | Les **82 332 événements du test**, avec recherche, filtres et pagination de 25 lignes. |
| Performance des agents | Matrices de confusion, précisions OOF, ablations et latence GRU enregistrée. |
| Décisions de sécurité | Sévérité dérivée, actions simulées, coûts, fausse isolation (0,72 %) et erreurs critiques. |
| Exécution du pipeline | Étapes du pipeline, artefacts consommés et contrôles d'intégrité. |

> **Rappel de périmètre** : l'isolation est simulée. Aucun hôte, firewall ou SIEM
> réel n'est modifié. UNSW-NB15 ne contient ni IP ni horodatage : les 82 332
> lignes sont affichées dans leur ordre d'origine, sans temps ni durée supposés.

### Aperçus

![Vue d'ensemble du dashboard](docs/screenshots/dashboard-01-vue-ensemble.png)

![Analyse des événements](docs/screenshots/dashboard-02-evenements.png)

![Performance des agents](docs/screenshots/dashboard-03-agents.png)

![Réponse simulée](docs/screenshots/dashboard-04-reponse.png)

![Traçabilité de l'exécution](docs/screenshots/dashboard-05-execution.png)

## 6. Structure du dépôt

```text
siem-agentique/
├── data/
│   ├── README.md                     # source, tailles et SHA-256 du dataset
│   └── raw/                          # UNSW-NB15 bruts, IGNORÉS par Git
├── outputs/
│   ├── README.md                     # schémas des contrats entre agents
│   ├── agent1_results.csv            # Agent 1 -> Agent 2 (test)
│   ├── agent2_results.csv            # Agent 2 -> Agent 3 (test)
│   ├── agent1_oof_train.csv          # Agent 1 OOF sur le train
│   ├── agent2_oof_train.csv          # Agent 2 OOF sur le train
│   ├── agent3_results.csv            # décisions + colonne agent3_reason
│   ├── agent3_simulation_summary.json
│   └── dashboard_data.json           # payload du dashboard (IGNORÉ par Git)
├── demo/
│   ├── README.md
│   ├── agent3_demo.py                # rejeu d'événements
│   └── predict_new_events.py         # inférence sur nouveaux événements
├── docs/
│   ├── README.md
│   ├── agent1_report.md / agent1_metrics.json
│   ├── agent2_report.md / agent2_metrics.json / agent2_metrics_window1.json
│   ├── oof_metrics.json              # précision des prédictions OOF
│   ├── robustness_report.md / robustness_metrics.json
│   ├── agent3_report.md / agent3_metrics.json / agent3_metrics_agents.json
│   │                    / agent3_metrics_block.json / agent3_tree_rules.txt
│   ├── agent3_confusion_matrix.png / agent3_tree.png
│   ├── dashboard.html                # dashboard statique (Plotly embarqué)
│   └── screenshots/                  # captures utilisées dans ce README
├── notebooks/
│   ├── README.md
│   ├── Agent1_Fast_Detection.ipynb
│   ├── Agent2_Behavioral_Analysis.ipynb
│   └── Agent3_Decision_Agent.ipynb   # protocole OOF -> test indépendant
├── saved_models/
│   ├── agent1_logistic_regression.joblib   # modèle + encodeur + scaler
│   ├── agent2_gru.keras                    # fenêtre 10 (ablations _w1...)
│   └── agent3_decision_tree.joblib         # arbre + noms de features + politique
├── src/
│   ├── main.py                       # Agent 1, entraînement et inférence
│   ├── run_pipeline.py               # orchestrateur des 3 agents
│   ├── train_agent2.py / train_agent3.py
│   ├── make_oof.py                   # prédictions out-of-fold sur le train
│   ├── evaluate_robustness.py        # mélange du test, Random Forest, latence
│   ├── dashboard_data.py / make_dashboard.py  # génération du dashboard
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

## 7. Limites à connaître avant toute présentation

- les prédictions OOF sont une approximation : le GRU voit des voisinages
  reconstruits à partir des lignes du pli, pas une vraie chronologie ;
- 1 302 lignes identiques sont partagées entre train et test. Cela peut encore
  avantager légèrement le pipeline, malgré le protocole OOF ;
- UNSW-NB15 est un dataset de laboratoire de 2015, sans IP ni horodatage.
  Mélanger le test fait chuter le GRU de 98,55 % à 62,57 % : le score dépend
  de l'ordre du fichier ;
- le filtrage par l'Agent 1 est documenté comme gain de temps potentiel, mais le
  pipeline appelle encore le GRU sur tous les événements ;
- la cible de l'Agent 3 (`Monitor`/`Alert`/`Isolate`) est une politique de réponse
  choisie dans `src/agent3_config.py`, pas une vérité du dataset ;
- `ResponseSimulator` est un jouet pédagogique : hôtes fictifs, coûts d'erreur
  supposés, aucune action réelle ;
- les scores ne sont pas moyennés sur plusieurs graines ; il n'existe pas de CI
  ni de gestion SOC/ingestion temps réel.

Positionnement : prototype ML multi-agents crédible et reproductible, **pas**
un SIEM de production prêt à déployer.

## 8. Équipe

| Membre | Rôle |
|---|---|
| TCHAMAKDJI Chaimaa [chaimaa-dev26] | Agent 1 – Fast Detection |
| BENTERKIA Ilyes [ilyes-ily] | Agent 2 – Behavioral Analysis |
| Bellahcene Malik [wshmalik] | Agent 3 – Decision Agent et consolidation du dépôt |

## 9. Licence

Le code est publié sous licence MIT. Le dataset UNSW-NB15 n'est pas inclus dans le dépôt
et reste soumis aux conditions de ses auteurs (citation de Moustafa et Slay, MilCIS 2015 ;
usage commercial à convenir avec les auteurs).
