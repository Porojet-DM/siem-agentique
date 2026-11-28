# Agent 3 – Decision Agent : notes pour le rapport technique

## 1. Rôle dans le système
L'Agent 1 juge chaque flux réseau isolément (Recall élevé, beaucoup de fausses alertes). L'Agent 2 apporte du contexte
avec une séquence de 10 flux. L'Agent 3 transforme ces signaux en **décision opérationnelle** : surveiller, alerter ou isoler.

```
Flux réseau → Agent 1 → Agent 2 → Agent 3 (Decision Tree) → Monitor / Alert / Isolate → réponse simulée
```

## 2. Données
- Entrée principale : `data/agent2_results.csv` (82 332 lignes, ordre du jeu de test UNSW-NB15) :
  `agent1_prediction`, `agent1_attack_probability`, `agent2_prediction`, `agent2_attack_probability`, `confirmed_attack`.
- Entrée complémentaire : `UNSW_NB15_testing-set.csv` (mêmes lignes, même ordre) : contexte du flux, `label`, `attack_cat`.
- Un test de cohérence compare la sortie de l'Agent 2 aux labels du jeu de test : si les deux fichiers ne sont pas alignés,
  le script affiche un avertissement.

## 3. Politique de réponse (cible de l'arbre)
| Vérité terrain | Décision attendue |
|---|---|
| Normal | Monitor |
| Generic, Fuzzers, Reconnaissance, Analysis | Alert |
| Exploits, DoS, Backdoor, Shellcode, Worms | Isolate |

Choix de projet, modifiable dans `src/agent3_config.py`. Justification à rédiger (exemples : un `Worm` ou un `Shellcode`
se propage ou donne un accès à la machine, il faut couper l'hôte ; un `Fuzzer` ou une `Reconnaissance` demandent
l'attention d'un analyste sans justifier une coupure).

## 4. Features
- Signaux des agents : probabilités des Agents 1 et 2, drapeaux d'attaque, `confirmed_attack`, accord entre agents,
  moyenne et écart des probabilités.
- Contexte du flux (jeu `full`) : durée, paquets, octets, débit, TTL, charges, compteurs de connexions (`ct_*`),
  protocole (tcp / udp / autre), service connu ou non.
- Le contexte sert surtout à distinguer la **sévérité** (Alert ou Isolate), que les agents 1 et 2, qui ne répondent
  qu'à « attaque ou non », ne peuvent pas donner. Le jeu `agents` permet de mesurer ce que l'arbre obtient sans ce contexte.

## 5. Découpage et entraînement
- Les Agents 1 et 2 ont été entraînés sur le fichier d'entraînement : leurs sorties sur le fichier de test sont hors échantillon.
- L'Agent 3 apprend sur 70 % du fichier de test (découpage stratifié sur la décision) et est évalué sur 30 %.
  La colonne `agent3_split` de `data/agent3_results.csv` indique quelles lignes ont été vues.
- Recherche d'hyper-paramètres par validation croisée à 5 plis (F1 macro) : `max_depth` ∈ {4, 6, 8},
  `min_samples_leaf` ∈ {20, 100, 300}, `criterion` ∈ {gini, entropy}, `class_weight` ∈ {aucun, balanced}.

## 6. Résultats (jeu de test, hold-out) — à compléter avec les valeurs réelles
Après exécution de `python -m src.train_agent3 ...`, reprendre les valeurs de `docs/agent3_metrics.json`.

Vue 3 classes :

| Indicateur | Valeur |
|---|---:|
| Accuracy | XX % |
| F1 macro | XX % |
| Coût moyen par événement | XX |
| Taux de fausse isolation (hôte sain isolé) | XX % |
| Taux d'attaque critique seulement « surveillée » | XX % |

Vue binaire (attaque / pas attaque) sur les mêmes lignes du hold-out :

| Modèle | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Agent 1 seul | XX % | XX % | XX % | XX % |
| Agent 2 seul | XX % | XX % | XX % | XX % |
| Pipeline (Agent 1 + Agent 2) | XX % | XX % | XX % | XX % |
| Agent 3 (décision ≠ Monitor) | XX % | XX % | XX % | XX % |

À insérer : matrice de confusion (`docs/agent3_confusion_matrix.png`), arbre (`docs/agent3_tree.png`),
règles (`docs/agent3_tree_rules.txt`).

Points à commenter :
- Quelles features l'arbre utilise-t-il en premier ? Les probabilités des agents ou le contexte du flux ?
- Quelles catégories d'attaque sont confondues entre `Alert` et `Isolate` ?
- Comparaison jeu `full` et jeu `agents` (`--feature_set agents`).
- Quel est le coût des erreurs critiques, et que change une autre pondération des classes ?

## 7. Simulation de la réponse
`src/simulation/response.py` : `Monitor` → surveillance de routine ; `Alert` → ticket SOC (P2 si la confiance est ≥ 0,9,
sinon P3) ; `Isolate` → mise en quarantaine de l'hôte (ou « déjà isolé »). Aucune action réelle. Les hôtes sont simulés
(`host-000` … `host-249`) car UNSW-NB15 ne contient pas d'adresse IP. Résumé dans `data/agent3_simulation_summary.json`.

## 8. Limites
- La cible dépend de la politique de réponse choisie, pas d'une vérité du dataset.
- Entraînement et évaluation sur deux parties du même fichier de test (les sorties des Agents 1 et 2 n'existent que là).
  Amélioration possible : prédictions hors échantillon des Agents 1 et 2 sur le fichier d'entraînement.
- Les coûts d'erreur (`COST`) sont des hypothèses pédagogiques.
- Dataset historique (2015), généré en laboratoire.

## 9. Référence
Moustafa, N. et Slay, J. « UNSW-NB15: a comprehensive data set for network intrusion detection systems »,
MilCIS, 2015.
