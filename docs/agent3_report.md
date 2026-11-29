# Agent 3 – Decision Agent : rapport technique

## 1. Rôle
Dernier maillon : à partir des signaux des Agents 1 et 2, il prend une décision
opérationnelle et simule la réponse :

- `Monitor` → surveillance continue ;
- `Alert` → ticket SOC (P2 si confiance ≥ 0,9, sinon P3) ;
- `Isolate` → quarantaine de l'hôte simulé.

## 2. Données et cible

- **Entraînement** : `outputs/agent2_oof_train.csv` (175 341 lignes), prédictions
  hors échantillon des Agents 1 et 2 sur le fichier `UNSW_NB15_training-set.csv`.
  Ces prédictions sont produites par `src/make_oof.py` avec 5 plis stratifiés :
  Agents 1 et 2 sont entraînés sur 4 plis et prédisent le 5ᵉ, jamais vu.
- **Évaluation** : `outputs/agent2_results.csv` (82 332 lignes) et
  `UNSW_NB15_testing-set.csv`, jamais utilisés pour entraîner l'Agent 3 ni pour
  choisir ses hyper-paramètres.
- Cible de la politique de réponse (`src/agent3_config.py`) : normal → Monitor ;
  Generic/Fuzzers/Reconnaissance/Analysis → Alert ;
  Exploits/DoS/Backdoor/Shellcode/Worms → Isolate.
  **Il s'agit d'un choix de projet, pas d'une vérité du dataset.**

Contrôle du protocole : Agent 2 atteint 97,18 % en OOF sur le train et 98,55 %
sur le test ; Agent 1 atteint 93,57 % en OOF (`docs/oof_metrics.json`).

## 3. Méthode

- Les lignes du pli OOF sont remises dans l'ordre du fichier avant de construire
  les fenêtres de l'Agent 2, pour garder un voisinage cohérent.
- Arbre de décision, hyper-paramètres choisis par validation croisée 5 plis
  (F1 macro) sur les seules données OOF du train :
  `{'class_weight': None, 'criterion': 'gini', 'max_depth': 8, 'min_samples_leaf': 20}`.
- Jeu `full` : 8 signaux des agents + 22 variables de contexte. Jeu `agents` :
  8 signaux seuls.
- Stress-test `block` : 30 % dernières lignes **du test** (24 699 lignes).
  Ce n'est pas un découpage d'entraînement.

## 4. Résultats principaux (jeu `full`, test indépendant)

| Indicateur | Valeur |
|---|---:|
| Accuracy | 93,03 % |
| Precision macro | 91,13 % |
| Recall macro | 92,72 % |
| F1 macro | 91,76 % |
| Coût moyen par événement | 0,1677 |
| Fausse isolation (hôte sain isolé) | 0,72 % |
| Attaque critique seulement surveillée | 0,27 % |

Matrice de confusion (lignes = vérité, colonnes = prédiction ; Monitor / Alert / Isolate) :

```text
[35891,   844, 265]
[  332, 25544, 3230]
[   43,  1028, 15155]
```

## 5. Comparaison des configurations

| Configuration | Accuracy | F1 macro | Coût | Fausse isolation | Critique surveillée |
|---|---:|---:|---:|---:|---:|
| full + test indépendant | 93,03 % | 91,76 % | 0,1677 | 0,72 % | 0,27 % |
| agents + test indépendant | 71,43 % | 65,54 % | 0,6810 | 0,40 % | 0,62 % |
| full + block (30 % fin du test) | 92,34 % | 87,24 % | 0,1797 | 1,35 % | 1,40 % |

Le passage de `full` à `agents` coûte **26,22 points** de F1 macro : la sévérité
ne peut pas être déduite des deux agents seuls. Le stress-test par blocs coûte
4,52 points de F1 macro et fait passer la fausse isolation de 0,72 % à 1,35 % :
le test contient des doublons et un ordre très informatif.

## 6. Features les plus utilisées (jeu `full`)

- `a2_attack_prob` : 0,5515
- `proto_udp` : 0,2503
- `a1_attack_prob` : 0,0985
- `sttl` : 0,0260
- `sbytes` : 0,0219
- `ct_srv_dst` : 0,0198
- `sload` : 0,0142
- `dbytes` : 0,0056
- `rate` : 0,0050

`a2_attack_prob` arrive en tête, ce qui est attendu. Mais `proto_udp` pèse
0,2503 : une part importante de la décision vient du protocole, donc du type
d'attaque, plutôt que de l'accord entre agents. L'Agent 3 n'est donc **pas
seulement** un classifieur de sévérité ; la configuration `agents` montre ce qu'il
reste quand on retire ce contexte.

## 7. Vue binaire sur le test indépendant

| Modèle | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Agent 1 seul | 81,18 % | 75,47 % | 97,52 % | 85,09 % |
| Agent 2 seul | 98,55 % | 98,14 % | 99,25 % | 98,69 % |
| Pipeline (Agent 1 AND Agent 2) | 97,30 % | 98,11 % | 96,96 % | 97,53 % |
| Agent 3 (decision ≠ Monitor) | 98,20 % | 97,59 % | 99,17 % | 98,38 % |

L'Agent 3 améliore la vue binaire du pipeline (97,53 % → 98,38 %) et ajoute la
granularité Monitor / Alert / Isolate. Il ne remplace pas l'Agent 2 : il s'appuie
sur sa probabilité d'attaque.

## 8. Journal des décisions (explicabilité par événement)

`outputs/agent3_results.csv` contient une colonne `agent3_reason` : ce sont les
dernières conditions rencontrées sur le chemin de l'arbre pour cette ligne, par
exemple `a2_attack_prob <= 0.812; proto_udp > 0.500 -> Isolate`. Avec la décision,
la confiance et l'action, chaque ligne forme un journal lisible par un analyste.
La colonne `agent3_split` vaut `test` pour les lignes évaluées et `test_excluded`
pour les autres dans la variante `block`. Les règles globales sont dans
`docs/agent3_tree_rules.txt`.

## 9. Simulation de la réponse

`ResponseSimulator` ne touche à aucun système réel. Les hôtes sont fictifs
(`host-000`…`host-249`), car UNSW-NB15 n'a pas d'IP.
Résumé : `{'continue_monitoring': 36266, 'notify_soc': 27416, 'isolate_host': 250, 'already_isolated': 18400}`.
Les coûts du fichier `agent3_config.py` sont des hypothèses pédagogiques, pas des
mesures métier.

## 10. Limites

- Protocole corrigé : plus d'entraînement sur le test. Reste que les OOF sont une
  approximation (voisinages reconstruits, pas une vraie chronologie).
- 1 302 lignes identiques sont partagées entre train et test ; le score peut
  encore être légèrement optimiste.
- Cible déduite de `attack_cat` selon une politique choisie.
- Le `block` est un stress-test sur le test, pas une solution au problème d'ordre.
- Simulation jouet : hôtes fictifs, coûts supposés, aucune action réelle.

## 11. Reproduire

```bash
python -m src.make_oof
python -m src.run_pipeline --skip_oof
python -m src.train_agent3 --feature_set agents --tag agents
python -m src.train_agent3 --split block --tag block
```

Métriques brutes : `docs/oof_metrics.json`, `docs/agent3_metrics.json`,
`docs/agent3_metrics_agents.json`, `docs/agent3_metrics_block.json`. Règles de
l'arbre : `docs/agent3_tree_rules.txt`.

## 12. Référence

Moustafa, N. et Slay, J., « UNSW-NB15: a comprehensive data set for network intrusion
detection systems », MilCIS, 2015.