# Agent 3 – Decision Agent : rapport technique

## 1. Rôle
Dernier maillon : à partir des signaux des Agents 1 et 2, il prend une décision
opérationnelle et simule la réponse :

- `Monitor` → surveillance continue ;
- `Alert` → ticket SOC (P2 si confiance ≥ 0,9, sinon P3) ;
- `Isolate` → quarantaine de l'hôte simulé.

## 2. Données et cible
- Entrée : `outputs/agent2_results.csv` (82 332 lignes, même ordre que le test UNSW-NB15).
- Le test apporte le contexte du flux et la vérité terrain.
- Cible de la politique de réponse (`src/agent3_config.py`) :
  normal → Monitor ; Generic/Fuzzers/Reconnaissance/Analysis → Alert ;
  Exploits/DoS/Backdoor/Shellcode/Worms → Isolate.
  **Il s'agit d'un choix de projet, pas d'une vérité du dataset.**

## 3. Méthode
- Arbre de décision, hyper-paramètres choisis par validation croisée 5 plis (F1 macro) :
  {'class_weight': 'balanced', 'criterion': 'gini', 'max_depth': 8, 'min_samples_leaf': 20}.
- Jeu `full` : 8 signaux des agents + 22 variables de contexte. Jeu `agents` : 8 signaux seuls.
- Hold-out aléatoire stratifié 70/30 (57,632 / 24,700 lignes) ;
  variante `block` : 30 % dernières lignes, contiguës.

## 4. Résultats principaux (jeu `full`, split aléatoire)

| Indicateur | Valeur |
|---|---:|
| Accuracy | 93.51 % |
| F1 macro | 92.16 % |
| Precision macro | 91.62 % |
| Recall macro | 93.50 % |
| Coût moyen par événement | 0.162 |
| Fausse isolation (hôte sain isolé) | 0.69 % |
| Attaque critique seulement surveillée | 0.76 % |

Matrice de confusion (lignes = vérité, colonnes = prédiction ; Monitor / Alert / Isolate) :

```text
[10919, 104, 77]
[81, 7482, 1169]
[37, 136, 4695]
```

## 5. Comparaison des configurations

| Configuration | Accuracy | F1 macro | Coût | Fausse isolation | Critique surveillée |
|---|---:|---:|---:|---:|---:|
| full + random | 93.51 % | 92.16 % | 0.162 | 0.69 % | 0.76 % |
| agents + random | 81.73 % | 76.15 % | 0.472 | 0.32 % | 0.49 % |
| full + block | 91.52 % | 85.94 % | 0.217 | 2.81 % | 1.22 % |

Le passage de `full` à `agents` coûte 16.00 points
de F1 macro : la sévérité ne peut pas être déduite des deux agents seuls. Le split
par blocs coûte 6.22 points de F1 macro et
fait passer la fausse isolation de 0.69 %
à 2.81 % : le hold-out aléatoire
était donc un peu optimiste, probablement à cause des doublons du dataset.

## 6. Features les plus utilisées (jeu `full`)
- `a2_attack_prob` : 0.5544
- `proto_udp` : 0.2819
- `prob_mean` : 0.0389
- `sttl` : 0.0328
- `sbytes` : 0.0255
- `ct_srv_dst` : 0.0222
- `sload` : 0.0210
- `ct_srv_src` : 0.0091

`a2_attack_prob` arrive en tête, ce qui est attendu. Mais `proto_udp` pèse
0.2819 : une part importante de la décision
vient du protocole, donc du type d'attaque, plutôt que de l'accord entre agents.
L'Agent 3 n'est donc **pas seulement** un classifieur de sévérité, mais cette limite
est réelle et doit rester visible : la configuration `agents` montre ce qu'il reste
quand on retire ce contexte.

## 7. Vue binaire sur les mêmes lignes du hold-out

| Modèle | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Agent 1 alone | 80.99 % | 75.35 % | 97.32 % | 84.94 % |
| Agent 2 alone | 98.53 % | 98.17 % | 99.19 % | 98.68 % |
| Pipeline (Agent 1 AND Agent 2) | 97.19 % | 98.13 % | 96.74 % | 97.43 % |
| Agent 3 (decision != Monitor) | 98.79 % | 98.68 % | 99.13 % | 98.90 % |

L'Agent 3 améliore la vue binaire du pipeline (97.43 %
→ 98.90 %) et ajoute la granularité
Monitor / Alert / Isolate.

## 8. Journal des décisions (explicabilité par événement)

`outputs/agent3_results.csv` contient une colonne `agent3_reason` : ce sont les
dernières conditions rencontrées sur le chemin de l'arbre pour cette ligne, par
exemple `a2_attack_prob <= 0.812; proto_udp > 0.500 -> Isolate`. Avec la décision,
la confiance et l'action, chaque ligne forme un journal lisible par un analyste.
Les règles globales sont dans `docs/agent3_tree_rules.txt`.

## 9. Simulation de la réponse
`ResponseSimulator` ne touche à aucun système réel. Les hôtes sont fictifs
(`host-000`…`host-249`), car UNSW-NB15 n'a pas d'IP.
Résumé : {'continue_monitoring': 36801, 'notify_soc': 25851, 'isolate_host': 250, 'already_isolated': 19430}. Les coûts du fichier `agent3_config.py` sont des
hypothèses pédagogiques, pas des mesures métier.

## 10. Limites
- Entraînement et évaluation sur deux parties du même fichier de test : il n'existe
  pas de jeu entièrement inédit. Amélioration possible : prédictions hors échantillon
  des Agents 1 et 2 sur le fichier d'entraînement.
- Cible déduite de `attack_cat` selon une politique choisie.
- Dataset avec doublons (1 302 lignes identiques partagées train/test) et ordre des
  lignes très informatif ; le split `block` est un stress-test, pas une solution.
- Simulation jouet : hôtes fictifs, coûts supposés.

## 11. Reproduire
```bash
python -m src.train_agent3 --agent2 outputs/agent2_results.csv --test data/raw/UNSW_NB15_testing-set.csv
python -m src.train_agent3 --agent2 outputs/agent2_results.csv --test data/raw/UNSW_NB15_testing-set.csv --feature_set agents --tag agents --out outputs/agent3_results.csv
python -m src.train_agent3 --agent2 outputs/agent2_results.csv --test data/raw/UNSW_NB15_testing-set.csv --split block --tag block --out outputs/agent3_results.csv
```
Métriques brutes : `docs/agent3_metrics.json`, `docs/agent3_metrics_agents.json`,
`docs/agent3_metrics_block.json`. Règles de l'arbre : `docs/agent3_tree_rules.txt`.

## 12. Référence
Moustafa, N. et Slay, J., « UNSW-NB15: a comprehensive data set for network intrusion
detection systems », MilCIS, 2015.
