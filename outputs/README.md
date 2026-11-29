# `outputs/` — fichiers de passage et résultats (versionnés)

Les entrées brutes sont dans `data/raw/`. Ce dossier contient uniquement les
**sorties** du pipeline. Les colonnes ci-dessous sont les contrats entre agents.

## `agent1_results.csv` — Agent 1 → Agent 2 (test)

82 332 lignes, une par événement du test, **dans le même ordre que le CSV brut**.

| Colonne | Type | Description |
|---|---|---|
| `event_id` | int | Index de la ligne dans le test (0 … 82 331) |
| `prediction` | str | `Normal` ou `Attack` (Logistic Regression) |
| `attack_probability` | float | Probabilité d'attaque, seuil implicite 0,5 |
| `agent` | str | Toujours `Agent 1` |

## `agent2_results.csv` — Agent 2 → Agent 3 (test)

82 332 lignes, **même ordre** (la fenêtre de 10 est construite à partir de cet ordre).

| Colonne | Type | Description |
|---|---|---|
| `event_id` | int | Index de la ligne dans le test |
| `agent1_prediction` | str | Copie du contrat Agent 1 |
| `agent1_attack_probability` | float | Copie du contrat Agent 1 |
| `agent2_prediction` | str | `Normal` ou `Attack` (GRU) |
| `agent2_attack_probability` | float | Probabilité d'attaque du GRU |
| `confirmed_attack` | bool | `Agent 1 = Attack` **ET** `Agent 2 = Attack` |

## Fichiers OOF sur le train (entrée de l'Agent 3)

Produits par `python -m src.make_oof`. Mêmes schémas que ci-dessus, mais 175 341
lignes correspondant à `UNSW_NB15_training-set.csv` et des prédictions **hors
échantillon** (5 plis stratifiés).

- `agent1_oof_train.csv` : `event_id`, `prediction`, `attack_probability`, `agent`.
- `agent2_oof_train.csv` : `event_id`, `agent1_prediction`, `agent1_attack_probability`,
  `agent2_prediction`, `agent2_attack_probability`, `confirmed_attack`.

`docs/oof_metrics.json` donne la précision de ces prédictions OOF
(Agent 1 : 93,57 % ; Agent 2 : 97,18 %).

## `agent3_results.csv` — Agent 3 / journal des décisions

82 332 lignes, **même ordre que le test**. Chaque ligne garde la raison de la décision.

| Colonne | Type | Description |
|---|---|---|
| `event_id` | int | Index de la ligne dans le test (0 … 82 331) |
| `confirmed_attack` | bool | Signal reçu de l'Agent 2 |
| `agent3_decision` | str | `Monitor`, `Alert` ou `Isolate` |
| `agent3_confidence` | float | Probabilité maximale de la classe retenue |
| `agent3_prob_monitor` / `_alert` / `_isolate` | float | Probabilités des 3 décisions |
| `agent3_action` | str | `continue_monitoring`, `notify_soc`, `isolate_host`, `already_isolated` |
| `agent3_split` | str | `test` (lignes évaluées) ou `test_excluded` (variante `block`) |
| `agent3_reason` | str | Dernières conditions du chemin dans l'arbre, ex. `a2_attack_prob <= 0.812; proto_udp > 0.500 -> Isolate` |

Le fichier `agent3_simulation_summary.json` récapitule les actions simulées.

## Fichiers d'expérience (ignorés par Git)

- `agent2_results_window1.csv` : ablation `--window 1`.
- `agent3_results_agents.csv` / `_block.csv` : comparaisons de l'Agent 3.
- `agent3_simulation_summary_agents.json` / `_block.json` : résumés correspondants.

Les métriques de ces expériences sont versionnées dans `docs/`.