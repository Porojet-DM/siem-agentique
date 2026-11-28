# `data/` — jeux de données et fichiers de passage

## Jeux UNSW-NB15 (non versionnés)

Les deux gros CSV sont ignorés par Git. Téléchargement utilisé pour ce dépôt :
<https://github.com/ushukkla/nospammers> (miroir public des fichiers officiels UNSW-NB15).

> Attention : dans ce miroir, les deux fichiers sont **inversés**. Après téléchargement,
> placer la partition de 175 341 lignes dans `UNSW_NB15_training-set.csv` et celle de
> 82 332 lignes dans `UNSW_NB15_testing-set.csv`. Source officielle :
> <https://research.unsw.edu.au/projects/unsw-nb15-dataset>.

| Fichier attendu | Lignes | Colonnes | SHA-256 (octets du fichier) |
|---|---:|---:|---|
| `UNSW_NB15_training-set.csv` | 175 341 | 45 | `0ebd9eb06d53ae223fbe7948737985e851e00e9c20140508d653de4b1655fdd6` |
| `UNSW_NB15_testing-set.csv` | 82 332 | 45 | `7ec02e7e44d72bd265716b33fda0c7f2188b658e3a4ae1aa2c4b306134cd818c` |

Référence : Moustafa, N. et Slay, J., « UNSW-NB15: a comprehensive data set for network
intrusion detection systems », MilCIS 2015.

## Fichiers produits par le pipeline (versionnés)

| Fichier | Producteur | Description |
|---|---|---|
| `agent1_results.csv` | `src/main.py` | 82 332 lignes, `prediction`, `attack_probability`, `agent` |
| `agent2_results.csv` | `src/train_agent2.py` | signaux Agent 1 + Agent 2 et `confirmed_attack` |
| `agent3_results.csv` | `src/train_agent3.py` | décision, probabilités, action simulée, split |
| `agent3_simulation_summary.json` | `src/train_agent3.py` | résumé de la simulation (aucune action réelle) |

Les fichiers `_window1` et `_agents_*` sont des artefacts d'expérience, ignorés par Git
sauf lorsqu'ils sont explicitement cités dans un rapport.
