# `data/` — entrées brutes (non versionnées)

Ce dossier contient **uniquement les entrées** du pipeline. Les résultats des agents
sont écrits dans `outputs/` à la racine du dépôt.

## `data/raw/` — jeux UNSW-NB15

Les deux gros CSV sont ignorés par Git. Téléchargement utilisé pour ce dépôt :
<https://github.com/ushukkla/nospammers> (miroir public des fichiers officiels UNSW-NB15).

> Attention : dans ce miroir, les deux fichiers sont **inversés**. Après téléchargement,
> placer la partition de 175 341 lignes dans `data/raw/UNSW_NB15_training-set.csv` et
> celle de 82 332 lignes dans `data/raw/UNSW_NB15_testing-set.csv`. Source officielle :
> <https://research.unsw.edu.au/projects/unsw-nb15-dataset>.

| Fichier attendu | Lignes | Colonnes | SHA-256 (octets du fichier) |
|---|---:|---:|---|
| `data/raw/UNSW_NB15_training-set.csv` | 175 341 | 45 | `0ebd9eb06d53ae223fbe7948737985e851e00e9c20140508d653de4b1655fdd6` |
| `data/raw/UNSW_NB15_testing-set.csv` | 82 332 | 45 | `7ec02e7e44d72bd265716b33fda0c7f2188b658e3a4ae1aa2c4b306134cd818c` |

Référence : Moustafa, N. et Slay, J., « UNSW-NB15: a comprehensive data set for network
intrusion detection systems », MilCIS 2015.

## Contrats des fichiers de passage

Les fichiers produits sont décrits dans `outputs/README.md`.
