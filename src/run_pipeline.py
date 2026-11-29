"""Orchestrateur SIEM Agentique : 1 -> 2 -> OOF -> 3.

Une seule commande exécute la chaîne complète depuis les deux fichiers UNSW-NB15 :

    python -m src.run_pipeline \
        --train data/raw/UNSW_NB15_training-set.csv \
        --test  data/raw/UNSW_NB15_testing-set.csv

Étapes :
  1. Agent 1 entraîné sur le train, prédit le test.
  2. Agent 2 entraîné sur le train, prédit le test.
  3. Prédictions OUT-OF-FOLD des Agents 1 et 2 sur le train (`src/make_oof.py`).
  4. Agent 3 entraîné sur ces OOF, puis évalué sur le test intact.

Options :
  --skip_agent2   réutilise outputs/agent2_results.csv déjà produit
  --skip_oof      réutilise les fichiers OOF déjà produits
  --ablation_window1, --feature_set agents, --split block, --no_tune
  --window, --epochs, --seed, --oof_folds
"""

import argparse

from src import make_oof, train_agent2, train_agent3
from src.main import train_agent1


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Pipeline complet des 3 agents")
    p.add_argument("--train", default="data/raw/UNSW_NB15_training-set.csv")
    p.add_argument("--test", default="data/raw/UNSW_NB15_testing-set.csv")
    p.add_argument("--agent1_out", default="outputs/agent1_results.csv")
    p.add_argument("--agent2_out", default="outputs/agent2_results.csv")
    p.add_argument("--agent1_oof_out", default="outputs/agent1_oof_train.csv")
    p.add_argument("--agent2_oof_out", default="outputs/agent2_oof_train.csv")
    p.add_argument("--agent3_out", default="outputs/agent3_results.csv")
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--oof_folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--feature_set", default="full", choices=["agents", "full"])
    p.add_argument("--split", default="full", choices=["full", "block"])
    p.add_argument("--skip_agent2", action="store_true",
                   help="ne pas réentraîner l'Agent 2, utiliser son CSV existant")
    p.add_argument("--skip_oof", action="store_true",
                   help="ne pas régénérer les prédictions out-of-fold")
    p.add_argument("--ablation_window1", action="store_true",
                   help="entraîner aussi un Agent 2 avec une fenêtre de 1")
    p.add_argument("--no_tune", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    print("\n" + "=" * 70)
    print("STEP 1/4 - Agent 1 : Fast Detection (train -> test)")
    print("=" * 70)
    train_agent1(args.train, args.test, out=args.agent1_out)

    if not args.skip_agent2:
        print("\n" + "=" * 70)
        print("STEP 2/4 - Agent 2 : Behavioral Analysis (train -> test)")
        print("=" * 70)
        train_agent2.main([
            "--train", args.train,
            "--test", args.test,
            "--agent1", args.agent1_out,
            "--out", args.agent2_out,
            "--metrics_out", "docs/agent2_metrics.json",
            "--window", str(args.window),
            "--epochs", str(args.epochs),
            "--seed", str(args.seed),
        ])

        if args.ablation_window1:
            print("\n" + "=" * 70)
            print("ABLATION - Agent 2 avec --window 1")
            print("=" * 70)
            train_agent2.main([
                "--train", args.train,
                "--test", args.test,
                "--agent1", args.agent1_out,
                "--out", "outputs/agent2_results_window1.csv",
                "--metrics_out", "docs/agent2_metrics_window1.json",
                "--window", "1",
                "--epochs", str(args.epochs),
                "--seed", str(args.seed),
            ])

    if not args.skip_oof:
        print("\n" + "=" * 70)
        print("STEP 3/4 - Prédictions OUT-OF-FOLD sur le train (pour l'Agent 3)")
        print("=" * 70)
        make_oof.main([
            "--train", args.train,
            "--agent1_out", args.agent1_oof_out,
            "--agent2_out", args.agent2_oof_out,
            "--folds", str(args.oof_folds),
            "--window", str(args.window),
            "--epochs", str(args.epochs),
            "--seed", str(args.seed),
        ])

    print("\n" + "=" * 70)
    print("STEP 4/4 - Agent 3 : entraîné sur OOF, évalué sur le test intact")
    print("=" * 70)
    train_agent3.main([
        "--train", args.train,
        "--test", args.test,
        "--agent1", args.agent1_out,
        "--agent2", args.agent2_out,
        "--agent1_oof", args.agent1_oof_out,
        "--agent2_oof", args.agent2_oof_out,
        "--feature_set", args.feature_set,
        "--split", args.split,
        "--seed", str(args.seed),
        "--out", args.agent3_out,
    ] + (["--no_tune"] if args.no_tune else []))

    print("\n" + "=" * 70)
    print("Pipeline terminé.")
    print(f"  Agent 1 : {args.agent1_out}")
    print(f"  Agent 2 : {args.agent2_out}")
    print(f"  OOF     : {args.agent1_oof_out}, {args.agent2_oof_out}")
    print(f"  Agent 3 : {args.agent3_out}")
    print("  Rapports : docs/agent*_metrics.json, docs/agent*_report.md")
    print("=" * 70)


if __name__ == "__main__":
    main()