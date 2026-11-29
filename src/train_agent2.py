"""Agent 2 - Behavioral Analysis Agent.

Entraîne un RNN (GRU par défaut), l'évalue seule et en pipeline avec l'Agent 1,
puis écrit le fichier de passage `outputs/agent2_results.csv` pour l'Agent 3.

Exécution depuis la racine du dépôt :

    python -m src.train_agent2 \
        --train data/raw/UNSW_NB15_training-set.csv \
        --test  data/raw/UNSW_NB15_testing-set.csv \
        --agent1 outputs/agent1_results.csv

Ablation recommandée : ajouter `--window 1` pour vérifier si le score vient du
contexte temporel ou de la non-linéarité du GRU.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import keras

from src.preprocessing.preprocess import preprocess_data
from src.preprocessing.sequences import WindowGenerator, check_order
from src.models.rnn_model import build_rnn, predict_rnn
from src.results.evaluation import evaluate_model


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Entraînement de l'Agent 2")
    p.add_argument("--train", default="data/raw/UNSW_NB15_training-set.csv")
    p.add_argument("--test", default="data/raw/UNSW_NB15_testing-set.csv")
    p.add_argument("--agent1", default="outputs/agent1_results.csv")
    p.add_argument("--out", default="outputs/agent2_results.csv")
    p.add_argument("--metrics_out", default="docs/agent2_metrics.json")
    p.add_argument("--cell", default="gru", choices=["simple", "lstm", "gru"])
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--val_fraction", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def data_quality(train_raw, test_raw):
    """Duplications internes et recouvrement train/test (hors identifiant/labels)."""
    cols = [c for c in test_raw.columns
            if c not in ("id", "label", "attack_cat")]
    tr = train_raw[cols]
    te = test_raw[cols]
    overlap = pd.merge(tr.drop_duplicates(), te.drop_duplicates(),
                       how="inner").shape[0]
    return {
        "duplicates_in_train": int(tr.duplicated().sum()),
        "duplicates_in_test": int(te.duplicated().sum()),
        "identical_rows_shared_train_test": int(overlap),
    }


def main(argv=None):
    args = parse_args(argv)
    keras.utils.set_random_seed(args.seed)
    np.random.seed(args.seed)

    # 1) Chargement et même préprocessing que l'Agent 1 -------------------------
    train_raw = pd.read_csv(args.train)
    test_raw = pd.read_csv(args.test)
    train = train_raw.drop(columns=["id", "attack_cat"])
    test = test_raw.drop(columns=["id", "attack_cat"])

    X_train = train.drop(columns=["label"])
    y_train = train["label"].values
    X_test = test.drop(columns=["label"])
    y_test = test["label"].values

    X_train_s, X_test_s, _, _ = preprocess_data(X_train, X_test)
    n_features = X_train_s.shape[1]
    print("Features per event:", n_features)

    # 2) Diagnostics sur l'ordre des lignes et les doublons ---------------------
    same_train, baseline_train = check_order(y_train, "train")
    same_test, baseline_test = check_order(y_test, "test")
    quality = data_quality(train_raw, test_raw)
    print("Data quality:", quality)

    # 3) Validation : les DERNIÈRES lignes, pas un tirage aléatoire -------------
    split = int(len(X_train_s) * (1 - args.val_fraction))
    train_gen = WindowGenerator(X_train_s[:split], y_train[:split],
                                args.window, args.batch, shuffle=True,
                                seed=args.seed)
    val_gen = WindowGenerator(X_train_s[split:], y_train[split:],
                              args.window, args.batch)

    # 4) Modèle -----------------------------------------------------------------
    model = build_rnn(args.window, n_features, cell=args.cell)
    model.summary()

    os.makedirs("saved_models", exist_ok=True)
    # Le nom par défaut reste agent2_<cellule>.keras pour la fenêtre de référence (10).
    # Les ablations ont leur propre fichier, sinon elles écraseraient le bon modèle.
    model_path = (f"saved_models/agent2_{args.cell}.keras" if args.window == 10
                  else f"saved_models/agent2_{args.cell}_w{args.window}.keras")
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                      restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(model_path, monitor="val_loss",
                                        save_best_only=True),
    ]
    model.fit(train_gen, validation_data=val_gen, epochs=args.epochs,
              callbacks=callbacks, verbose=2)

    # 5) RNN seul sur le jeu de test --------------------------------------------
    test_gen = WindowGenerator(X_test_s, None, args.window, args.batch)
    rnn_pred, rnn_prob = predict_rnn(model, test_gen, args.threshold)
    rnn_metrics = evaluate_model(y_test, rnn_pred, f"Agent 2 - {args.cell.upper()} alone")

    # 6) Pipeline : l'Agent 1 signale, l'Agent 2 confirme ------------------------
    agent1 = pd.read_csv(args.agent1)
    if len(agent1) != len(y_test):
        raise ValueError(
            f"{args.agent1} has {len(agent1)} rows but the test set has "
            f"{len(y_test)}: same test set and same order required."
        )
    flagged = (agent1["prediction"] == "Attack").to_numpy()
    confirmed = flagged & (rnn_pred == 1)
    pipeline_metrics = evaluate_model(
        y_test, confirmed.astype(int), "Pipeline: Agent 1 flags AND Agent 2 confirms")

    # 7) Fichier de passage pour l'Agent 3 --------------------------------------
    results = pd.DataFrame({
        "event_id": np.arange(len(y_test)),
        "agent1_prediction": agent1["prediction"],
        "agent1_attack_probability": agent1["attack_probability"],
        "agent2_prediction": np.where(rnn_pred == 1, "Attack", "Normal"),
        "agent2_attack_probability": rnn_prob,
        "confirmed_attack": confirmed,
    })
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    results.to_csv(args.out, index=False)

    metrics = {
        "cell": args.cell,
        "window": args.window,
        "epochs": args.epochs,
        "batch": args.batch,
        "threshold": args.threshold,
        "val_fraction": args.val_fraction,
        "seed": args.seed,
        "n_train": int(len(X_train_s)),
        "n_test": int(len(X_test_s)),
        "order_check": {
            "train_same_label_rate": float(same_train),
            "train_random_baseline": float(baseline_train),
            "test_same_label_rate": float(same_test),
            "test_random_baseline": float(baseline_test),
        },
        "data_quality": quality,
        "rnn_alone": rnn_metrics,
        "pipeline_agent1_and_agent2": pipeline_metrics,
        "model": model_path,
        "output": args.out,
    }
    os.makedirs(os.path.dirname(args.metrics_out) or ".", exist_ok=True)
    with open(args.metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {args.out}, {args.metrics_out} and {model_path}.")
    return metrics


if __name__ == "__main__":
    main()
