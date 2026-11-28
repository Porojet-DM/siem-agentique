"""
Agent 2 - train and evaluate the RNN, then combine it with Agent 1.

Run from the repository root:

    python -m src.train_agent2 \
        --train "path/UNSW_NB15_training-set.csv" \
        --test  "path/UNSW_NB15_testing-set.csv" \
        --agent1 data/agent1_results.csv \
        --cell gru
"""

import argparse
import os

import numpy as np
import pandas as pd
import keras

from src.preprocessing.preprocess import preprocess_data
from src.preprocessing.sequences import WindowGenerator, check_order
from src.models.rnn_model import build_rnn, predict_rnn
from src.results.evaluation import evaluate_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--agent1", default="data/agent1_results.csv")
    p.add_argument("--out", default="data/agent2_results.csv")
    p.add_argument("--cell", default="gru", choices=["simple", "lstm", "gru"])
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--val_fraction", type=float, default=0.15)
    return p.parse_args()


def main():
    args = parse_args()
    keras.utils.set_random_seed(42)

    # 1) Load data and apply EXACTLY the same preprocessing as Agent 1 ----------
    train = pd.read_csv(args.train).drop(columns=["id", "attack_cat"])
    test = pd.read_csv(args.test).drop(columns=["id", "attack_cat"])

    X_train = train.drop(columns=["label"])
    y_train = train["label"].values
    X_test = test.drop(columns=["label"])
    y_test = test["label"].values

    X_train_s, X_test_s, _, _ = preprocess_data(X_train, X_test)
    n_features = X_train_s.shape[1]
    print("Features per event:", n_features)

    # Does the row order of the files carry information?
    check_order(y_train, "train")
    check_order(y_test, "test")

    # 2) Validation split: the LAST rows of train, not a random split.
    #    Windows overlap, so a random split would leak almost-identical
    #    windows between train and validation.
    split = int(len(X_train_s) * (1 - args.val_fraction))
    train_gen = WindowGenerator(X_train_s[:split], y_train[:split],
                                args.window, args.batch, shuffle=True)
    val_gen = WindowGenerator(X_train_s[split:], y_train[split:],
                              args.window, args.batch)

    # 3) Build and train ---------------------------------------------------------
    model = build_rnn(args.window, n_features, cell=args.cell)
    model.summary()

    os.makedirs("saved_models", exist_ok=True)
    model_path = f"saved_models/agent2_{args.cell}.keras"
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                      restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(model_path, monitor="val_loss",
                                        save_best_only=True),
    ]
    model.fit(train_gen, validation_data=val_gen, epochs=args.epochs,
              callbacks=callbacks, verbose=2)

    # 4) Evaluate the RNN alone on the test set ----------------------------------
    test_gen = WindowGenerator(X_test_s, None, args.window, args.batch)
    rnn_pred, rnn_prob = predict_rnn(model, test_gen, args.threshold)
    evaluate_model(y_test, rnn_pred, f"Agent 2 - {args.cell.upper()} alone")

    # 5) Pipeline: Agent 1 flags -> Agent 2 confirms -----------------------------
    agent1 = pd.read_csv(args.agent1)
    if len(agent1) != len(y_test):
        raise ValueError(
            f"agent1_results.csv has {len(agent1)} rows but the test set has "
            f"{len(y_test)}: they must be the same test set, in the same order."
        )
    flagged = (agent1["prediction"] == "Attack").values
    confirmed = flagged & (rnn_pred == 1)
    evaluate_model(y_test, confirmed.astype(int),
                   "Pipeline: Agent 1 flags AND Agent 2 confirms")

    # 6) Hand-off file for Agent 3 (Decision Tree) -------------------------------
    results = pd.DataFrame({
        "agent1_prediction": agent1["prediction"],
        "agent1_attack_probability": agent1["attack_probability"],
        "agent2_prediction": np.where(rnn_pred == 1, "Attack", "Normal"),
        "agent2_attack_probability": rnn_prob,
        "confirmed_attack": confirmed,
    })
    results.to_csv(args.out, index=False)
    print(f"\nSaved {args.out} ({len(results)} rows) for Agent 3.")


if __name__ == "__main__":
    main()
