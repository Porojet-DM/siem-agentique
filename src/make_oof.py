"""Génère les prédictions HORS ÉCHANTILLON des Agents 1 et 2 sur le jeu d'entraînement.

Ces prédictions servent à entraîner l'Agent 3. Sans elles, l'Agent 3 apprenait sur
les prédictions que l'Agent 2 avait faites sur son propre jeu de test.

Méthode
-------
Un StratifiedKFold coupe le jeu d'entraînement en K plis. Pour chaque pli :
  - Agent 1 (Logistic Regression) et Agent 2 (GRU) sont entraînés sur K-1 plis ;
  - ils prédisent le pli laissé de côté (jamais vu pendant leur entraînement) ;
  - les lignes du pli sont remises dans l'ordre du fichier avant de construire
    les fenêtres de l'Agent 2, pour garder un voisinage cohérent.

Sorties (mêmes schémas que les fichiers de passage normaux) :
  outputs/agent1_oof_train.csv
  outputs/agent2_oof_train.csv
  docs/oof_metrics.json

Exécution : `python -m src.make_oof`
"""

import argparse
import json
import os

import keras
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

from src.models.rnn_model import build_rnn, predict_rnn
from src.preprocessing.preprocess import preprocess_data
from src.preprocessing.sequences import WindowGenerator


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Prédictions out-of-fold sur le train")
    p.add_argument("--train", default="data/raw/UNSW_NB15_training-set.csv")
    p.add_argument("--agent1_out", default="outputs/agent1_oof_train.csv")
    p.add_argument("--agent2_out", default="outputs/agent2_oof_train.csv")
    p.add_argument("--metrics_out", default="docs/oof_metrics.json")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--cell", default="gru", choices=["simple", "lstm", "gru"])
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--val_fraction", type=float, default=0.15)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    raw = pd.read_csv(args.train)
    df = raw.drop(columns=["id", "attack_cat"])
    X = df.drop(columns=["label"])
    y = df["label"].to_numpy()
    n = len(y)

    a1_pred = np.empty(n, dtype=object)
    a1_prob = np.empty(n, dtype=float)
    a2_pred = np.empty(n, dtype=object)
    a2_prob = np.empty(n, dtype=float)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_info = []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        seed = args.seed + fold
        keras.utils.set_random_seed(seed)
        np.random.seed(seed)
        print(f"\n--- OOF fold {fold}/{args.folds} ({len(tr_idx)} train / {len(val_idx)} val) ---")

        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        X_tr_s, X_val_s, _, _ = preprocess_data(X_tr, X_val)

        # Agent 1 -------------------------------------------------------------
        lr = LogisticRegression(max_iter=1000, random_state=seed)
        lr.fit(X_tr_s, y[tr_idx])
        p1 = lr.predict(X_val_s)
        prob1 = lr.predict_proba(X_val_s)[:, 1]

        # Agent 2 -------------------------------------------------------------
        split = int(len(X_tr_s) * (1 - args.val_fraction))
        train_gen = WindowGenerator(X_tr_s[:split], y[tr_idx][:split], args.window,
                                    args.batch, shuffle=True, seed=seed)
        val_gen = WindowGenerator(X_tr_s[split:], y[tr_idx][split:], args.window,
                                  args.batch)
        model = build_rnn(args.window, X_tr_s.shape[1], cell=args.cell)
        model.fit(train_gen, validation_data=val_gen, epochs=args.epochs,
                  callbacks=[keras.callbacks.EarlyStopping(
                      monitor="val_loss", patience=3, restore_best_weights=True)],
                  verbose=0)

        # Remise dans l'ordre du fichier avant de fabriquer les fenêtres.
        order = np.argsort(val_idx)
        sorted_idx = val_idx[order]
        gen = WindowGenerator(X_val_s[order], None, args.window, args.batch)
        p2, prob2 = predict_rnn(model, gen, args.threshold)

        a1_pred[sorted_idx] = np.where(p1[order] == 1, "Attack", "Normal")
        a1_prob[sorted_idx] = prob1[order]
        a2_pred[sorted_idx] = np.where(p2 == 1, "Attack", "Normal")
        a2_prob[sorted_idx] = prob2

        fold_info.append({
            "fold": fold,
            "n_train": int(len(tr_idx)),
            "n_val": int(len(val_idx)),
            "agent1_accuracy": float(accuracy_score(y[sorted_idx], p1[order])),
            "agent2_accuracy": float(accuracy_score(y[sorted_idx], p2)),
        })
        print(f"Agent 1 OOF acc: {fold_info[-1]['agent1_accuracy']:.4f} "
              f"| Agent 2 OOF acc: {fold_info[-1]['agent2_accuracy']:.4f}")

    agent1 = pd.DataFrame({
        "event_id": np.arange(n),
        "prediction": a1_pred,
        "attack_probability": a1_prob,
        "agent": "Agent 1",
    })
    agent2 = pd.DataFrame({
        "event_id": np.arange(n),
        "agent1_prediction": a1_pred,
        "agent1_attack_probability": a1_prob,
        "agent2_prediction": a2_pred,
        "agent2_attack_probability": a2_prob,
        "confirmed_attack": (a1_pred == "Attack") & (a2_pred == "Attack"),
    })

    for path in (args.agent1_out, args.agent2_out, args.metrics_out):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    agent1.to_csv(args.agent1_out, index=False)
    agent2.to_csv(args.agent2_out, index=False)

    metrics = {
        "method": "StratifiedKFold out-of-fold predictions on the training set",
        "source": args.train,
        "n_rows": int(n),
        "folds": args.folds,
        "seed": args.seed,
        "window": args.window,
        "epochs": args.epochs,
        "cell": args.cell,
        "fold_details": fold_info,
        "agent1_oof_accuracy": float(accuracy_score(y, a1_pred == "Attack")),
        "agent2_oof_accuracy": float(accuracy_score(y, a2_pred == "Attack")),
        "outputs": [args.agent1_out, args.agent2_out],
    }
    with open(args.metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"\nOOF accuracy: Agent 1 {metrics['agent1_oof_accuracy']:.4f} "
          f"| Agent 2 {metrics['agent2_oof_accuracy']:.4f}")
    print(f"Saved {args.agent1_out}, {args.agent2_out} and {args.metrics_out}")
    return metrics


if __name__ == "__main__":
    main()
