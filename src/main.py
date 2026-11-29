"""Agent 1 - Fast Detection.

Deux rôles :
  1. Entraîner GaussianNB et LogisticRegression sur UNSW-NB15, produire
     `outputs/agent1_results.csv` et sauvegarder un bundle réutilisable
     (modèle + encodeur + scaler).
  2. Offrir une fonction `predict_agent1` pour traiter de NOUVEAUX événements,
     sans réentraînement.

Exécution depuis la racine du dépôt :

    python -m src.main \
        --train data/raw/UNSW_NB15_training-set.csv \
        --test  data/raw/UNSW_NB15_testing-set.csv
"""

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression

from src.models.naive_bayes import predict_naive_bayes, train_naive_bayes
from src.preprocessing.preprocess import preprocess_data
from src.results.evaluation import evaluate_model

CATEGORICAL_COLS = ["proto", "service", "state"]
DROPPED_COLS = ["id", "attack_cat"]
SEED = 42


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Entraînement de l'Agent 1")
    p.add_argument("--train", default="data/raw/UNSW_NB15_training-set.csv")
    p.add_argument("--test", default="data/raw/UNSW_NB15_testing-set.csv")
    p.add_argument("--out", default="outputs/agent1_results.csv")
    p.add_argument("--model_out", default="saved_models/agent1_logistic_regression.joblib")
    p.add_argument("--metrics_out", default="docs/agent1_metrics.json")
    return p.parse_args(argv)


def _split(raw, with_label=True):
    """Applique exactement le même nettoyage que l'entraînement historique."""
    df = raw.drop(columns=[c for c in DROPPED_COLS if c in raw.columns])
    y = df["label"].to_numpy() if with_label and "label" in df.columns else None
    X = df.drop(columns=["label"]) if with_label else df
    return X, y


def train_agent1(train_path, test_path, out="outputs/agent1_results.csv",
                 model_out="saved_models/agent1_logistic_regression.joblib",
                 metrics_out="docs/agent1_metrics.json"):
    """Entraîne les deux modèles, écrit les résultats et sauvegarde le bundle LR."""

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    print("Training dataset:", train.shape, "| Testing dataset:", test.shape)

    X_train, y_train = _split(train)
    X_test, y_test = _split(test)

    X_train_s, X_test_s, encoder, scaler = preprocess_data(X_train, X_test)
    print("Training features:", X_train_s.shape, "| Testing features:", X_test_s.shape)

    nb = train_naive_bayes(X_train_s, y_train)
    nb_pred, _ = predict_naive_bayes(nb, X_test_s)
    nb_metrics = evaluate_model(y_test, nb_pred, "Agent 1 - Gaussian Naive Bayes")

    lr = LogisticRegression(max_iter=1000, random_state=SEED)
    lr.fit(X_train_s, y_train)
    lr_pred, lr_prob = predict_logistic_regression(lr, X_test_s)
    lr_metrics = evaluate_model(y_test, lr_pred, "Agent 1 - Logistic Regression")

    results = pd.DataFrame({
        "event_id": np.arange(len(test)),
        "prediction": np.where(lr_pred == 1, "Attack", "Normal"),
        "attack_probability": lr_prob,
        "agent": "Agent 1",
    })

    for path in (out, model_out, metrics_out):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    results.to_csv(out, index=False)

    bundle = {
        "model": lr,
        "encoder": encoder,
        "scaler": scaler,
        "categorical_cols": CATEGORICAL_COLS,
        "numeric_cols": list(X_train.select_dtypes(include=["number"]).columns),
        "sklearn_version": sklearn.__version__,
        "seed": SEED,
    }
    joblib.dump(bundle, model_out)

    metrics = {
        "dataset": {"train": train_path, "test": test_path,
                    "n_train": int(len(train)), "n_test": int(len(test))},
        "naive_bayes": nb_metrics,
        "logistic_regression": lr_metrics,
        "bundle": model_out,
    }
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {out}, {model_out} and {metrics_out}")
    return results, metrics


def predict_logistic_regression(model, X):
    """Prédictions et probabilité d'attaque, même convention que l'Agent 2."""
    return model.predict(X), model.predict_proba(X)[:, 1]


def load_agent1(path="saved_models/agent1_logistic_regression.joblib"):
    """Charge le bundle (modèle + préprocessing) sauvegardé par `train_agent1`."""
    bundle = joblib.load(path)
    if bundle.get("sklearn_version") != sklearn.__version__:
        print(f"[warning] bundle trained with scikit-learn "
              f"{bundle.get('sklearn_version')}, running with {sklearn.__version__}")
    return bundle


def transform_agent1(bundle, new_events):
    """Applique l'encodeur et le scaler sauvegardés à des événements bruts."""
    X, _ = _split(new_events, with_label=False)
    missing = [c for c in bundle["categorical_cols"] + bundle["numeric_cols"]
               if c not in X.columns]
    if missing:
        raise ValueError(f"New events are missing columns: {missing}")

    encoded = bundle["encoder"].transform(X[bundle["categorical_cols"]])
    numeric = X[bundle["numeric_cols"]].to_numpy(dtype=float)
    return bundle["scaler"].transform(np.concatenate([numeric, encoded], axis=1))


def predict_agent1(bundle, new_events):
    """Traite de nouveaux événements (DataFrame brut, avec ou sans 'label').

    Retourne (predictions, probabilities) avec predictions dans {'Normal', 'Attack'}.
    """
    pred, proba = predict_logistic_regression(bundle["model"],
                                              transform_agent1(bundle, new_events))
    return np.where(pred == 1, "Attack", "Normal"), proba


def main(argv=None):
    args = parse_args(argv)
    train_agent1(args.train, args.test, args.out, args.model_out, args.metrics_out)


if __name__ == "__main__":
    main()
