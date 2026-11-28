"""Traite de NOUVEAUX événements avec les trois modèles sauvegardés.

Le CSV d'entrée contient des lignes UNSW-NB15 brutes (sans `label` nécessaire).
Les préprocessing de l'Agent 1 et les modèles des Agents 2/3 sont rechargés
depuis `saved_models/`, sans réentraînement.

    python demo/predict_new_events.py --events data/nouveaux_evenements.csv
"""

import argparse
import os
import sys

import keras
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agent3_config import ACTIONS  # noqa: E402
from src.main import load_agent1, predict_agent1, transform_agent1  # noqa: E402
from src.models.decision_tree import load_agent3, predict_decision_tree  # noqa: E402
from src.models.rnn_model import predict_rnn  # noqa: E402
from src.preprocessing.agent3_features import build_features  # noqa: E402
from src.preprocessing.sequences import WindowGenerator  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Inférence sur de nouveaux événements")
    p.add_argument("--events", required=True, help="CSV brut UNSW-NB15 (sans label requis)")
    p.add_argument("--agent1", default="saved_models/agent1_logistic_regression.joblib")
    p.add_argument("--agent2", default="saved_models/agent2_gru.keras")
    p.add_argument("--agent3", default="saved_models/agent3_decision_tree.joblib")
    p.add_argument("--threshold", type=float, default=0.5)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    events = pd.read_csv(args.events)
    print(f"New events: {events.shape}")

    # Agent 1 : bundle = modèle + encodeur + scaler
    b1 = load_agent1(args.agent1)
    a1_pred, a1_prob = predict_agent1(b1, events)

    # Agent 2 : la taille de fenêtre est lue dans le modèle sauvegardé
    m2 = keras.models.load_model(args.agent2)
    window = int(m2.input_shape[1])
    X2 = transform_agent1(b1, events)
    gen = WindowGenerator(X2, None, window_size=window)
    a2_pred, a2_prob = predict_rnn(m2, gen, args.threshold)

    # Fichier de passage identique à celui de l'entraînement
    handoff = pd.DataFrame({
        "agent1_prediction": a1_pred,
        "agent1_attack_probability": a1_prob,
        "agent2_prediction": np.where(a2_pred == 1, "Attack", "Normal"),
        "agent2_attack_probability": a2_prob,
        "confirmed_attack": (a1_pred == "Attack") & (a2_pred == 1),
    })

    # Agent 3 : bundle = arbre + noms de colonnes + jeu de features
    b3 = load_agent3(args.agent3)
    X3 = build_features(handoff, events, b3["feature_set"])[b3["feature_names"]]
    decisions, proba = predict_decision_tree(b3["model"], X3)
    confidence = proba.max(axis=1)

    print(f"\n{'event':>5} | {'Agent 1':^13} | {'Agent 2':^13} | {'Agent 3':^8} | conf | action")
    print("-" * 78)
    for i, decision in enumerate(decisions[:30]):
        print(f"{i:>5} | {a1_pred[i]:^6} {a1_prob[i]:.2f} | "
              f"{handoff['agent2_prediction'][i]:^6} {a2_prob[i]:.2f} | "
              f"{decision:^8} | {confidence[i]:.2f} | {ACTIONS[decision]}")

    return decisions


if __name__ == "__main__":
    main()
