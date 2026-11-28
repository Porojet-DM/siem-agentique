"""
Agent 3 - evaluation of a 3-class decision (Monitor / Alert / Isolate).

`src/results/evaluation.py` (Agent 1) is binary-only, so Agent 3 has its own
multi-class version, plus decision-specific indicators.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.agent3_config import COST, DECISIONS


def evaluate_decisions(y_true, y_pred, model_name="Agent 3"):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    print(f"\n===== {model_name} Evaluation (3 classes) =====")

    metrics = {
        "name": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, labels=DECISIONS, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, labels=DECISIONS, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, labels=DECISIONS, average="macro", zero_division=0),
    }
    for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
        print(f"{k}: {metrics[k]:.4f}")

    cm = confusion_matrix(y_true, y_pred, labels=DECISIONS)
    metrics["labels"] = DECISIONS
    metrics["confusion_matrix"] = cm.tolist()
    print("\nConfusion Matrix (rows = true, columns = predicted, order =", DECISIONS, "):")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, labels=DECISIONS, zero_division=0))
    metrics["per_class"] = classification_report(
        y_true, y_pred, labels=DECISIONS, zero_division=0, output_dict=True
    )
    return metrics


def decision_cost(y_true, y_pred):
    """Average cost per event with the COST matrix of agent3_config.py."""
    return float(np.mean([COST[t][p] for t, p in zip(y_true, y_pred)]))


def critical_errors(y_true, y_pred):
    """The mistakes a SOC cares about most."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)

    def rate(true_set, pred_value):
        mask = np.isin(y_true, true_set)
        return float(np.mean(y_pred[mask] == pred_value)) if mask.any() else 0.0

    return {
        # a healthy host is cut off the network
        "false_isolation_rate": rate(["Monitor"], "Isolate"),
        # a critical attack is only "monitored"
        "missed_critical_rate": rate(["Isolate"], "Monitor"),
        # any attack that is only "monitored"
        "missed_attack_rate": rate(["Alert", "Isolate"], "Monitor"),
    }


def binary_summary(y_true, y_pred):
    """Attack / not attack view, to compare Agent 3 with Agent 1, Agent 2 and the pipeline."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
