"""Évaluation binaire partagée par l'Agent 1 et la vue binaire de l'Agent 3.

La fonction garde l'affichage historique et retourne en plus un dictionnaire de
métriques, afin que les scripts d'entraînement puissent écrire des artefacts
vérifiables (docs/agent1_metrics.json, docs/agent2_metrics.json, ...).
"""

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model(y_true, y_pred, model_name):
    """Affiche et retourne les métriques binaires d'un modèle."""

    print(f"\n===== {model_name} Evaluation =====")

    metrics = {
        "name": model_name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }

    print("Accuracy:", metrics["accuracy"])
    print("Precision:", metrics["precision"])
    print("Recall:", metrics["recall"])
    print("F1-score:", metrics["f1"])
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, zero_division=0))

    return metrics
