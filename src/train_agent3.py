"""Agent 3 - Decision Agent.

Entraîne un arbre de décision (Monitor / Alert / Isolate), l'évalue sur un
hold-out, simule les réponses et écrit tous les artefacts du rapport.

Exécution depuis la racine du dépôt :

    python -m src.train_agent3 \
        --agent2 outputs/agent2_results.csv \
        --test   data/raw/UNSW_NB15_testing-set.csv

Options utiles :
  --feature_set agents    seulement les signaux des Agents 1 et 2
  --split block           hold-out contigu (test de stress contre les doublons)
  --tag agents_block      suffixe les fichiers de sortie pour ne rien écraser
  --no_tune, --seed, --test_size
"""

import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from src.agent3_config import ACTIONS, DECISIONS
from src.models.decision_tree import (
    explain_decisions,
    explain_tree,
    feature_importances,
    predict_decision_tree,
    save_agent3,
    train_decision_tree,
)
from src.preprocessing.agent3_features import (
    build_decision_target,
    build_features,
    load_agent_results,
)
from src.results.agent3_evaluation import (
    binary_summary,
    critical_errors,
    decision_cost,
    evaluate_decisions,
)
from src.results.evaluation import evaluate_model
from src.simulation.response import ResponseSimulator


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Entraînement de l'Agent 3")
    p.add_argument("--agent2", default="outputs/agent2_results.csv")
    p.add_argument("--test", default="data/raw/UNSW_NB15_testing-set.csv")
    p.add_argument("--feature_set", default="full", choices=["agents", "full"])
    p.add_argument("--split", default="random", choices=["random", "block"],
                   help="hold-out aléatoire stratifié ou bloc contigu en fin de fichier")
    p.add_argument("--tag", default="", help="suffixe ajouté aux fichiers de sortie")
    p.add_argument("--test_size", type=float, default=0.3)
    p.add_argument("--no_tune", action="store_true",
                   help="ignore la recherche d'hyper-paramètres")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="outputs/agent3_results.csv")
    p.add_argument("--summary_out", default="outputs/agent3_simulation_summary.json")
    p.add_argument("--model_out", default="saved_models/agent3_decision_tree.joblib")
    p.add_argument("--docs_dir", default="docs")
    return p.parse_args(argv)


def _tagged(path, tag):
    """Insère un suffixe avant l'extension, sans toucher aux chemins par défaut."""
    if not tag:
        return path
    root, ext = os.path.splitext(path)
    return f"{root}_{tag}{ext}"


def save_figures(model, feature_names, y_true, y_pred, docs_dir, tag=""):
    """Figures facultatives du rapport (ignorées si matplotlib est absent)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay
        from sklearn.tree import plot_tree
    except ImportError:
        print("matplotlib not installed: figures skipped.")
        return

    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=DECISIONS, cmap="Blues", colorbar=False)
    plt.title(f"Agent 3 - holdout ({tag or 'default'})")
    plt.tight_layout()
    plt.savefig(os.path.join(docs_dir, _tagged("agent3_confusion_matrix.png", tag)), dpi=150)
    plt.close()

    plt.figure(figsize=(18, 8))
    plot_tree(model, max_depth=3, feature_names=list(feature_names),
              class_names=list(model.classes_), filled=True, fontsize=7)
    plt.title("Agent 3 - Decision Tree (3 first levels)")
    plt.tight_layout()
    plt.savefig(os.path.join(docs_dir, _tagged("agent3_tree.png", tag)), dpi=150)
    plt.close()


def make_split(y, test_size, split, seed):
    """Hold-out stratifié aléatoire ou bloc contigu (stress-test)."""
    idx = np.arange(len(y))
    if split == "block":
        n_hold = int(len(y) * test_size)
        return idx[:-n_hold], idx[-n_hold:]
    return train_test_split(idx, test_size=test_size, stratify=y,
                            random_state=seed)


def main(argv=None):
    args = parse_args(argv)
    np.random.seed(args.seed)

    out = _tagged(args.out, args.tag)
    summary_out = _tagged(args.summary_out, args.tag)
    model_out = _tagged(args.model_out, args.tag)
    metrics_out = os.path.join(args.docs_dir, _tagged("agent3_metrics.json", args.tag))
    rules_out = os.path.join(args.docs_dir, _tagged("agent3_tree_rules.txt", args.tag))

    # 1) Fichier de passage de l'Agent 2 et vérité terrain -----------------------
    agent = load_agent_results(args.agent2)
    test = pd.read_csv(args.test)
    if len(agent) != len(test):
        raise ValueError(
            f"{args.agent2} has {len(agent)} rows but the test set has {len(test)}: "
            "same test set and same order required."
        )
    for col in ("label", "attack_cat"):
        if col not in test.columns:
            raise ValueError(f"Test file has no '{col}' column (needed for the target).")

    y_binary = test["label"].values
    y = build_decision_target(test["label"], test["attack_cat"])
    print("Ground-truth decisions:\n", y.value_counts().reindex(DECISIONS).to_string())

    a2_acc = accuracy_score(y_binary, (agent["agent2_prediction"] == "Attack").astype(int))
    print(f"\nSanity check - Agent 2 accuracy against test labels: {a2_acc:.4f}")
    if a2_acc < 0.75:
        warnings.warn("Agent 2 output does not match the test labels: are the two files "
                      "really the same test set in the same order?")

    # 2) Features ---------------------------------------------------------------
    X = build_features(agent, test, args.feature_set)
    feature_names = list(X.columns)
    print(f"Feature set '{args.feature_set}': {len(feature_names)} features")

    # 3) Découpage ---------------------------------------------------------------
    train_idx, hold_idx = make_split(y, args.test_size, args.split, args.seed)
    print(f"Split '{args.split}': train {len(train_idx)} rows | hold-out {len(hold_idx)} rows")

    # 4) Entraînement ------------------------------------------------------------
    model, params = train_decision_tree(
        X.iloc[train_idx], y.iloc[train_idx], tune=not args.no_tune,
        random_state=args.seed)
    print("Hyper-parameters:", params,
          "| depth:", model.get_depth(), "| leaves:", model.get_n_leaves())

    # 5) Évaluation --------------------------------------------------------------
    hold_pred, _ = predict_decision_tree(model, X.iloc[hold_idx])
    hold_true = y.iloc[hold_idx].values

    metrics = {
        "params": {k: (None if v is None else v) for k, v in params.items()},
        "feature_set": args.feature_set,
        "split": args.split,
        "seed": args.seed,
        "test_size": args.test_size,
        "n_train": int(len(train_idx)),
        "n_holdout": int(len(hold_idx)),
    }
    metrics["agent3_3class"] = evaluate_decisions(hold_true, hold_pred, "Agent 3 - hold-out")
    metrics["agent3_cost_per_event"] = decision_cost(hold_true, hold_pred)
    metrics["agent3_critical_errors"] = critical_errors(hold_true, hold_pred)
    print("\nMean decision cost per event:", round(metrics["agent3_cost_per_event"], 4))
    print("Critical errors:", metrics["agent3_critical_errors"])

    yb = y_binary[hold_idx]
    views = {
        "Agent 1 alone": (agent["agent1_prediction"] == "Attack").astype(int).values[hold_idx],
        "Agent 2 alone": (agent["agent2_prediction"] == "Attack").astype(int).values[hold_idx],
        "Pipeline (Agent 1 AND Agent 2)": agent["confirmed_attack"].astype(int).values[hold_idx],
        "Agent 3 (decision != Monitor)": (hold_pred != "Monitor").astype(int),
    }
    metrics["binary_view_holdout"] = {}
    for name, pred in views.items():
        evaluate_model(yb, pred, f"Hold-out - {name}")
        metrics["binary_view_holdout"][name] = binary_summary(yb, pred)

    imp = feature_importances(model, feature_names)
    metrics["top_feature_importances"] = imp.head(15).round(4).to_dict()
    print("\nTop features:\n", imp.head(15).round(4).to_string())

    # 6) Artefacts du rapport ----------------------------------------------------
    os.makedirs(args.docs_dir, exist_ok=True)
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False, default=float)
    with open(rules_out, "w", encoding="utf-8") as f:
        f.write(explain_tree(model, feature_names))
    save_figures(model, feature_names, hold_true, hold_pred, args.docs_dir, args.tag)

    # 7) Décisions pour TOUS les événements --------------------------------------
    decisions, proba = predict_decision_tree(model, X)
    split = np.full(len(y), "train", dtype=object)
    split[hold_idx] = "holdout"
    confidence = proba.max(axis=1)
    reasons = explain_decisions(model, feature_names, X)

    results = pd.DataFrame({
        "event_id": np.arange(len(y)),
        "confirmed_attack": agent["confirmed_attack"].values,
        "agent3_decision": decisions,
        "agent3_confidence": confidence.round(4),
        "agent3_prob_monitor": proba[:, 0].round(4),
        "agent3_prob_alert": proba[:, 1].round(4),
        "agent3_prob_isolate": proba[:, 2].round(4),
        "agent3_action": [ACTIONS[d] for d in decisions],
        "agent3_split": split,
        "agent3_reason": reasons,
    })
    for path in (out, summary_out, model_out):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    results.to_csv(out, index=False)
    print(f"\nSaved {out}")

    # 8) Simulation de la réponse ------------------------------------------------
    sim = ResponseSimulator()
    summary = sim.run(results["event_id"], decisions, confidence)
    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("Simulated response:", summary)

    save_agent3(model, feature_names, args.feature_set, model_out, params)
    print(f"Saved {model_out} and {metrics_out}")
    return metrics


if __name__ == "__main__":
    main()
