"""Agent 3 - Decision Agent (méthodologie corrigée).

L'Agent 3 n'est PLUS entraîné sur le jeu de test. La chaîne est maintenant :

  Phase 1  Agents 1 et 2 entraînés sur `data/raw/UNSW_NB15_training-set.csv`
           -> prédictions OUT-OF-FOLD sur ce même train (`src/make_oof.py`)
  Phase 2  Agent 3 entraîné sur ces prédictions OOF + la politique de réponse
  Phase 3  Agent 3 évalué sur `data/raw/UNSW_NB15_testing-set.csv`, jamais vu
           pendant son entraînement, avec les prédictions des Agents 1/2 sur ce test

Exécution :

    python -m src.make_oof
    python -m src.train_agent3

Options utiles :
  --feature_set agents   seulement les signaux des Agents 1 et 2
  --split block          stress-test : 30 % dernières lignes du test (jamais pour l'train)
  --tag agents           suffixe les fichiers de sortie
  --no_tune, --seed
"""

import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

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
    p = argparse.ArgumentParser(description="Entraînement de l'Agent 3 (OOF -> test)")
    p.add_argument("--train", default="data/raw/UNSW_NB15_training-set.csv")
    p.add_argument("--test", default="data/raw/UNSW_NB15_testing-set.csv")
    p.add_argument("--agent1", default="outputs/agent1_results.csv")
    p.add_argument("--agent2", default="outputs/agent2_results.csv")
    p.add_argument("--agent1_oof", default="outputs/agent1_oof_train.csv")
    p.add_argument("--agent2_oof", default="outputs/agent2_oof_train.csv")
    p.add_argument("--feature_set", default="full", choices=["agents", "full"])
    p.add_argument("--split", default="full", choices=["full", "block"],
                   help="jeu d'évaluation : test entier ou 30 % dernières lignes")
    p.add_argument("--tag", default="", help="suffixe ajouté aux fichiers de sortie")
    p.add_argument("--block_fraction", type=float, default=0.3)
    p.add_argument("--no_tune", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="outputs/agent3_results.csv")
    p.add_argument("--summary_out", default="outputs/agent3_simulation_summary.json")
    p.add_argument("--model_out", default="saved_models/agent3_decision_tree.joblib")
    p.add_argument("--docs_dir", default="docs")
    return p.parse_args(argv)


def _tagged(path, tag):
    if not tag:
        return path
    root, ext = os.path.splitext(path)
    return f"{root}_{tag}{ext}"


def _check_alignment(agent, raw, name):
    """Vérifie que le fichier de passage et le CSV brut décrivent les mêmes lignes."""
    if len(agent) != len(raw):
        raise ValueError(
            f"{name} has {len(agent)} rows but the matching CSV has {len(raw)}"
        )
    if "event_id" in agent.columns:
        expected = np.arange(len(raw))
        if not np.array_equal(agent["event_id"].to_numpy(), expected):
            raise ValueError(f"{name} is not in the same order as its source CSV")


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
    plt.title(f"Agent 3 - evaluation on the test set ({tag or 'full'})")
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


def main(argv=None):
    args = parse_args(argv)
    np.random.seed(args.seed)

    out = _tagged(args.out, args.tag)
    summary_out = _tagged(args.summary_out, args.tag)
    model_out = _tagged(args.model_out, args.tag)
    metrics_out = os.path.join(args.docs_dir, _tagged("agent3_metrics.json", args.tag))
    rules_out = os.path.join(args.docs_dir, _tagged("agent3_tree_rules.txt", args.tag))

    # -------------------------------------------------------------------------
    # Phase 2 : entraînement sur les prédictions OOF du jeu d'entraînement
    # -------------------------------------------------------------------------
    train_raw = pd.read_csv(args.train)
    agent1_oof = pd.read_csv(args.agent1_oof)
    agent2_oof = load_agent_results(args.agent2_oof)
    _check_alignment(agent1_oof, train_raw, args.agent1_oof)
    _check_alignment(agent2_oof, train_raw, args.agent2_oof)

    y_train_target = build_decision_target(train_raw["label"], train_raw["attack_cat"])
    y_train_binary = train_raw["label"].values
    X_oof = build_features(agent2_oof, train_raw, args.feature_set)
    feature_names = list(X_oof.columns)

    a2_oof_acc = accuracy_score(
        y_train_binary, (agent2_oof["agent2_prediction"] == "Attack").astype(int))
    print(f"OOF sanity check - Agent 2 vs train labels: {a2_oof_acc:.4f}")
    if a2_oof_acc < 0.70:
        warnings.warn("Agent 2 OOF predictions look inconsistent with the training labels.")

    model, params = train_decision_tree(
        X_oof, y_train_target, tune=not args.no_tune, random_state=args.seed)
    print("Hyper-parameters:", params,
          "| depth:", model.get_depth(), "| leaves:", model.get_n_leaves())

    # -------------------------------------------------------------------------
    # Phase 3 : évaluation sur le test, jamais utilisé pour l'entraînement
    # -------------------------------------------------------------------------
    test_raw = pd.read_csv(args.test)
    agent1_test = pd.read_csv(args.agent1)
    agent2_test = load_agent_results(args.agent2)
    _check_alignment(agent1_test, test_raw, args.agent1)
    _check_alignment(agent2_test, test_raw, args.agent2)

    y_test_target = build_decision_target(test_raw["label"], test_raw["attack_cat"])
    y_test_binary = test_raw["label"].values
    X_test = build_features(agent2_test, test_raw, args.feature_set)[feature_names]

    idx = np.arange(len(test_raw))
    if args.split == "block":
        n_block = int(len(idx) * args.block_fraction)
        idx = idx[-n_block:]
    print(f"Evaluation set '{args.split}': {len(idx)} rows (never used to train Agent 3)")

    decisions, proba = predict_decision_tree(model, X_test)
    all_decisions, all_proba = decisions, proba
    y_true = y_test_target.iloc[idx].values
    y_pred = decisions[idx]
    yb = y_test_binary[idx]

    a2_test_acc = accuracy_score(
        y_test_binary, (agent2_test["agent2_prediction"] == "Attack").astype(int))
    print(f"Test sanity check - Agent 2 vs test labels: {a2_test_acc:.4f}")

    metrics = {
        "methodology": "Agent 3 trained on out-of-fold train predictions; "
                       "evaluated on the untouched test set",
        "params": {k: (None if v is None else v) for k, v in params.items()},
        "feature_set": args.feature_set,
        "evaluation_set": args.split,
        "block_fraction": args.block_fraction,
        "seed": args.seed,
        "n_oof_train": int(len(X_oof)),
        "n_test_total": int(len(idx) if args.split == "full" else len(test_raw)),
        "n_evaluated": int(len(idx)),
        "agent2_oof_accuracy_on_train": float(a2_oof_acc),
        "agent2_accuracy_on_test": float(a2_test_acc),
    }
    metrics["agent3_3class"] = evaluate_decisions(y_true, y_pred, "Agent 3 - test")
    metrics["agent3_cost_per_event"] = decision_cost(y_true, y_pred)
    metrics["agent3_critical_errors"] = critical_errors(y_true, y_pred)
    print("Mean decision cost per event:", round(metrics["agent3_cost_per_event"], 4))
    print("Critical errors:", metrics["agent3_critical_errors"])

    views = {
        "Agent 1 alone": (agent1_test["prediction"] == "Attack").astype(int).values[idx],
        "Agent 2 alone": (agent2_test["agent2_prediction"] == "Attack").astype(int).values[idx],
        "Pipeline (Agent 1 AND Agent 2)": agent2_test["confirmed_attack"].astype(int).values[idx],
        "Agent 3 (decision != Monitor)": (y_pred != "Monitor").astype(int),
    }
    metrics["binary_view_test"] = {}
    for name, pred in views.items():
        evaluate_model(yb, pred, f"Test - {name}")
        metrics["binary_view_test"][name] = binary_summary(yb, pred)

    imp = feature_importances(model, feature_names)
    metrics["top_feature_importances"] = imp.head(15).round(4).to_dict()
    print("\nTop features:\n", imp.head(15).round(4).to_string())

    # -------------------------------------------------------------------------
    # Artefacts
    # -------------------------------------------------------------------------
    os.makedirs(args.docs_dir, exist_ok=True)
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False, default=float)
    with open(rules_out, "w", encoding="utf-8") as f:
        f.write(explain_tree(model, feature_names))
    save_figures(model, feature_names, y_true, y_pred, args.docs_dir, args.tag)

    split_col = np.full(len(test_raw), "test_excluded", dtype=object)
    split_col[idx] = "test"
    reasons = explain_decisions(model, feature_names, X_test)
    results = pd.DataFrame({
        "event_id": np.arange(len(test_raw)),
        "confirmed_attack": agent2_test["confirmed_attack"].values,
        "agent3_decision": all_decisions,
        "agent3_confidence": all_proba.max(axis=1).round(4),
        "agent3_prob_monitor": all_proba[:, 0].round(4),
        "agent3_prob_alert": all_proba[:, 1].round(4),
        "agent3_prob_isolate": all_proba[:, 2].round(4),
        "agent3_action": [ACTIONS[d] for d in all_decisions],
        "agent3_split": split_col,
        "agent3_reason": reasons,
    })
    for path in (out, summary_out, model_out):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    results.to_csv(out, index=False)
    print(f"\nSaved {out}")

    sim = ResponseSimulator()
    summary = sim.run(idx, y_pred, all_proba[idx].max(axis=1))
    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("Simulated response:", summary)

    save_agent3(model, feature_names, args.feature_set, model_out, params)
    print(f"Saved {model_out} and {metrics_out}")
    return metrics


if __name__ == "__main__":
    main()
