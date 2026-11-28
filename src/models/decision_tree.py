"""
Agent 3 - Decision Agent: Decision Tree.

Decides, for each network event already analysed by Agent 1 and Agent 2:
    Monitor -> nothing to do, keep watching
    Alert   -> notify the SOC analyst
    Isolate -> cut the host off the network

A Decision Tree is used on purpose: every decision can be explained by a short
list of rules (see `explain_tree`), which is what a SOC analyst needs.
"""

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_text

from src.agent3_config import DECISIONS

PARAM_GRID = {
    "max_depth": [4, 6, 8],
    "min_samples_leaf": [20, 100, 300],
    "criterion": ["gini", "entropy"],
    "class_weight": [None, "balanced"],
}


def build_decision_tree(max_depth=6, min_samples_leaf=100, criterion="gini",
                        class_weight=None, random_state=42):
    return DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        criterion=criterion,
        class_weight=class_weight,
        random_state=random_state,
    )


def train_decision_tree(X_train, y_train, tune=True, cv=5, n_jobs=-1,
                        random_state=42):
    """Return (model, params). With tune=True the depth/leaf size are chosen by CV (macro F1)."""
    if not tune:
        model = build_decision_tree(random_state=random_state)
        model.fit(X_train, y_train)
        return model, {"max_depth": 6, "min_samples_leaf": 100,
                       "criterion": "gini", "class_weight": None}

    search = GridSearchCV(
        DecisionTreeClassifier(random_state=random_state),
        PARAM_GRID,
        scoring="f1_macro",
        cv=StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state),
        n_jobs=n_jobs,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def predict_decision_tree(model, X):
    """
    Return (decisions, probabilities), same style as Agent 1 and Agent 2.
    probabilities has shape (n, 3), columns ordered as DECISIONS.
    """
    decisions = model.predict(X)
    proba = pd.DataFrame(model.predict_proba(X), columns=model.classes_)
    proba = proba.reindex(columns=DECISIONS, fill_value=0.0)
    return decisions, proba.values


def explain_tree(model, feature_names, max_depth=None):
    """Human-readable rules of the tree."""
    return export_text(model, feature_names=list(feature_names), max_depth=max_depth or 99)


def explain_decision(model, feature_names, row, keep_last=3):
    """Reason for ONE decision, written as the conditions met along the tree path.

    Example: `a2_attack_prob <= 0.812; proto_udp > 0.500 -> Isolate`.
    This is the per-event counterpart of `explain_tree` and is written in
    `outputs/agent3_results.csv` as `agent3_reason` (decision journal).
    """
    row = np.asarray(row).reshape(1, -1)
    path = model.decision_path(row)
    nodes = [int(n) for n in path.indices]
    features = list(feature_names)
    conditions = []
    for node in nodes:
        if model.tree_.children_left[node] == -1:  # leaf, no condition
            continue
        col = int(model.tree_.feature[node])
        threshold = float(model.tree_.threshold[node])
        operator = "<=" if row[0, col] <= threshold else ">"
        conditions.append(f"{features[col]} {operator} {threshold:.3f}")
    reason = "; ".join(conditions[-keep_last:]) if conditions else "always"
    return f"{reason} -> {model.predict(row)[0]}"


def explain_decisions(model, feature_names, X, keep_last=3):
    """Batch version of `explain_decision` (one decision_path call for all rows)."""
    path = model.decision_path(X)
    features = list(feature_names)
    tree = model.tree_
    X_arr = np.asarray(X)
    out = []
    for i in range(path.shape[0]):
        nodes = [int(n) for n in path.indices[path.indptr[i]:path.indptr[i + 1]]]
        conditions = []
        for node in nodes:
            if tree.children_left[node] == -1:
                continue
            col = int(tree.feature[node])
            threshold = float(tree.threshold[node])
            op = "<=" if float(X_arr[i, col]) <= threshold else ">"
            conditions.append(f"{features[col]} {op} {threshold:.3f}")
        reason = "; ".join(conditions[-keep_last:]) if conditions else "always"
        out.append(reason)
    return out


def feature_importances(model, feature_names):
    s = pd.Series(model.feature_importances_, index=list(feature_names))
    return s.sort_values(ascending=False)


def save_agent3(model, feature_names, feature_set, path, params=None):
    joblib.dump({
        "model": model,
        "feature_names": list(feature_names),
        "feature_set": feature_set,
        "decisions": DECISIONS,
        "params": params or {},
        "sklearn_version": sklearn.__version__,
    }, path)


def load_agent3(path):
    bundle = joblib.load(path)
    if bundle.get("sklearn_version") != sklearn.__version__:
        print(f"[warning] model trained with scikit-learn {bundle.get('sklearn_version')}, "
              f"running with {sklearn.__version__}")
    return bundle
