"""Couche de lecture/validation pour le dashboard SIEM Agentique.

Cette couche est independante de l'interface : elle lit les artefacts reellement
present dans le depot, les valide, et produit un JSON sain. Aucune donnee
n'est inventee : les champs absents sont explicitement marques null / missing.
"""

import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# None = tous les événements. Le tableau reste paginé côté navigateur.
EVENT_LIMIT = None

EVENT_COLUMNS = [
    "event_id", "real_label", "attack_cat", "predicted_label",
    "agent1_prediction", "agent1_probability",
    "agent2_prediction", "agent2_probability", "confirmed_attack",
    "agent3_decision", "agent3_confidence",
    "agent3_prob_monitor", "agent3_prob_alert", "agent3_prob_isolate",
    "agent3_action", "agent3_reason",
]

FILES = {
    "a1_metrics": "docs/agent1_metrics.json",
    "a2_metrics": "docs/agent2_metrics.json",
    "a2_w1_metrics": "docs/agent2_metrics_window1.json",
    "oof_metrics": "docs/oof_metrics.json",
    "a3_metrics": "docs/agent3_metrics.json",
    "a3_agents_metrics": "docs/agent3_metrics_agents.json",
    "a3_block_metrics": "docs/agent3_metrics_block.json",
    "robustness": "docs/robustness_metrics.json",
    "simulation": "outputs/agent3_simulation_summary.json",
    "rules": "docs/agent3_tree_rules.txt",
    "a1_csv": "outputs/agent1_results.csv",
    "a2_csv": "outputs/agent2_results.csv",
    "a3_csv": "outputs/agent3_results.csv",
    "a1_oof_csv": "outputs/agent1_oof_train.csv",
    "a2_oof_csv": "outputs/agent2_oof_train.csv",
    "raw_test": "data/raw/UNSW_NB15_testing-set.csv",
    "raw_train": "data/raw/UNSW_NB15_training-set.csv",
}


def _read_json(rel):
    path = ROOT / rel
    if not path.is_file():
        return None, "missing", 0
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle), "ok", path.stat().st_size
    except Exception as exc:
        return None, f"error:{type(exc).__name__}", path.stat().st_size


def _read_text(rel, limit=None):
    path = ROOT / rel
    if not path.is_file():
        return None, "missing", 0
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            text = handle.read()
        return (text[:limit] if limit else text), "ok", path.stat().st_size
    except Exception as exc:
        return None, f"error:{type(exc).__name__}", path.stat().st_size


def _read_csv(rel, usecols=None, nrows=None):
    path = ROOT / rel
    if not path.is_file():
        return None, "missing", 0
    try:
        df = pd.read_csv(path, encoding="utf-8-sig", usecols=usecols, nrows=nrows)
        if df.empty:
            return df, "empty", path.stat().st_size
        return df, "ok", path.stat().st_size
    except Exception as exc:
        return None, f"error:{type(exc).__name__}", path.stat().st_size


def _count_csv(rel):
    path = ROOT / rel
    if not path.is_file():
        return None
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as handle:
            return max(sum(1 for _ in handle) - 1, 0)
    except Exception:
        return None


def _number(value):
    try:
        if pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _round(value, digits=4):
    number = _number(value)
    return None if number is None else round(number, digits)


def _bool(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    return str(value).strip().lower() in ("true", "1", "attack", "yes")


def _metric_block(metrics, key):
    if not isinstance(metrics, dict) or not isinstance(metrics.get(key), dict):
        return None
    block = metrics[key]
    return {
        "accuracy": _number(block.get("accuracy")),
        "precision": _number(block.get("precision")),
        "recall": _number(block.get("recall")),
        "f1": _number(block.get("f1")),
        "confusion_matrix": block.get("confusion_matrix"),
    }


def _counts(series):
    if series is None:
        return {}
    return {str(k): int(v) for k, v in series.value_counts(dropna=False).items()}


def build():
    j = {}
    statuses = {}
    sizes = {}
    for key, rel in FILES.items():
        if rel.endswith(".json"):
            j[key], statuses[key], sizes[key] = _read_json(rel)
        elif rel.endswith(".txt"):
            j[key], statuses[key], sizes[key] = _read_text(rel, limit=6000)
        else:
            j[key], statuses[key], sizes[key] = _read_csv(rel, nrows=5)

    a1 = j["a1_metrics"] if statuses["a1_metrics"] == "ok" else {}
    a2 = j["a2_metrics"] if statuses["a2_metrics"] == "ok" else {}
    a3 = j["a3_metrics"] if statuses["a3_metrics"] == "ok" else {}
    oof = j["oof_metrics"] if statuses["oof_metrics"] == "ok" else {}
    robust = j["robustness"] if statuses["robustness"] == "ok" else {}
    sim = j["simulation"] if statuses["simulation"] == "ok" else {}
    a2w1 = j["a2_w1_metrics"] if statuses["a2_w1_metrics"] == "ok" else {}

    a3df, s_a3, _ = _read_csv(FILES["a3_csv"])
    a2df, s_a2, _ = _read_csv(FILES["a2_csv"])
    a1df, s_a1, _ = _read_csv(FILES["a1_csv"])
    raw, s_raw, _ = _read_csv(
        FILES["raw_test"], usecols=["label", "attack_cat"])

    n_events = len(a3df) if s_a3 == "ok" else None
    decisions = _counts(a3df["agent3_decision"]) if s_a3 == "ok" else {}
    decision_counts = {
        "Monitor": int(decisions.get("Monitor", 0)),
        "Alert": int(decisions.get("Alert", 0)),
        "Isolate": int(decisions.get("Isolate", 0)),
    }

    # Trafic reel : priorite au brut, repli sur la matrice de confusion GRU.
    traffic, traffic_source = {}, "aucune source disponible"
    if s_raw == "ok" and "label" in raw.columns:
        traffic = _counts(raw["label"])
        traffic_source = "data/raw/UNSW_NB15_testing-set.csv"
    else:
        cm = _metric_block(a2, "rnn_alone")
        if cm and cm.get("confusion_matrix"):
            matrix = cm["confusion_matrix"]
            if len(matrix) == 2 and len(matrix[0]) == 2:
                traffic = {
                    "0": int(matrix[0][0]) + int(matrix[0][1]),
                    "1": int(matrix[1][0]) + int(matrix[1][1]),
                }
                traffic_source = "docs/agent2_metrics.json (matrice de confusion)"

    categories = (_counts(raw["attack_cat"]) if s_raw == "ok"
                  and "attack_cat" in raw.columns else {})

    binary3 = {}
    if isinstance(a3.get("binary_view_test"), dict):
        binary3 = a3["binary_view_test"].get("Agent 3 (decision != Monitor)", {})

    isolate_actions = sim.get("actions", {}) if isinstance(sim, dict) else {}
    detected = decision_counts["Alert"] + decision_counts["Isolate"]

    kpis = [
        {"label": "Événements analysés", "value": n_events,
         "detail": "outputs/agent3_results.csv"},
        {"label": "Attaques détectées", "value": detected if n_events else None,
         "detail": "décision Agent 3 ≠ Monitor"},
        {"label": "Événements normaux", "value": traffic.get("0"),
         "detail": f"label=0 · {traffic_source}"},
        {"label": "Taux de détection", "value": _number(binary3.get("recall")),
         "detail": "recall (vue binaire Agent 3)", "format": "percent"},
        {"label": "Alertes générées", "value": sim.get("alerts_opened", decision_counts["Alert"]),
         "detail": "tickets simulés (outputs/agent3_simulation_summary.json)"},
        {"label": "Décisions Isolate", "value": decision_counts["Isolate"],
         "detail": f"{isolate_actions.get('isolate_host', 0)} nouveaux isolements · "
                   f"{sim.get('unique_hosts_quarantined', 0)} hôtes uniques"},
    ]

    # Événements alignés par POSITION (event_id != id du brut).
    # Format colonnaire compact : indispensable pour embarquer les 82 332 lignes.
    events = []
    if s_a3 == "ok":
        limit = len(a3df) if EVENT_LIMIT is None else min(EVENT_LIMIT, len(a3df))
        for i in range(limit):
            r3 = a3df.iloc[i]
            r2 = a2df.iloc[i] if s_a2 == "ok" and i < len(a2df) else None
            rr = raw.iloc[i] if s_raw == "ok" and i < len(raw) else None
            decision = str(r3.get("agent3_decision", ""))
            events.append([
                int(_number(r3.get("event_id"))) if _number(r3.get("event_id")) is not None else None,
                int(rr["label"]) if rr is not None and pd.notna(rr["label"]) else None,
                str(rr["attack_cat"]) if rr is not None and pd.notna(rr["attack_cat"]) else None,
                0 if decision == "Monitor" else 1,
                str(r2.get("agent1_prediction")) if r2 is not None else None,
                _round(r2.get("agent1_attack_probability")) if r2 is not None else None,
                str(r2.get("agent2_prediction")) if r2 is not None else None,
                _round(r2.get("agent2_attack_probability")) if r2 is not None else None,
                _bool(r2.get("confirmed_attack")) if r2 is not None else None,
                decision,
                _round(r3.get("agent3_confidence")),
                _round(r3.get("agent3_prob_monitor")),
                _round(r3.get("agent3_prob_alert")),
                _round(r3.get("agent3_prob_isolate")),
                str(r3.get("agent3_action", "")),
                str(r3.get("agent3_reason", "")),
            ])

    # Catégorie x décision (sur les lignes où le brut est disponible).
    by_decision = {}
    if s_raw == "ok" and s_a3 == "ok" and len(raw) == len(a3df):
        cross = pd.crosstab(raw["attack_cat"].fillna("Normal"),
                            a3df["agent3_decision"])
        top = cross.sum(axis=1).sort_values(ascending=False).head(10)
        by_decision = {
            str(cat): {str(c): int(cross.loc[cat, c]) for c in cross.columns}
            for cat in top.index
        }

    comparison = []
    for name, block, source in [
        ("Agent 1 — Logistic Regression", _metric_block(a1, "logistic_regression"), "docs/agent1_metrics.json"),
        ("Agent 1 — Gaussian NB", _metric_block(a1, "naive_bayes"), "docs/agent1_metrics.json"),
        ("Agent 2 — GRU", _metric_block(a2, "rnn_alone"), "docs/agent2_metrics.json"),
        ("Pipeline — A1 AND A2", _metric_block(a2, "pipeline_agent1_and_agent2"), "docs/agent2_metrics.json"),
        ("Agent 3 — vue binaire", binary3, "docs/agent3_metrics.json"),
    ]:
        if block:
            comparison.append({
                "name": name, "source": source,
                "accuracy": block.get("accuracy"),
                "precision": block.get("precision"),
                "recall": block.get("recall"),
                "f1": block.get("f1"),
            })

    steps = [
        {
            "name": "Dataset UNSW-NB15", "role": "Jeux training / testing réels",
            "outputs": [FILES["raw_train"], FILES["raw_test"]],
            "events": (_count_csv(FILES["raw_train"]) or 0) + (_count_csv(FILES["raw_test"]) or 0),
            "metrics": None, "duration": None,
        },
        {
            "name": "Preprocessing", "role": "Encodage one-hot + standardisation",
            "outputs": ["src/preprocessing/preprocess.py"],
            "events": None, "metrics": None, "duration": None,
        },
        {
            "name": "Agent 1 — Fast Detection", "role": "Logistic Regression, filtrage rapide",
            "outputs": [FILES["a1_csv"], "saved_models/agent1_logistic_regression.joblib"],
            "events": len(a1df) if s_a1 == "ok" else None,
            "metrics": _metric_block(a1, "logistic_regression"), "duration": None,
        },
        {
            "name": "Agent 2 — Behavioral Analysis", "role": "GRU sur fenêtres de 10 événements",
            "outputs": [FILES["a2_csv"], "saved_models/agent2_gru.keras"],
            "events": len(a2df) if s_a2 == "ok" else None,
            "metrics": _metric_block(a2, "rnn_alone"),
            "duration": (robust.get("latency_seconds", {}).get("gru_all_events")
                         if isinstance(robust.get("latency_seconds"), dict) else None),
            "duration_label": "inférence GRU (robustness_metrics.json)",
        },
        {
            "name": "OOF — entraînement Agent 3", "role": "5 plis stratifiés sur le train",
            "outputs": [FILES["a1_oof_csv"], FILES["a2_oof_csv"], "docs/oof_metrics.json"],
            "events": oof.get("n_rows"), "metrics": {
                "agent1_oof_accuracy": oof.get("agent1_oof_accuracy"),
                "agent2_oof_accuracy": oof.get("agent2_oof_accuracy"),
            }, "duration": None,
        },
        {
            "name": "Agent 3 — Decision Agent", "role": "Decision Tree sur prédictions OOF",
            "outputs": [FILES["a3_csv"], "saved_models/agent3_decision_tree.joblib"],
            "events": a3.get("n_evaluated"),
            "metrics": {
                "accuracy": a3.get("agent3_3class", {}).get("accuracy"),
                "f1_macro": a3.get("agent3_3class", {}).get("f1_macro"),
                "cost": a3.get("agent3_cost_per_event"),
            }, "duration": None,
        },
        {
            "name": "Final Security Decision", "role": "Monitor / Alert / Isolate + réponse simulée",
            "outputs": [FILES["a3_csv"], "outputs/agent3_simulation_summary.json"],
            "events": n_events,
            "metrics": {"decisions": decision_counts}, "duration": None,
        },
    ]

    artifact_files = sorted(set(
        list(FILES.values()) + [
            "saved_models/agent1_logistic_regression.joblib",
            "saved_models/agent2_gru.keras",
            "saved_models/agent3_decision_tree.joblib",
            "docs/agent1_report.md", "docs/agent2_report.md",
            "docs/agent3_report.md", "docs/robustness_report.md",
            "docs/agent3_confusion_matrix.png", "docs/agent3_tree.png",
        ]
    ))
    artifacts = []
    for rel in artifact_files:
        path = ROOT / rel
        artifacts.append({
            "path": rel,
            "type": path.suffix.lower().lstrip(".") or "file",
            "status": "ok" if path.is_file() else "missing",
            "bytes": path.stat().st_size if path.is_file() else 0,
        })

    return {
        "source_files": FILES,
        "status": statuses,
        "sizes": sizes,
        "overview": {
            "kpis": kpis,
            "traffic": traffic,
            "traffic_source": traffic_source,
            "categories": categories,
            "decisions": decision_counts,
            "comparison": comparison,
            "confusion": {
                "Agent 1 — LR": a1.get("logistic_regression", {}).get("confusion_matrix"),
                "Agent 1 — NB": a1.get("naive_bayes", {}).get("confusion_matrix"),
                "Agent 2 — GRU": a2.get("rnn_alone", {}).get("confusion_matrix"),
                "Agent 3 — 3 classes": a3.get("agent3_3class", {}).get("confusion_matrix"),
            },
            "pipeline_summary": {
                "dataset": "UNSW-NB15",
                "events": n_events,
                "agents": ["Agent 1 — Logistic Regression",
                           "Agent 2 — GRU (window 10)",
                           "Agent 3 — Decision Tree"],
                "result_files": [FILES["a1_csv"], FILES["a2_csv"], FILES["a3_csv"]],
                "artifact_status": {k: statuses.get(k) for k in FILES},
            },
        },
        "events": {
            "total": n_events,
            "sample_size": len(events),
            "columns": EVENT_COLUMNS,
            "rows": events,
            "categories": sorted(categories),
            "decisions": sorted(decision_counts),
            "results": ["Attack", "Normal"],
        },
        "agents": {
            "agent1": {
                "status": statuses["a1_metrics"],
                "model": "Logistic Regression",
                "metrics": _metric_block(a1, "logistic_regression"),
                "naive_bayes": _metric_block(a1, "naive_bayes"),
            },
            "agent2": {
                "status": statuses["a2_metrics"],
                "model": a2.get("cell", "gru").upper(),
                "window": a2.get("window"),
                "epochs": a2.get("epochs"),
                "metrics": _metric_block(a2, "rnn_alone"),
                "order_check": a2.get("order_check"),
                "data_quality": a2.get("data_quality"),
                "ablations": {
                    "window_1": _metric_block(a2w1, "rnn_alone"),
                    "shuffled": robust.get("gru_shuffled_test"),
                    "random_forest": robust.get("random_forest_isolated_events"),
                    "original_order": robust.get("gru_original_order"),
                },
                "latency": robust.get("latency_seconds"),
            },
            "agent3": {
                "status": statuses["a3_metrics"],
                "model": "Decision Tree",
                "feature_set": a3.get("feature_set"),
                "metrics_3class": a3.get("agent3_3class"),
                "binary_view": a3.get("binary_view_test"),
                "cost": a3.get("agent3_cost_per_event"),
                "critical_errors": a3.get("agent3_critical_errors"),
                "rules": (j.get("rules") or "").splitlines()[:40],
                "variants": {
                    "agents": j.get("a3_agents_metrics"),
                    "block": j.get("a3_block_metrics"),
                },
            },
            "comparison": comparison,
        },
        "decisions": {
            "counts": decision_counts,
            "severity_derived": {
                "Faible — Monitor": decision_counts["Monitor"],
                "Moyen — Alert": decision_counts["Alert"],
                "Critique — Isolate": decision_counts["Isolate"],
            },
            "category_by_decision": by_decision,
            "simulation": sim,
            "explanations": [
                {"decision": "MONITOR", "color": "green",
                 "text": "Événement surveillé sans escalade particulière."},
                {"decision": "ALERT", "color": "orange",
                 "text": "Événement nécessitant une investigation par le SOC."},
                {"decision": "ISOLATE", "color": "red",
                 "text": "Décision d'isolation simulée par le système."},
            ],
        },
        "pipeline": {"steps": steps, "artifacts": artifacts},
    }


if __name__ == "__main__":
    payload = build()
    out = ROOT / "outputs" / "dashboard_data.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    print(f"Saved {out} ({os.path.getsize(out)} bytes)")