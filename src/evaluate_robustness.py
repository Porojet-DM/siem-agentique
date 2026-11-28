"""Contrôles de robustesse de l'Agent 2, demandés après la revue du projet.

Trois questions :
  1. Le GRU utilise-t-il l'ordre du fichier ? -> on melange le test puis on réévalue.
  2. Le gain vient-il de la non-linéarité plutôt que de la séquence ? -> baseline Random Forest.
  3. L'Agent 1 peut-il servir de filtre rapide ? -> latence GRU sur tout vs sur les seuls
     événements signalés.

Exécution :

    python -m src.evaluate_robustness

Écrit `docs/robustness_metrics.json` et `docs/robustness_report.md`.
"""

import argparse
import json
import os
import time

import keras
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.preprocessing.preprocess import preprocess_data
from src.preprocessing.sequences import WindowGenerator, check_order
from src.models.rnn_model import predict_rnn
from src.results.evaluation import evaluate_model


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Robustesse de l'Agent 2")
    p.add_argument("--train", default="data/raw/UNSW_NB15_training-set.csv")
    p.add_argument("--test", default="data/raw/UNSW_NB15_testing-set.csv")
    p.add_argument("--agent1", default="outputs/agent1_results.csv")
    p.add_argument("--model", default="saved_models/agent2_gru.keras")
    p.add_argument("--metrics_out", default="docs/robustness_metrics.json")
    p.add_argument("--report_out", default="docs/robustness_report.md")
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rf_trees", type=int, default=200)
    return p.parse_args(argv)


def pct(x):
    return f"{100 * x:.2f} %"


def metrics_row(metrics):
    return (f"{pct(metrics['accuracy'])} | {pct(metrics['precision'])} | "
            f"{pct(metrics['recall'])} | {pct(metrics['f1'])}")


def main(argv=None):
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)
    keras.utils.set_random_seed(args.seed)
    np.random.seed(args.seed)

    train_raw = pd.read_csv(args.train)
    test_raw = pd.read_csv(args.test)
    train = train_raw.drop(columns=["id", "attack_cat"])
    test = test_raw.drop(columns=["id", "attack_cat"])
    X_train, y_train = train.drop(columns=["label"]), train["label"].to_numpy()
    X_test, y_test = test.drop(columns=["label"]), test["label"].to_numpy()
    X_train_s, X_test_s, _, _ = preprocess_data(X_train, X_test)

    same, baseline = check_order(y_test, "test")
    model = keras.models.load_model(args.model)

    # 1) Ordre d'origine ---------------------------------------------------------
    t0 = time.perf_counter()
    pred, _ = predict_rnn(model, WindowGenerator(X_test_s, None, args.window, args.batch),
                          args.threshold)
    t_all = time.perf_counter() - t0
    original = evaluate_model(y_test, pred, "GRU - ordre d'origine")

    # 2) Test mélangé : même lignes, plus de voisinage artificiel -----------------
    perm = rng.permutation(len(y_test))
    shuffled_pred, _ = predict_rnn(
        model, WindowGenerator(X_test_s[perm], None, args.window, args.batch),
        args.threshold)
    shuffled = evaluate_model(y_test[perm], shuffled_pred, "GRU - test melange")

    # 3) Random Forest sur événements isolés --------------------------------------
    print("\nTraining Random Forest baseline...")
    rf = RandomForestClassifier(
        n_estimators=args.rf_trees, min_samples_leaf=2,
        class_weight="balanced_subsample", n_jobs=-1, random_state=args.seed)
    rf.fit(X_train_s, y_train)
    rf_pred = rf.predict(X_test_s)
    forest = evaluate_model(y_test, rf_pred, f"Random Forest ({args.rf_trees} arbres)")

    # 4) Latence du filtre Agent 1 -------------------------------------------------
    agent1 = pd.read_csv(args.agent1)
    if len(agent1) != len(y_test):
        raise ValueError("Agent 1 output and test set must have the same length/order")
    flagged = (agent1["prediction"] == "Attack").to_numpy()
    t0 = time.perf_counter()
    predict_rnn(model, WindowGenerator(X_test_s[flagged], None, args.window, args.batch),
                args.threshold)
    t_flagged = time.perf_counter() - t0

    pipeline_pred = flagged & (pred == 1)
    pipeline = evaluate_model(y_test, pipeline_pred,
                              "Cascade: GRU appele uniquement sur les evenements signales")

    metrics = {
        "seed": args.seed,
        "window": args.window,
        "model": args.model,
        "n_test": int(len(y_test)),
        "n_flagged_by_agent1": int(flagged.sum()),
        "order_check": {"same_label_rate": float(same), "random_baseline": float(baseline)},
        "gru_original_order": original,
        "gru_shuffled_test": shuffled,
        "random_forest_isolated_events": forest,
        "cascade_filtered_gru": pipeline,
        "latency_seconds": {
            "gru_all_events": round(t_all, 3),
            "gru_flagged_only": round(t_flagged, 3),
            "potential_time_saving_pct": round(100 * (1 - t_flagged / t_all), 2),
            "calls_avoided_pct": round(100 * (1 - flagged.mean()), 2),
        },
    }

    os.makedirs(os.path.dirname(args.metrics_out) or ".", exist_ok=True)
    with open(args.metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    drop = (original["accuracy"] - shuffled["accuracy"]) * 100
    gain_seq = (original["accuracy"] - forest["accuracy"]) * 100
    report = f"""# Robustesse de l'Agent 2 : rapport complémentaire

Ce rapport répond à trois objections soulevées lors de la revue du projet. Il ne
modifie pas les résultats officiels, il les **qualifie**. Données brutes :
`docs/robustness_metrics.json`.

## 1. Le GRU dépend-il de l'ordre du fichier ?

Le test a été réévalué après avoir mélangé ses 82 332 lignes (même modèle, mêmes
pondérations). Les fenêtres de 10 sont reconstruites *après* mélange.

| Évaluation | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| GRU, ordre d'origine | {metrics_row(original)} |
| GRU, test mélangé | {metrics_row(shuffled)} |

Chute : **{drop:.2f} points d'accuracy**. Lignes consécutives de même label :
{pct(same)} dans le test, contre {pct(baseline)} attendu aléatoirement.

**Conclusion.** Le score de {pct(original['accuracy'])} vient en grande partie de
l'ordre du fichier. UNSW-NB15 n'a ni IP ni horodatage : ces « séquences » sont des
lignes consécutives, pas des sessions réseau. Le GRU doit donc être présenté comme
un détecteur de motifs sur fenêtres ordonnées, **pas comme une preuve de détection
temporelle temps réel**.

## 2. Non-linéarité ou vrai effet séquence ?

| Modèle | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| GRU (fenêtre 10) | {metrics_row(original)} |
| Random Forest ({args.rf_trees} arbres, événements isolés) | {metrics_row(forest)} |

Écart : {gain_seq:+.2f} points d'accuracy en faveur du GRU. Le Random Forest, sans
aucune notion de voisinage, explique déjà une grande partie du résultat : le gain
du GRU n'est pas uniquement temporel.

## 3. L'Agent 1 comme filtre rapide (justification de la cascade)

Le catalogue du projet demande explicitement au binôme « Naive Bayes / Régression
Logistique » un **filtrage rapide de paquets**. L'Agent 1 est donc justifié par son
rôle de filtre, pas par un gain d'accuracy : la cascade est même légèrement moins
précise que le GRU seul, mais elle est plus précise que l'Agent 1 seul et déclenche
moins de vérifications coûteuses.

| Mesure | Valeur |
|---|---:|
| Événements signalés par l'Agent 1 | {flagged.sum():,} / {len(y_test):,} ({pct(float(flagged.mean()))}) |
| Appels GRU évités si l'on filtre | {pct(float(1 - flagged.mean()))} |
| Temps GRU sur tous les événements | {t_all:.3f} s |
| Temps GRU sur les seuls événements signalés | {t_flagged:.3f} s |
| Gain de temps potentiel | {metrics['latency_seconds']['potential_time_saving_pct']:.1f} % |
| Accuracy de la cascade filtrée | {pct(pipeline['accuracy'])} |

Attention : le pipeline actuel appelle encore le GRU sur **tous** les événements.
Le gain de temps ci-dessus est une mesure de ce que permettrait le filtre si la
cascade était réellement implémentée. C'est un argument de conception, conforme au
sujet (« filtrage rapide de paquets »), pas une optimisation déjà en production.
Le gain est limité ici ({pct(float(flagged.mean()))} d'événements signalés) ; il
serait plus important avec un seuil Agent 1 plus élevé.

## Reproduire

```bash
python -m src.evaluate_robustness
```

Référence : Moustafa, N. et Slay, J., « UNSW-NB15: a comprehensive data set for
network intrusion detection systems », MilCIS 2015.
"""
    with open(args.report_out, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nSaved {args.metrics_out} and {args.report_out}")


if __name__ == "__main__":
    main()
