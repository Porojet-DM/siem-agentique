"""
Smoke test of Agent 3 on SYNTHETIC data (see make_fake_unsw.py).

    python -m tests.test_agent3_smoke        (from the repository root)

Checks the corrected methodology: trained on OOF predictions from the train
file, evaluated on the untouched test file.
"""

import json
import os
import tempfile

import pandas as pd

from src.agent3_config import DECISIONS
from src.models.decision_tree import load_agent3, predict_decision_tree
from src.preprocessing.agent3_features import build_features, load_agent_results
from src.train_agent3 import main
from tests.make_fake_unsw import make_fake_data


def test_pipeline_runs_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        test_csv = os.path.join(tmp, "test.csv")
        train_csv = os.path.join(tmp, "train.csv")
        agent1_csv = os.path.join(tmp, "agent1_results.csv")
        agent2_csv = os.path.join(tmp, "agent2_results.csv")
        agent1_oof_csv = os.path.join(tmp, "agent1_oof_train.csv")
        agent2_oof_csv = os.path.join(tmp, "agent2_oof_train.csv")
        make_fake_data(test_csv, agent2_csv, n=4000, train_path=train_csv,
                       agent1_path=agent1_csv, agent1_oof_path=agent1_oof_csv,
                       agent2_oof_path=agent2_oof_csv)

        out = os.path.join(tmp, "agent3_results.csv")
        model_path = os.path.join(tmp, "agent3.joblib")
        for feature_set in ("full", "agents"):
            main([
                "--train", train_csv, "--test", test_csv,
                "--agent1", agent1_csv, "--agent2", agent2_csv,
                "--agent1_oof", agent1_oof_csv, "--agent2_oof", agent2_oof_csv,
                "--feature_set", feature_set, "--no_tune",
                "--out", out, "--model_out", model_path,
                "--summary_out", os.path.join(tmp, "summary.json"),
                "--docs_dir", os.path.join(tmp, "docs"),
            ])

            res = pd.read_csv(out)
            assert len(res) == 4000
            assert set(res["agent3_decision"]) <= set(DECISIONS)
            assert set(res["agent3_split"]) == {"test"}
            metrics = json.load(open(os.path.join(tmp, "docs", "agent3_metrics.json")))
            assert metrics["feature_set"] == feature_set
            assert metrics["n_oof_train"] == 4000
            assert metrics["n_evaluated"] == 4000

            # the saved model must be usable on its own (what the demo does)
            bundle = load_agent3(model_path)
            agent = load_agent_results(agent2_csv)
            X = build_features(agent, pd.read_csv(test_csv), bundle["feature_set"])
            decisions, proba = predict_decision_tree(bundle["model"], X[bundle["feature_names"]])
            assert (decisions == res["agent3_decision"].values).all()
            assert proba.shape == (4000, 3)


if __name__ == "__main__":
    test_pipeline_runs_end_to_end()
    print("\nOK - smoke test passed (synthetic data).")
