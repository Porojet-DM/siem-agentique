"""
Agent 3 - end-to-end demo (Agent 1 -> Agent 2 -> Agent 3 -> simulated response).

Run from the repository root, after src.train_agent3 has produced the model:

    python demo/agent3_demo.py --test data/raw/UNSW_NB15_testing-set.csv --n 15

It replays a few network events through the model and prints, for each one, what
the two first agents said, what Agent 3 decides and which response is simulated.
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agent3_config import DECISIONS  # noqa: E402
from src.models.decision_tree import load_agent3, predict_decision_tree  # noqa: E402
from src.preprocessing.agent3_features import build_features, load_agent_results  # noqa: E402
from src.simulation.response import ResponseSimulator  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--agent2", default="outputs/agent2_results.csv")
    p.add_argument("--test", default="data/raw/UNSW_NB15_testing-set.csv")
    p.add_argument("--model", default="saved_models/agent3_decision_tree.joblib")
    p.add_argument("--n", type=int, default=15, help="number of events to replay")
    p.add_argument("--delay", type=float, default=0.0, help="seconds between events (live effect)")
    p.add_argument("--seed", type=int, default=7)
    return p.parse_args()


def main():
    args = parse_args()
    bundle = load_agent3(args.model)
    agent = load_agent_results(args.agent2)
    test = pd.read_csv(args.test) if bundle["feature_set"] == "full" else None

    X = build_features(agent, test, bundle["feature_set"])[bundle["feature_names"]]
    decisions, proba = predict_decision_tree(bundle["model"], X)
    confidence = proba.max(axis=1)

    # a sample with a bit of everything (Monitor / Alert / Isolate) to make the demo readable
    rng = np.random.default_rng(args.seed)
    per_class = max(1, args.n // len(DECISIONS))
    chosen = []
    for d in DECISIONS:
        pool = np.where(decisions == d)[0]
        if len(pool):
            chosen.extend(rng.choice(pool, size=min(per_class, len(pool)), replace=False))
    chosen = list(rng.permutation(chosen))

    sim = ResponseSimulator()
    print(f"{'event':>6} | {'Agent 1':^14} | {'Agent 2':^14} | {'AGENT 3':^9} | conf | simulated response")
    print("-" * 100)
    for i in chosen:
        a1 = f"{agent.loc[i, 'agent1_prediction']:<6} {agent.loc[i, 'agent1_attack_probability']:.2f}"
        a2 = f"{agent.loc[i, 'agent2_prediction']:<6} {agent.loc[i, 'agent2_attack_probability']:.2f}"
        r = sim.handle(i, decisions[i], confidence[i])
        print(f"{i:>6} | {a1:^14} | {a2:^14} | {decisions[i]:^9} | {confidence[i]:.2f} | {r['message']}")
        if args.delay:
            time.sleep(args.delay)

    print("\nSummary:", sim.summary())


if __name__ == "__main__":
    main()
