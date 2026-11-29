"""
SYNTHETIC data generator, for smoke tests ONLY (no real UNSW-NB15 here).

It writes fake UNSW-NB15 CSVs and fake Agent 1 / Agent 2 hand-off files with
the same columns and the same row order as the real files, so the corrected
Agent 3 (OOF train -> independent test) can be checked without the 30 MB
dataset. Never quote results obtained on these files.
"""

import numpy as np
import pandas as pd

CATS = ["Normal", "Generic", "Exploits", "Fuzzers", "DoS",
        "Reconnaissance", "Analysis", "Backdoor", "Shellcode", "Worms"]
PROBS = [0.45, 0.20, 0.12, 0.07, 0.05, 0.04, 0.03, 0.02, 0.015, 0.005]


def _make_frame(rng, n):
    cat = rng.choice(CATS, n, p=PROBS)
    label = (cat != "Normal").astype(int)
    high = np.isin(cat, ["Exploits", "DoS", "Backdoor", "Shellcode", "Worms"])
    return pd.DataFrame({
        "id": np.arange(1, n + 1),
        "dur": rng.exponential(1.0, n) * (1 + 2 * high),
        "proto": rng.choice(["tcp", "udp", "icmp", "ospf"], n, p=[0.55, 0.35, 0.05, 0.05]),
        "service": rng.choice(["-", "http", "dns", "ftp"], n),
        "state": rng.choice(["FIN", "CON", "INT"], n),
        "spkts": rng.poisson(10 + 20 * high), "dpkts": rng.poisson(8),
        "sbytes": rng.lognormal(7 + 1.5 * high, 1, n).astype(int),
        "dbytes": rng.lognormal(6, 1, n).astype(int),
        "rate": rng.lognormal(6 + label, 1, n),
        "sttl": np.where(label == 1, rng.choice([31, 254], n), rng.choice([62, 254], n)),
        "dttl": rng.choice([29, 252, 0], n),
        "sload": rng.lognormal(10, 2, n), "dload": rng.lognormal(9, 2, n),
        "sinpkt": rng.exponential(5, n), "dinpkt": rng.exponential(5, n),
        "ct_srv_src": rng.poisson(3 + 8 * high), "ct_srv_dst": rng.poisson(3 + 8 * high),
        "ct_dst_ltm": rng.poisson(2 + 5 * label), "ct_src_ltm": rng.poisson(2 + 5 * label),
        "ct_state_ttl": rng.choice([0, 1, 2, 6], n),
        "is_sm_ips_ports": rng.choice([0, 1], n, p=[0.98, 0.02]),
        "attack_cat": cat,
        "label": label,
    })


def _make_agent_handoff(rng, frame, n):
    """Agent 1 noisy/high recall; Agent 2 sharper; Agent 3 learns the policy."""
    label = frame["label"].to_numpy()
    a1 = np.clip(rng.normal(0.25 + 0.55 * label, 0.30, n), 0, 1)
    a2 = np.clip(rng.normal(0.05 + 0.90 * label, 0.15, n), 0, 1)
    a1_flag, a2_flag = a1 >= 0.5, a2 >= 0.5
    agent1 = pd.DataFrame({
        "event_id": np.arange(n),
        "prediction": np.where(a1_flag, "Attack", "Normal"),
        "attack_probability": a1,
        "agent": "Agent 1",
    })
    agent2 = pd.DataFrame({
        "event_id": np.arange(n),
        "agent1_prediction": np.where(a1_flag, "Attack", "Normal"),
        "agent1_attack_probability": a1,
        "agent2_prediction": np.where(a2_flag, "Attack", "Normal"),
        "agent2_attack_probability": a2,
        "confirmed_attack": a1_flag & a2_flag,
    })
    return agent1, agent2


def make_fake_data(test_path, agent2_path, n=4000, seed=0, train_path=None,
                   agent1_path=None, agent1_oof_path=None, agent2_oof_path=None):
    rng = np.random.default_rng(seed)

    # Test set + hand-off files (evaluation only).
    test = _make_frame(rng, n)
    test.to_csv(test_path, index=False)
    a1, a2 = _make_agent_handoff(rng, test, n)
    a2.to_csv(agent2_path, index=False)
    if agent1_path:
        a1.to_csv(agent1_path, index=False)

    # Train set + OUT-OF-FOLD hand-off files (Agent 3 training).
    if train_path:
        train = _make_frame(rng, n)
        train.to_csv(train_path, index=False)
        a1_oof, a2_oof = _make_agent_handoff(rng, train, n)
        if agent1_oof_path:
            a1_oof.to_csv(agent1_oof_path, index=False)
        if agent2_oof_path:
            a2_oof.to_csv(agent2_oof_path, index=False)
        return test, train
    return test