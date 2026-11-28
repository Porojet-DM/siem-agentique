"""
SYNTHETIC data generator, for smoke tests ONLY (no real UNSW-NB15 here).

It writes a fake "testing-set" CSV and a fake agent2_results.csv with the same
columns and the same row order as the real files, so the code of Agent 3 can be
checked without the 30 MB dataset. Never quote results obtained on these files.
"""

import numpy as np
import pandas as pd

CATS = ["Normal", "Generic", "Exploits", "Fuzzers", "DoS",
        "Reconnaissance", "Analysis", "Backdoor", "Shellcode", "Worms"]
PROBS = [0.45, 0.20, 0.12, 0.07, 0.05, 0.04, 0.03, 0.02, 0.015, 0.005]


def make_fake_data(test_path, agent2_path, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    cat = rng.choice(CATS, n, p=PROBS)
    label = (cat != "Normal").astype(int)
    high = np.isin(cat, ["Exploits", "DoS", "Backdoor", "Shellcode", "Worms"])

    test = pd.DataFrame({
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
    test.to_csv(test_path, index=False)

    # Agent 1: noisy, high recall / many false alarms. Agent 2: sharper.
    a1 = np.clip(rng.normal(0.25 + 0.55 * label, 0.30, n), 0, 1)
    a2 = np.clip(rng.normal(0.05 + 0.90 * label, 0.15, n), 0, 1)
    a1_flag, a2_flag = a1 >= 0.5, a2 >= 0.5
    pd.DataFrame({
        "agent1_prediction": np.where(a1_flag, "Attack", "Normal"),
        "agent1_attack_probability": a1,
        "agent2_prediction": np.where(a2_flag, "Attack", "Normal"),
        "agent2_attack_probability": a2,
        "confirmed_attack": a1_flag & a2_flag,
    }).to_csv(agent2_path, index=False)
    return test
