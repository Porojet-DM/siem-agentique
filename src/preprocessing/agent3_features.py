"""
Feature and target construction for Agent 3 (Decision Tree).

Inputs
  - outputs/agent2_results.csv : outputs of Agent 1 + Agent 2 (82 332 rows, test-set order)
  - UNSW_NB15_testing-set.csv : same rows, same order -> flow context + ground truth

The decision target is NOT in the agents' files: it is derived from the UNSW-NB15
ground truth (label + attack_cat) with the response policy of src/agent3_config.py.
"""

import warnings

import numpy as np
import pandas as pd

from src.agent3_config import (
    AGENT_COLUMNS,
    CATEGORY_ALIASES,
    CONTEXT_NUMERIC,
    HIGH_SEVERITY,
    MEDIUM_SEVERITY,
)


def load_agent_results(path):
    """Read agent2_results.csv and check that it respects the Agent 2 contract."""
    df = pd.read_csv(path)

    missing = [c for c in AGENT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"{path} is not an Agent 2 output file, missing columns: {missing}"
        )

    # CSV round-trip can give bool or the strings "True"/"False": normalise.
    df["confirmed_attack"] = (
        df["confirmed_attack"].astype(str).str.strip().str.lower().isin(["true", "1"])
    )
    return df.reset_index(drop=True)


def normalize_category(attack_cat):
    cat = pd.Series(attack_cat).reset_index(drop=True)
    cat = cat.fillna("Normal").astype(str).str.strip()
    return cat.replace(CATEGORY_ALIASES)


def build_decision_target(label, attack_cat):
    """Monitor / Alert / Isolate from the ground truth (see agent3_config.py)."""
    label = np.asarray(label)
    cat = normalize_category(attack_cat)

    known = HIGH_SEVERITY | MEDIUM_SEVERITY | {"Normal"}
    unknown = sorted(set(cat[label == 1]) - known)
    if unknown:
        warnings.warn(
            f"Unknown attack categories treated as medium severity (Alert): {unknown}"
        )

    attack = label == 1
    target = np.full(len(cat), "Monitor", dtype=object)
    target[attack] = "Alert"
    target[attack & cat.isin(HIGH_SEVERITY).values] = "Isolate"
    return pd.Series(target, name="decision")


def build_agent_features(agent_df):
    """Features that only need the output of Agent 1 and Agent 2."""
    a1 = agent_df["agent1_attack_probability"].astype(float).reset_index(drop=True)
    a2 = agent_df["agent2_attack_probability"].astype(float).reset_index(drop=True)
    f1 = (agent_df["agent1_prediction"].reset_index(drop=True) == "Attack").astype(int)
    f2 = (agent_df["agent2_prediction"].reset_index(drop=True) == "Attack").astype(int)

    return pd.DataFrame({
        "a1_attack_prob": a1,
        "a2_attack_prob": a2,
        "a1_flag": f1,
        "a2_flag": f2,
        "confirmed_attack": agent_df["confirmed_attack"].astype(int).reset_index(drop=True),
        "agents_agree": (f1 == f2).astype(int),
        "prob_mean": (a1 + a2) / 2,
        "prob_gap": (a1 - a2).abs(),
    })


def build_context_features(test_df):
    """Flow-level context (volume, rate, TTL, connection counters, protocol)."""
    needed = CONTEXT_NUMERIC + ["proto", "service"]
    missing = [c for c in needed if c not in test_df.columns]
    if missing:
        raise ValueError(f"Test file is missing columns needed by Agent 3: {missing}")

    ctx = test_df[CONTEXT_NUMERIC].astype(float).reset_index(drop=True).copy()
    ctx = ctx.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    proto = test_df["proto"].astype(str).str.strip().str.lower().reset_index(drop=True)
    ctx["proto_tcp"] = (proto == "tcp").astype(int)
    ctx["proto_udp"] = (proto == "udp").astype(int)
    ctx["proto_other"] = 1 - ctx["proto_tcp"] - ctx["proto_udp"]

    service = test_df["service"].astype(str).str.strip().reset_index(drop=True)
    ctx["service_known"] = (~service.isin(["-", "", "nan"])).astype(int)
    return ctx


def build_features(agent_df, test_df=None, feature_set="full"):
    """
    feature_set = "agents" -> only the signals of Agent 1 and Agent 2
    feature_set = "full"   -> agents' signals + flow context (default)
    """
    feats = build_agent_features(agent_df)
    if feature_set == "agents":
        return feats
    if feature_set != "full":
        raise ValueError("feature_set must be 'agents' or 'full'")
    if test_df is None:
        raise ValueError("feature_set='full' needs the UNSW-NB15 test file for the flow context")
    if len(test_df) != len(agent_df):
        raise ValueError(
            f"agent results have {len(agent_df)} rows but the test file has "
            f"{len(test_df)}: they must be the same test set, in the same order."
        )
    return pd.concat([feats, build_context_features(test_df)], axis=1)
