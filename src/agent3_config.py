"""
Agent 3 - Decision Agent: shared constants.

Agent 3 is the last link of the chain:

    Flux reseau -> Agent 1 (flux isole) -> Agent 2 (sequence de 10 flux) -> Agent 3 (decision)

It reads `outputs/agent2_results.csv` (which already contains the outputs of
Agent 1 AND Agent 2) and decides what to do: Monitor, Alert or Isolate.
"""

# Order matters: it is the column order of the probabilities returned by the model.
DECISIONS = ["Monitor", "Alert", "Isolate"]

# Simulated response attached to each decision.
ACTIONS = {
    "Monitor": "continue_monitoring",
    "Alert": "notify_soc",
    "Isolate": "isolate_host",
}

# --------------------------------------------------------------------------
# Response policy (used to build the training target from UNSW-NB15 labels).
#   - normal traffic                    -> Monitor  (nothing to do, keep watching)
#   - attack of medium severity         -> Alert    (notify the SOC analyst)
#   - attack of high severity           -> Isolate  (cut the host off the network)
# This mapping is a project decision: edit it here, nothing else to change.
# --------------------------------------------------------------------------
HIGH_SEVERITY = {"Exploits", "DoS", "Backdoor", "Shellcode", "Worms"}
MEDIUM_SEVERITY = {"Generic", "Fuzzers", "Reconnaissance", "Analysis"}
CATEGORY_ALIASES = {"Backdoors": "Backdoor"}   # spelling used in some UNSW-NB15 files

# Columns written by Agent 2 in outputs/agent2_results.csv (the contract between agents).
AGENT_COLUMNS = [
    "agent1_prediction",
    "agent1_attack_probability",
    "agent2_prediction",
    "agent2_attack_probability",
    "confirmed_attack",
]

# Flow-level context taken from the UNSW-NB15 test file (same row order as the agents' output).
CONTEXT_NUMERIC = [
    "dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sttl", "dttl",
    "sload", "dload", "sinpkt", "dinpkt",
    "ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm",
    "ct_state_ttl", "is_sm_ips_ports",
]

# Cost of a wrong decision, COST[true_decision][predicted_decision] (pedagogical assumption).
# Isolating a healthy host is expensive (outage); missing a critical attack is worse.
COST = {
    "Monitor": {"Monitor": 0, "Alert": 1, "Isolate": 5},
    "Alert":   {"Monitor": 5, "Alert": 0, "Isolate": 2},
    "Isolate": {"Monitor": 10, "Alert": 3, "Isolate": 0},
}
