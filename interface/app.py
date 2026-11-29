
from pathlib import Path
import json

import pandas as pd
import streamlit as st


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="SIEM Agentique",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_DIR / "outputs"

AGENT1_FILE = OUTPUTS_DIR / "agent1_results.csv"
AGENT2_FILE = OUTPUTS_DIR / "agent2_results.csv"
AGENT3_FILE = OUTPUTS_DIR / "agent3_results.csv"
SUMMARY_FILE = OUTPUTS_DIR / "agent3_simulation_summary.json"


# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_data():
    agent1 = pd.read_csv(AGENT1_FILE)
    agent2 = pd.read_csv(AGENT2_FILE)
    agent3 = pd.read_csv(AGENT3_FILE)

    with open(SUMMARY_FILE, "r", encoding="utf-8") as file:
        summary = json.load(file)

    return agent1, agent2, agent3, summary


# =====================================================
# CHECK FILES
# =====================================================

st.sidebar.title("🛡️ SIEM Agentique")
st.sidebar.caption("Intelligent Cyber Threat Detection")

required_files = [
    AGENT1_FILE,
    AGENT2_FILE,
    AGENT3_FILE,
    SUMMARY_FILE
]

missing_files = [file.name for file in required_files if not file.exists()]

if missing_files:
    st.error("Some required result files are missing:")
    for filename in missing_files:
        st.write(f"- {filename}")
    st.stop()

try:
    agent1, agent2, agent3, summary = load_data()
except Exception as error:
    st.error(f"Unable to load project results: {error}")
    st.stop()


# =====================================================
# VALIDATE DATA
# =====================================================

if not (len(agent1) == len(agent2) == len(agent3)):
    st.error("The three result files do not have the same number of events.")
    st.stop()

required_columns = {
    "agent1": {"prediction", "attack_probability"},
    "agent2": {
        "agent1_prediction",
        "agent2_prediction",
        "agent2_attack_probability",
        "confirmed_attack"
    },
    "agent3": {
        "event_id",
        "agent3_decision",
        "agent3_confidence",
        "agent3_action",
        "agent3_reason",
        "agent3_split"
    }
}

dataframes = {
    "agent1": agent1,
    "agent2": agent2,
    "agent3": agent3
}

for name, columns in required_columns.items():
    missing = columns - set(dataframes[name].columns)

    if missing:
        st.error(f"Missing columns in {name}_results.csv: {missing}")
        st.stop()


# Combine the three files while preserving their original row order.
events = pd.concat(
    [
        agent1.reset_index(drop=True),
        agent2.reset_index(drop=True),
        agent3.reset_index(drop=True)
    ],
    axis=1
)

events = events.loc[:, ~events.columns.duplicated()]


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def show_distribution(data, column, title):
    counts = (
        data[column]
        .value_counts()
        .rename_axis("Category")
        .to_frame("Events")
    )

    st.subheader(title)
    st.bar_chart(counts)


def count_true(series):
    return int(
        series.astype(str).str.lower().isin(["true", "1"]).sum()
    )


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Agent 1 - Fast Detection",
        "Agent 2 - Behavioral Analysis",
        "Agent 3 - Decision Agent",
        "Event Explorer"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Dataset: UNSW-NB15")
st.sidebar.caption(f"Total events: {len(events):,}")


# =====================================================
# PAGE 1: DASHBOARD
# =====================================================

if page == "Dashboard":

    st.title("🛡️ SIEM Agentique")
    st.subheader("Security Operations Dashboard")

    st.write(
        "An intelligent multi-agent system for network "
        "intrusion detection, behavioral analysis and "
        "simulated security response."
    )

    total_events = len(events)

    attacks_a1 = int((agent1["prediction"] == "Attack").sum())
    attacks_a2 = int((agent2["agent2_prediction"] == "Attack").sum())
    confirmed = count_true(agent2["confirmed_attack"])

    decisions = agent3["agent3_decision"].value_counts()

    monitor = int(decisions.get("Monitor", 0))
    alert = int(decisions.get("Alert", 0))
    isolate = int(decisions.get("Isolate", 0))

    st.markdown("### System Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Events", f"{total_events:,}")
    c2.metric("Agent 1 Attacks", f"{attacks_a1:,}")
    c3.metric("Agent 2 Attacks", f"{attacks_a2:,}")
    c4.metric("Confirmed Attacks", f"{confirmed:,}")

    st.divider()

    st.markdown("### Agent 3 Decisions")

    d1, d2, d3 = st.columns(3)

    d1.metric("Monitor", f"{monitor:,}")
    d2.metric("Alert", f"{alert:,}")
    d3.metric("Isolate", f"{isolate:,}")

    left, right = st.columns(2)

    with left:
        show_distribution(
            agent3,
            "agent3_decision",
            "Decision Distribution"
        )

    with right:
        show_distribution(
            agent3,
            "agent3_action",
            "Simulated Response Actions"
        )

    st.divider()

    st.markdown("### Simulation Summary")

    s1, s2, s3 = st.columns(3)

    s1.metric(
        "Simulated Hosts",
        summary.get("simulated_hosts", 0)
    )

    s2.metric(
        "Alerts Opened",
        f'{summary.get("alerts_opened", 0):,}'
    )

    s3.metric(
        "Unique Hosts Quarantined",
        summary.get("unique_hosts_quarantined", 0)
    )

    st.info(
        "Simulation only: hosts are fictional. "
        "No real device is isolated or modified."
    )


# =====================================================
# PAGE 2: AGENT 1
# =====================================================

elif page == "Agent 1 - Fast Detection":

    st.title("⚡ Agent 1 - Fast Detection")

    st.write(
        "Agent 1 uses Logistic Regression to perform "
        "the first-stage binary classification."
    )

    total = len(agent1)
    normal = int((agent1["prediction"] == "Normal").sum())
    attack = int((agent1["prediction"] == "Attack").sum())

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Events", f"{total:,}")
    c2.metric("Normal", f"{normal:,}")
    c3.metric("Attack", f"{attack:,}")

    show_distribution(
        agent1,
        "prediction",
        "Agent 1 Prediction Distribution"
    )

    st.subheader("Attack Probability")

    st.line_chart(
        agent1["attack_probability"].head(100).reset_index(drop=True)
    )

    st.caption("Attack probability for the first 100 events.")

    st.subheader("Sample Results")

    st.dataframe(
        agent1.head(100),
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# PAGE 3: AGENT 2
# =====================================================

elif page == "Agent 2 - Behavioral Analysis":

    st.title("🧠 Agent 2 - Behavioral Analysis")

    st.write(
        "Agent 2 uses a GRU neural network with a sliding "
        "window of 10 consecutive network events."
    )

    total = len(agent2)
    normal = int((agent2["agent2_prediction"] == "Normal").sum())
    attack = int((agent2["agent2_prediction"] == "Attack").sum())
    confirmed = count_true(agent2["confirmed_attack"])

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Events", f"{total:,}")
    c2.metric("Normal", f"{normal:,}")
    c3.metric("Attack", f"{attack:,}")
    c4.metric("Confirmed Attacks", f"{confirmed:,}")

    show_distribution(
        agent2,
        "agent2_prediction",
        "Agent 2 Prediction Distribution"
    )

    st.subheader("GRU Attack Probability")

    st.line_chart(
        agent2["agent2_attack_probability"].head(100).reset_index(drop=True)
    )

    st.subheader("Agent 1 vs Agent 2")

    comparison = pd.DataFrame({
        "Agent 1": agent2["agent1_prediction"].value_counts(),
        "Agent 2": agent2["agent2_prediction"].value_counts()
    }).fillna(0)

    st.bar_chart(comparison)

    st.subheader("Sample Results")

    st.dataframe(
        agent2.head(100),
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# PAGE 4: AGENT 3
# =====================================================

elif page == "Agent 3 - Decision Agent":

    st.title("🌳 Agent 3 - Decision Agent")

    st.write(
        "Agent 3 uses a Decision Tree to select a response "
        "according to security signals and contextual "
        "network features."
    )

    decisions = agent3["agent3_decision"].value_counts()

    monitor = int(decisions.get("Monitor", 0))
    alert = int(decisions.get("Alert", 0))
    isolate = int(decisions.get("Isolate", 0))

    c1, c2, c3 = st.columns(3)

    c1.metric("Monitor", f"{monitor:,}")
    c2.metric("Alert", f"{alert:,}")
    c3.metric("Isolate", f"{isolate:,}")

    show_distribution(
        agent3,
        "agent3_decision",
        "Final Decision Distribution"
    )

    st.subheader("Decision Confidence")

    st.line_chart(
        agent3["agent3_confidence"].head(100).reset_index(drop=True)
    )

    st.subheader("Decision Probabilities")

    probability_columns = [
        "agent3_prob_monitor",
        "agent3_prob_alert",
        "agent3_prob_isolate"
    ]

    probability_columns = [
        col for col in probability_columns
        if col in agent3.columns
    ]

    if probability_columns:
        st.line_chart(
            agent3[probability_columns].head(100).reset_index(drop=True)
        )

    st.subheader("Decision Explanation")

    decision_filter = st.selectbox(
        "Select a decision",
        ["All", "Monitor", "Alert", "Isolate"]
    )

    filtered = agent3.copy()

    if decision_filter != "All":
        filtered = filtered[
            filtered["agent3_decision"] == decision_filter
        ]

    st.dataframe(
        filtered[
            [
                "event_id",
                "agent3_decision",
                "agent3_confidence",
                "agent3_action",
                "agent3_reason"
            ]
        ].head(200),
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# PAGE 5: EVENT EXPLORER
# =====================================================

elif page == "Event Explorer":

    st.title("🔎 Event Explorer")

    st.write(
        "Search, filter and inspect individual network events "
        "and their corresponding agent decisions."
    )

    total = len(events)

    col1, col2, col3 = st.columns(3)

    with col1:
        decision_filter = st.selectbox(
            "Final Decision",
            ["All", "Monitor", "Alert", "Isolate"]
        )

    with col2:
        split_filter = st.selectbox(
            "Evaluation Split",
            ["All", "train", "holdout"]
        )

    with col3:
        confirmed_filter = st.selectbox(
            "Confirmed Attack",
            ["All", "Yes", "No"]
        )

    filtered = events.copy()

    if decision_filter != "All":
        filtered = filtered[
            filtered["agent3_decision"] == decision_filter
        ]

    if split_filter != "All":
        filtered = filtered[
            filtered["agent3_split"] == split_filter
        ]

    if confirmed_filter != "All":
        expected = confirmed_filter == "Yes"
        actual = filtered["confirmed_attack"].astype(str).str.lower().isin(
            ["true", "1"]
        )
        filtered = filtered[actual == expected]

    search_reason = st.text_input(
        "Search in decision explanation",
        placeholder="Example: proto_udp or dbytes"
    )

    if search_reason:
        filtered = filtered[
            filtered["agent3_reason"].astype(str).str.contains(
                search_reason,
                case=False,
                na=False
            )
        ]

    st.divider()

    st.write(f"Showing {len(filtered):,} events out of {total:,}.")

    display_columns = [
        "event_id",
        "prediction",
        "agent2_prediction",
        "confirmed_attack",
        "agent3_decision",
        "agent3_confidence",
        "agent3_action",
        "agent3_split",
        "agent3_reason"
    ]

    display_columns = [
        col for col in display_columns
        if col in filtered.columns
    ]

    st.dataframe(
        filtered[display_columns].head(500),
        use_container_width=True,
        hide_index=True
    )

    csv_data = filtered[display_columns].to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download filtered events (CSV)",
        data=csv_data,
        file_name="siem_filtered_events.csv",
        mime="text/csv"
    )

    if not filtered.empty:

        st.subheader("Inspect an Event")

        event_ids = filtered["event_id"].tolist()

        selected_id = st.selectbox(
            "Choose Event ID",
            event_ids
        )

        selected = filtered[
            filtered["event_id"] == selected_id
        ].iloc[0]

        st.markdown(f"### Event #{selected_id}")

        a, b, c = st.columns(3)

        a.metric("Agent 1", selected["prediction"])
        b.metric("Agent 2", selected["agent2_prediction"])
        c.metric("Agent 3", selected["agent3_decision"])

        st.markdown("**Agent 3 explanation:**")
        st.info(str(selected["agent3_reason"]))

        st.write(
            "**Simulated action:**",
            selected["agent3_action"]
        )


# =====================================================
# FOOTER
# =====================================================

st.sidebar.divider()
st.sidebar.caption("SIEM Agentique | Academic Project")
st.sidebar.caption("UNSW-NB15 | Multi-Agent Architecture")
