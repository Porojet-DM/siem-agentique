"""Génère docs/dashboard.html : interface SOC statique, 5 pages, Plotly embarqué."""

import html
import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from src.dashboard_data import ROOT, build

DATA = build()
OUT = ROOT / "docs" / "dashboard.html"

# Palette volontairement proche d'un dashboard admin sombre type shadcn :
# fond quasi noir, cartes #121214, bordures blanches à 10 %, accents sobres.
LAYOUT = dict(
    paper_bgcolor="#121214",
    plot_bgcolor="#121214",
    font=dict(color="#a1a1aa", family="Inter, Segoe UI, Arial, sans-serif", size=12),
    margin=dict(l=38, r=14, t=10, b=38),
    legend=dict(orientation="h", y=1.12, x=0, bgcolor="rgba(0,0,0,0)",
                font=dict(color="#a1a1aa", size=11)),
    hoverlabel=dict(bgcolor="#18181b", bordercolor="#3f3f46", font_size=12),
    bargap=0.38,
)

ICONS = {
    "grid": '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
    "list": '<path d="M8 6h13M8 12h13M8 18h13"/><path d="M3 6h.01M3 12h.01M3 18h.01"/>',
    "shield": '<path d="M12 3l7 3v5c0 4.5-3 8-7 10-4-2-7-5.5-7-10V6l7-3z"/>',
    "activity": '<path d="M3 12h4l2-7 4 14 2-7h6"/>',
    "layers": '<path d="M12 3l9 5-9 5-9-5 9-5z"/><path d="M3 13l9 5 9-5"/>',
    "pie": '<path d="M21 12a9 9 0 1 1-9-9v9h9z"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M7 15l4-4 3 3 5-6"/>',
    "database": '<ellipse cx="12" cy="5" rx="7" ry="3"/><path d="M5 5v6c0 1.7 3.1 3 7 3s7-1.3 7-3V5"/><path d="M5 11v6c0 1.7 3.1 3 7 3s7-1.3 7-3v-6"/>',
    "alert": '<path d="M12 3l9 16H3L12 3z"/><path d="M12 9v4"/><path d="M12 16h.01"/>',
    "check": '<path d="M20 6L9 17l-5-5"/>',
}


def icon(name, size=16):
    body = ICONS.get(name, ICONS["chart"])
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.7" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true">{body}</svg>'
    )


def esc(value):
    """Échappe une valeur et remplace les tirets cadratins décoratifs."""
    if value is None:
        return ""
    return html.escape(str(value).replace(" — ", " · "), quote=True)


def num(value, digits=2, thousands=False):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "Oui" if value else "Non"
    if isinstance(value, (int, float)):
        if thousands or float(value).is_integer():
            return f"{int(value):,}".replace(",", " ")
        return f"{value:.{digits}f}".replace(".", ",")
    return str(value)


def fmt(value, percent=False, digits=2, thousands=False):
    if value is None:
        return ""
    if percent:
        return f"{float(value) * 100:.{digits}f}".replace(".", ",") + " %"
    return num(value, digits=digits, thousands=thousands)


def plot(figure, div_id, layout_override=None):
    figure.update_xaxes(gridcolor="#27272a", zerolinecolor="#27272a",
                        linecolor="#27272a", tickfont=dict(color="#71717a"))
    figure.update_yaxes(gridcolor="#27272a", zerolinecolor="#27272a",
                        linecolor="#27272a", tickfont=dict(color="#71717a"))
    figure.update_layout(**LAYOUT)
    if layout_override:
        figure.update_layout(**layout_override)
    return figure.to_html(
        full_html=False, include_plotlyjs=False, div_id=div_id,
        config={"displayModeBar": False, "responsive": True},
    )


def card(title, body, tag=None, klass="", icon_name="chart"):
    tag_html = f'<span class="card-tag">{esc(tag)}</span>' if tag else ""
    return (
        '<section class="card ' + klass + '">'
        '<div class="card-head"><div class="card-title">'
        '<span class="icon-box">' + icon(icon_name) + '</span>'
        '<h3>' + esc(title) + '</h3></div>' + tag_html + '</div>'
        + body + '</section>'
    )


def stats_card(stats_html, columns=2):
    return (
        '<section class="card stats-card"><div class="stats-grid cols-'
        + str(columns) + '">' + stats_html + '</div></section>'
    )


def section_head(title, subtitle, tag=None):
    tag_html = f'<span class="page-tag">{esc(tag)}</span>' if tag else ""
    return (
        '<div class="page-head"><div><h2>' + esc(title) + '</h2>'
        '<p>' + esc(subtitle) + '</p></div>' + tag_html + '</div>'
    )


def metric_table(metrics):
    if not metrics:
        return ""
    rows = []
    for key, label in [("accuracy", "Exactitude"), ("precision", "Précision"),
                       ("recall", "Rappel"), ("f1", "F1-score"),
                       ("f1_macro", "F1 macro"), ("precision_macro", "Précision macro"),
                       ("recall_macro", "Rappel macro")]:
        if metrics.get(key) is not None:
            rows.append(
                f"<tr><td>{label}</td><td class='mono right'>{fmt(metrics[key], percent=True)}</td></tr>"
            )
    return "<table class='mini'><tbody>" + "".join(rows) + "</tbody></table>" if rows else ""


def stat_card(label, value, detail, tag=None, icon_name="activity", compact=False):
    if value is None or value == "":
        return ""
    tag_html = f'<span class="stat-tag">{esc(tag)}</span>' if tag else ""
    klass = "stat compact" if compact else "stat"
    return (
        '<div class="' + klass + '">'
        '<div class="stat-head"><span class="stat-label">'
        + icon(icon_name, 14) + '<span>' + esc(label) + '</span></span>'
        + tag_html + '</div>'
        '<div class="stat-value">' + esc(value) + '</div>'
        '<div class="stat-detail">' + esc(detail) + '</div>'
        '</div>'
    )


# ---------------------------------------------------------------- données ---
overview = DATA["overview"]
agents = DATA["agents"]
decisions = DATA["decisions"]
pipeline = DATA["pipeline"]
sim = decisions["simulation"]

oof_step = next((s for s in pipeline["steps"] if s["name"].startswith("OOF")), {})
oof_metrics = oof_step.get("metrics") or {}
a1, a2, a3 = agents["agent1"], agents["agent2"], agents["agent3"]
critical = a3.get("critical_errors") or {}

# ---------------------------------------------------------------- figures ---
figures = {}

traffic = overview["traffic"]
fig_traffic = go.Figure(go.Pie(
    labels=["Normal", "Attaque"],
    values=[traffic.get("0", 0), traffic.get("1", 0)],
    hole=0.62, marker=dict(colors=["#22c55e", "#ef4444"]),
    textinfo="percent", hoverinfo="label+value+percent",
    textfont=dict(size=13, color="#fafafa"), sort=False,
))
figures["fig-traffic"] = plot(fig_traffic, "fig-traffic")

fig_decisions = go.Figure(go.Pie(
    labels=["Monitor", "Alert", "Isolate"],
    values=[decisions["counts"].get(k, 0) for k in ("Monitor", "Alert", "Isolate")],
    hole=0.62, marker=dict(colors=["#22c55e", "#f59e0b", "#ef4444"]),
    textinfo="percent", hoverinfo="label+value+percent",
    textfont=dict(size=13, color="#fafafa"), sort=False,
))
figures["fig-decisions"] = plot(fig_decisions, "fig-decisions")

comp = overview["comparison"]
short_names = ["Agent 1 · LR", "Agent 1 · NB", "Agent 2 · GRU", "Pipeline", "Agent 3 · binaire"]
fig_comp = go.Figure()
for key, label, color in [("accuracy", "Exactitude", "#fafafa"),
                          ("precision", "Précision", "#a1a1aa"),
                          ("recall", "Rappel", "#71717a"),
                          ("f1", "F1", "#52525b")]:
    fig_comp.add_trace(go.Bar(
        name=label,
        x=short_names[:len(comp)],
        y=[c.get(key) for c in comp], marker_color=color,
    ))
fig_comp.update_layout(barmode="group", height=320)
figures["fig-comparison"] = plot(fig_comp, "fig-comparison")
figures["fig-comparison-p3"] = plot(fig_comp, "fig-comparison-p3")

top_cats = sorted(overview["categories"].items(), key=lambda kv: kv[1], reverse=True)[:10]
fig_cats = go.Figure(go.Bar(
    x=[v for _, v in reversed(top_cats)], y=[k for k, _ in reversed(top_cats)],
    orientation="h", marker_color="#a1a1aa", width=0.55,
))
fig_cats.update_layout(height=320)
figures["fig-categories"] = plot(fig_cats, "fig-categories")


def confusion_html(prefix):
    blocks = []
    index = 0
    for name, matrix in overview["confusion"].items():
        if not matrix:
            continue
        index += 1
        labels = ["Monitor", "Alert", "Isolate"] if len(matrix) == 3 else ["Normal", "Attaque"]
        fig = go.Figure(go.Heatmap(
            z=matrix, x=labels, y=labels,
            colorscale=[[0, "#121214"], [0.55, "#3f3f46"], [1, "#d4d4d8"]],
            text=matrix, texttemplate="%{text}",
            textfont=dict(size=13, color="#fafafa"),
            showscale=False, hoverinfo="x+y+z",
        ))
        fig.update_layout(
            title=dict(
                text=name.replace(" — ", " · "),
                font=dict(size=13, color="#fafafa"),
                x=0.5, xanchor="center", y=0.98,
            ),
            xaxis=dict(
                side="top",
                title=dict(text="Prédit", font=dict(size=11, color="#71717a")),
                tickfont=dict(size=11, color="#a1a1aa"),
                automargin=True,
            ),
            yaxis=dict(
                title=dict(text="Réel", font=dict(size=11, color="#71717a")),
                tickfont=dict(size=11, color="#a1a1aa"),
                automargin=True,
            ),
            height=300,
        )
        div_id = f"fig-{prefix}-cm-{index}"
        figures[div_id] = plot(
            fig, div_id,
            layout_override={"margin": dict(t=66, b=28, l=64, r=18)},
        )
        blocks.append(f'<div class="chart">{figures[div_id]}</div>')
    return '<div class="cm-grid">' + "".join(blocks) + '</div>' if blocks else ""


confusion_p1 = confusion_html("p1")
confusion_p3 = confusion_html("p3")

abl = a2["ablations"]
ab_names, ab_acc, ab_f1 = [], [], []
for key, label in [("original_order", "GRU · ordre d'origine"),
                   ("window_1", "GRU · fenêtre 1"),
                   ("shuffled", "GRU · test mélangé"),
                   ("random_forest", "Random Forest")]:
    block = abl.get(key)
    if isinstance(block, dict) and block.get("accuracy") is not None:
        ab_names.append(label)
        ab_acc.append(block.get("accuracy"))
        ab_f1.append(block.get("f1"))
fig_abl = go.Figure()
fig_abl.add_trace(go.Bar(name="Exactitude", x=ab_names, y=ab_acc, marker_color="#fafafa"))
fig_abl.add_trace(go.Bar(name="F1", x=ab_names, y=ab_f1, marker_color="#71717a"))
fig_abl.update_layout(barmode="group", height=300)
figures["fig-ablations"] = plot(fig_abl, "fig-ablations")

sev = decisions["severity_derived"]
fig_sev = go.Figure(go.Bar(
    x=["Faible", "Moyen", "Critique"],
    y=[sev.get("Faible — Monitor", 0), sev.get("Moyen — Alert", 0),
       sev.get("Critique — Isolate", 0)],
    marker_color=["#22c55e", "#f59e0b", "#ef4444"], width=0.45,
    customdata=["Monitor", "Alert", "Isolate"],
    text=[fmt(sev.get("Faible — Monitor", 0), thousands=True),
          fmt(sev.get("Moyen — Alert", 0), thousands=True),
          fmt(sev.get("Critique — Isolate", 0), thousands=True)],
    textposition="outside", textfont=dict(color="#a1a1aa", size=11),
    hovertemplate="%{customdata}<br>%{y:,} événements<extra></extra>",
))
fig_sev.update_layout(height=300, margin=dict(l=38, r=18, t=28, b=38))
figures["fig-severity"] = plot(fig_sev, "fig-severity")

cbd = decisions["category_by_decision"]
if cbd:
    fig_cbd = go.Figure()
    for decision, color in [("Monitor", "#22c55e"), ("Alert", "#f59e0b"),
                            ("Isolate", "#ef4444")]:
        fig_cbd.add_trace(go.Bar(
            name=decision, x=list(cbd.keys()),
            y=[v.get(decision, 0) for v in cbd.values()], marker_color=color,
        ))
    fig_cbd.update_layout(barmode="stack", height=340)
    fig_cbd.update_xaxes(tickangle=-28)
    figures["fig-category-decision"] = plot(fig_cbd, "fig-category-decision")

sim_actions = {k: v for k, v in sim.get("actions", {}).items()}
if sim_actions:
    action_labels = {
        "continue_monitoring": "Surveillance",
        "notify_soc": "Alerte SOC",
        "isolate_host": "Isolation",
        "already_isolated": "Déjà isolé",
    }
    action_keys = list(sim_actions.keys())
    fig_actions = go.Figure(go.Bar(
        x=[sim_actions[k] for k in action_keys],
        y=[action_labels.get(k, k.replace("_", " ").capitalize()) for k in action_keys],
        orientation="h", marker_color="#a1a1aa",
        text=[fmt(sim_actions[k], thousands=True) for k in action_keys],
        textposition="outside", textfont=dict(color="#a1a1aa", size=11),
        hovertemplate="%{y}<br>%{x:,} événements<extra></extra>",
    ))
    max_action = max(sim_actions.values()) if sim_actions else 0
    fig_actions.update_layout(
        height=300, margin=dict(l=105, r=45, t=12, b=32),
        xaxis=dict(range=[0, max_action * 1.18], tickformat=",", automargin=False),
    )
    figures["fig-actions"] = plot(fig_actions, "fig-actions")

# ----------------------------------------------------------- composants ----
kpis = overview["kpis"]
kpi_tags = {
    "Événements analysés": "TEST SET",
    "Attaques détectées": "DÉCISION",
    "Événements normaux": "LABEL 0",
    "Taux de détection": "RAPPEL",
    "Alertes générées": "SIMULÉ",
    "Décisions Isolate": "SIMULÉ",
}
kpi_icons = {
    "Événements analysés": "database",
    "Attaques détectées": "alert",
    "Événements normaux": "check",
    "Taux de détection": "activity",
    "Alertes générées": "shield",
    "Décisions Isolate": "shield",
}
primary_kpis = "".join(
    stat_card(k["label"], fmt(k["value"], percent=k.get("format") == "percent",
                              thousands=True),
              k["detail"], kpi_tags.get(k["label"]), kpi_icons.get(k["label"], "activity"))
    for k in kpis[:4]
)
secondary_kpis = "".join(
    stat_card(k["label"], fmt(k["value"], percent=k.get("format") == "percent",
                              thousands=True),
              k["detail"], kpi_tags.get(k["label"]), kpi_icons.get(k["label"], "activity"))
    for k in kpis[4:]
)

mini_stats = "".join([
    stat_card("OOF Agent 1", fmt(oof_metrics.get("agent1_oof_accuracy"), percent=True),
              "5 plis stratifiés · train", "TRAIN", "activity", True),
    stat_card("OOF Agent 2", fmt(oof_metrics.get("agent2_oof_accuracy"), percent=True),
              "5 plis stratifiés · train", "TRAIN", "activity", True),
    stat_card("Coût moyen", fmt(a3.get("cost")), "pondération des décisions", "AGENT 3",
              "chart", True),
    stat_card("Fausse isolation", fmt(critical.get("false_isolation_rate"), percent=True),
              "sur événements normaux", "ERREUR CRITIQUE", "alert", True),
])

summary_rows = [
    ("Dataset", overview["pipeline_summary"]["dataset"]),
    ("Événements", fmt(overview["pipeline_summary"]["events"], thousands=True)),
    ("Chaîne d'agents", " · ".join(overview["pipeline_summary"]["agents"])),
    ("Résultats", ", ".join(overview["pipeline_summary"]["result_files"])),
]
summary_html = (
    "<table class='mini wide-table'>" + "".join(
        f"<tr><td>{esc(k)}</td><td class='mono'>{esc(v)}</td></tr>"
        for k, v in summary_rows
    ) + "</table>"
)

rules_html = "<pre class='rules'>" + esc("\n".join(a3.get("rules", [])[:26])) + "</pre>"

order = a2.get("order_check") or {}
quality = a2.get("data_quality") or {}
limit_items = [
    "Lignes consécutives de même label : "
    + fmt(order.get("test_same_label_rate"), percent=True)
    + " (référence aléatoire : " + fmt(order.get("test_random_baseline"), percent=True) + ").",
    "Lignes dupliquées · train : " + fmt(quality.get("duplicates_in_train"), thousands=True)
    + " · test : " + fmt(quality.get("duplicates_in_test"), thousands=True)
    + " · partagées : " + fmt(quality.get("identical_rows_shared_train_test"), thousands=True) + ".",
    "UNSW-NB15 ne fournit ni horodatage ni adresse IP : les séquences sont des lignes consécutives.",
]
limits_html = "<ul class='limits'>" + "".join(f"<li>{esc(x)}</li>" for x in limit_items) + "</ul>"

# Pipeline : seules les durées réellement enregistrées sont affichées.
step_blocks = []
for i, step in enumerate(pipeline["steps"], 1):
    m = step.get("metrics") or {}
    bits = []
    for key in ("accuracy", "f1", "f1_macro", "agent1_oof_accuracy", "agent2_oof_accuracy", "cost"):
        if m.get(key) is not None:
            bits.append(key.replace("_", " ") + " = "
                        + fmt(m[key], percent=("accuracy" in key or "f1" in key)))
    if m.get("decisions"):
        bits.append("décisions : " + ", ".join(f"{k} {fmt(v, thousands=True)}"
                                               for k, v in m["decisions"].items()))
    meta = []
    if step.get("events") is not None:
        meta.append("<span>Événements <b>" + fmt(step["events"], thousands=True) + "</b></span>")
    if step.get("duration") is not None:
        duration_text = num(step["duration"], digits=2).replace(".", ",") + " s"
        label = step.get("duration_label") or "durée enregistrée"
        meta.append("<span>Durée <b>" + duration_text + "</b> · " + esc(label) + "</span>")
    outputs = ", ".join(step.get("outputs", [])[:3])
    if outputs:
        meta.append("<span>Sorties " + esc(outputs) + "</span>")
    if bits:
        meta.append("<span>Métriques " + esc(" · ".join(bits)) + "</span>")
    step_blocks.append(
        '<div class="step"><div class="step-num">' + f"{i:02d}" + '</div>'
        '<div class="step-body"><div class="step-title">' + esc(step["name"]) + '</div>'
        '<div class="step-role">' + esc(step.get("role")) + '</div>'
        '<div class="step-meta">' + "".join(f"<span>{x}</span>" for x in meta) + '</div>'
        '</div></div>'
    )
flow_html = '<div class="flow">' + '<div class="flow-arrow">↓</div>'.join(step_blocks) + '</div>'

artifact_rows = []
for artifact in pipeline["artifacts"]:
    if artifact["status"] != "ok":
        continue
    size = num(artifact["bytes"] / 1024, digits=1) + " Ko" if artifact["bytes"] else ""
    artifact_rows.append(
        f'<tr><td class="mono">{esc(artifact["path"])}</td>'
        f'<td>{esc(artifact["type"])}</td><td class="mono right">{esc(size)}</td></tr>'
    )
artifacts_html = (
    "<table class='data'><thead><tr><th>Fichier</th><th>Type</th><th>Taille</th>"
    "</tr></thead><tbody>" + "".join(artifact_rows) + "</tbody></table>"
)

explanations_html = "".join(
    '<div class="decision-card ' + item["color"] + '">'
    '<div class="decision-name">' + esc(item["decision"]) + '</div>'
    '<div class="decision-text">' + esc(item["text"]) + '</div></div>'
    for item in decisions["explanations"]
)

# ----------------------------------------------------------------- pages ---
page1 = (
    section_head("Vue d'ensemble", "Synthèse de l'exécution du système multi-agents.",
                 "JEU DE TEST")
    + stats_card(primary_kpis, 2)
    + (stats_card(secondary_kpis, 2) if secondary_kpis else "")
    + '<div class="grid main">'
    + card("Performance des agents", figures["fig-comparison"], "VUE BINAIRE", "chart-card",
           "activity")
    + card("Répartition du trafic", figures["fig-traffic"], "LABEL RÉEL", "chart-card", "pie")
    + '</div>'
    + '<div class="grid equal">'
    + card("Décisions de sécurité", figures["fig-decisions"], "AGENT 3", "chart-card", "shield")
    + card("Catégories d'attaques", figures["fig-categories"], "TOP 10", "chart-card", "chart")
    + '</div>'
    + '<div class="mini-grid">' + mini_stats + '</div>'
    + card("Matrices de confusion", confusion_p1,
           "LIGNES = RÉEL · COLONNES = PRÉDIT", "", "grid")
    + card("Résumé du pipeline", summary_html, "ARTEFACTS", "", "layers")
)

page2 = (
    section_head("Analyse des événements", "Exploration des événements de l'exécution.",
                 fmt(overview["pipeline_summary"]["events"], thousands=True) + " ÉVÉNEMENTS")
    + '<div class="notice">Les libellés réels et catégories proviennent du jeu de test brut. '
      'L’alignement se fait par position de ligne : '
      '<span class="mono">event_id 0</span> correspond à '
      '<span class="mono">id 1</span> du CSV.</div>'
    + '<section class="card"><div class="toolbar">'
    '<input id="f-search" type="search" placeholder="Rechercher un event_id…">'
    '<select id="f-category"><option value="">Toutes catégories</option></select>'
    '<select id="f-decision"><option value="">Toutes décisions</option></select>'
    '<select id="f-result"><option value="">Tous résultats</option></select>'
    '</div>'
    '<div class="table-wrap"><table class="data" id="event-table">'
    '<thead><tr><th>Event ID</th><th>Label réel</th><th>Label prédit</th>'
    '<th>Catégorie</th><th>Agent 1</th><th>Agent 2</th><th>Agent 3</th></tr></thead>'
    '<tbody></tbody></table></div>'
    '<div class="pager"><button id="prev-page">Précédent</button>'
    '<span id="page-info"></span><button id="next-page">Suivant</button></div>'
    '</section>'
    + card("Traçage de la décision",
           '<div id="event-detail" class="detail"><p class="muted">'
           'Sélectionnez un événement dans le tableau pour afficher la trace.</p></div>',
           "CLIC SUR UNE LIGNE", "", "activity")
)

page3 = (
    section_head("Performance des agents", "Métriques individuelles et comparaisons.", "3 AGENTS")
    + '<div class="agent-grid">'
    + card("Agent 1 · Fast Detection", '<p class="model">Logistic Regression</p>'
           + metric_table(a1["metrics"]) + '<h4>Naive Bayes · référence</h4>'
           + metric_table(a1["naive_bayes"]), None, "", "activity")
    + card("Agent 2 · Behavioral Analysis", '<p class="model">GRU · fenêtre '
           + esc(a2.get("window")) + '</p>' + metric_table(a2["metrics"]), None, "", "activity")
    + card("Agent 3 · Decision Agent", '<p class="model">Decision Tree · '
           + ("features complètes" if a3.get("feature_set") == "full"
              else esc(a3.get("feature_set"))) + '</p>'
           + metric_table({
               "accuracy": (a3.get("metrics_3class") or {}).get("accuracy"),
               "f1_macro": (a3.get("metrics_3class") or {}).get("f1_macro"),
               "precision_macro": (a3.get("metrics_3class") or {}).get("precision_macro"),
               "recall_macro": (a3.get("metrics_3class") or {}).get("recall_macro"),
           }), None, "", "shield")
    + '</div>'
    + card("Comparaison des agents", figures["fig-comparison-p3"], "VUE BINAIRE", "", "chart")
    + '<div class="grid equal">'
    + card("Ablations de l'Agent 2", figures["fig-ablations"], "ROBUSTESSE", "", "activity")
    + card("Limites méthodologiques", limits_html, None, "", "alert")
    + '</div>'
    + card("Matrices de confusion", confusion_p3,
           "LIGNES = RÉEL · COLONNES = PRÉDIT", "", "grid")
    + card("Règles de décision documentées", rules_html, "EXTRAIT", "", "list")
)

decision_stats = (
    stat_card("Monitor", fmt(decisions["counts"].get("Monitor"), thousands=True),
              "surveillance sans escalade", "SURVEILLANCE", "check")
    + stat_card("Alert", fmt(decisions["counts"].get("Alert"), thousands=True),
                "investigation par le SOC", "ESCALADE", "alert")
    + stat_card("Isolate", fmt(decisions["counts"].get("Isolate"), thousands=True),
                "isolation simulée · " + fmt(sim.get("unique_hosts_quarantined"), thousands=True)
                + " hôtes uniques", "RÉPONSE", "shield")
)
page4 = (
    section_head("Décisions de sécurité", "Décisions de l'Agent 3 et réponses simulées.", "RÉPONSE")
    + stats_card(decision_stats, 3)
    + '<div class="grid equal">'
    + card("Sévérité dérivée", figures["fig-severity"], "DÉCISION", "", "alert")
    + card("Réponses simulées", figures["fig-actions"], "TICKETS · HÔTES", "", "shield")
    + '</div>'
    + (card("Catégories par décision", figures["fig-category-decision"], "TOP 10", "", "chart")
       if "fig-category-decision" in figures else "")
    + card("Légende des décisions", '<div class="agent-grid">' + explanations_html + '</div>',
           None, "", "list")
    + '<div class="notice quiet">Les actions d’isolation sont simulées : aucun hôte ni firewall '
      'réel n’est modifié. Les hôtes sont dérivés de l’index de l’événement, '
      'UNSW-NB15 ne contenant pas d’adresse IP.</div>'
)

page5 = (
    section_head("Exécution du pipeline", "Architecture exécutée et artefacts produits.", "RÉEXÉCUTION")
    + card("Architecture du pipeline", flow_html, "7 ÉTAPES", "", "layers")
    + card("Artefacts d'exécution", artifacts_html,
           fmt(len(artifact_rows), thousands=True) + " FICHIERS", "", "database")
)

# ------------------------------------------------------------------ HTML ----
TEMPLATE = r'''<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SIEM Agentique — Dashboard d'exécution</title>
<style>
:root{
 --bg:#09090b; --sidebar:#0a0a0c; --card:#121214; --card-2:#18181b;
 --border:rgba(255,255,255,.10); --border-soft:rgba(255,255,255,.06);
 --fg:#fafafa; --muted:#a1a1aa; --dim:#71717a;
 --green:#22c55e; --orange:#f59e0b; --red:#ef4444; --cyan:#38bdf8;
 --radius:14px;
}
*{box-sizing:border-box}
html,body{margin:0;padding:0;min-height:100%}
body{background:var(--bg);color:var(--fg);font-family:Inter,"Segoe UI",Arial,sans-serif;
 font-size:13px;line-height:1.5;-webkit-font-smoothing:antialiased}
.sidebar{position:fixed;top:0;left:0;bottom:0;width:256px;background:var(--sidebar);
 border-right:1px solid var(--border);display:flex;flex-direction:column;padding:16px 12px}
.workspace{display:flex;align-items:center;gap:10px;padding:4px 8px 16px;
 border-bottom:1px solid var(--border-soft)}
.logo{width:32px;height:32px;border-radius:8px;background:var(--card-2);
 border:1px solid var(--border);display:flex;align-items:center;justify-content:center;
 color:var(--fg);font-weight:600;font-size:13px}
.workspace-name{font-weight:600;font-size:13px;line-height:1.25}
.workspace-sub{color:var(--dim);font-size:11px;margin-top:2px}
.nav-label{color:var(--dim);font-size:11px;font-weight:500;padding:18px 8px 6px}
.nav{display:flex;flex-direction:column;gap:2px}
.nav button{display:flex;align-items:center;gap:9px;width:100%;border:0;background:transparent;
 color:var(--muted);padding:8px 9px;border-radius:8px;font:inherit;font-size:13px;
 text-align:left;cursor:pointer;line-height:1.35}
.nav button svg{flex:none;opacity:.75}
.nav button:hover{background:rgba(255,255,255,.05);color:var(--fg)}
.nav button.active{background:rgba(255,255,255,.07);color:var(--fg);font-weight:500}
.nav button.active svg{opacity:1;color:var(--cyan)}
.side-foot{margin-top:auto;border-top:1px solid var(--border-soft);padding:14px 8px 4px;
 color:var(--dim);font-size:11px;line-height:1.6}
.side-foot b{color:var(--muted);font-weight:500}
main{margin-left:256px;min-height:100vh}
.topbar{height:56px;border-bottom:1px solid var(--border);display:flex;align-items:center;
 justify-content:space-between;padding:0 24px;background:var(--bg)}
.crumb{color:var(--dim);font-size:12px;display:flex;align-items:center;gap:7px}
.crumb b{color:var(--fg);font-weight:500}
.top-actions{display:flex;gap:8px;align-items:center}
.chip{border:1px solid var(--border);border-radius:999px;padding:4px 10px;font-size:11px;
 color:var(--muted);background:var(--card)}
.chip.accent{color:var(--fg);border-color:rgba(255,255,255,.16);background:var(--card-2)}
.content{padding:24px;max-width:1400px;margin:0 auto}
.page{display:none}.page.active{display:block}
.page-head{display:flex;align-items:flex-start;justify-content:space-between;gap:16px;margin-bottom:20px}
.page-head h2{font-size:20px;letter-spacing:-.01em;margin:0 0 4px;font-weight:600}
.page-head p{margin:0;color:var(--dim);font-size:12px}
.page-tag{border:1px solid var(--border);border-radius:6px;padding:4px 8px;color:var(--muted);
 font-size:10px;letter-spacing:.06em;font-weight:500;white-space:nowrap;background:var(--card)}
.card{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);
 padding:20px;margin-bottom:20px;min-width:0}
.card-head{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:16px}
.card-title{display:flex;align-items:center;gap:10px;min-width:0}
.card-title h3{margin:0;font-size:16px;font-weight:500;color:var(--fg);letter-spacing:-.01em}
.icon-box{width:32px;height:32px;border-radius:8px;background:var(--card-2);
 border:1px solid var(--border);display:flex;align-items:center;justify-content:center;
 color:var(--muted);flex:none}
.card-tag{color:var(--dim);font-size:10px;letter-spacing:.06em;font-weight:500;white-space:nowrap}
.stats-card{padding:0;overflow:hidden;margin-bottom:20px}
.stats-grid{display:grid;gap:0}
.stats-grid.cols-2{grid-template-columns:repeat(2,minmax(0,1fr))}
.stats-grid.cols-3{grid-template-columns:repeat(3,minmax(0,1fr))}
.stat{padding:24px;min-width:0}
.stat-head{display:flex;align-items:center;justify-content:space-between;gap:10px;min-height:20px}
.stat-label{display:flex;align-items:center;gap:7px;color:var(--muted);font-size:12px;
 font-weight:500;line-height:1.3}
.stat-label svg{flex:none;color:var(--dim)}
.stat-tag{color:var(--dim);font-size:9px;letter-spacing:.05em;border:1px solid var(--border);
 border-radius:4px;padding:2px 6px;white-space:nowrap}
.stat-value{font-size:24px;font-weight:600;letter-spacing:-.02em;margin:9px 0 5px;
 font-variant-numeric:tabular-nums;line-height:1.2;overflow-wrap:anywhere}
.stat-detail{color:var(--dim);font-size:11px;line-height:1.45;overflow-wrap:anywhere}
.stat.compact{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);
 padding:18px}
.stat.compact .stat-value{font-size:22px}
.mini-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;margin-bottom:20px}
.grid{display:grid;gap:20px;margin-bottom:20px}
.grid.main{grid-template-columns:minmax(0,1.9fr) minmax(0,1fr)}
.grid.equal{grid-template-columns:repeat(2,minmax(0,1fr))}
.card .js-plotly-plot,.card .plotly-graph-div{width:100%!important}
.cm-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.cm-grid .chart{min-width:0;border:1px solid var(--border-soft);border-radius:10px;padding:8px}
.agent-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:20px}
.agent-grid .card{margin-bottom:0}
.model{color:var(--muted);font-weight:500;margin:0 0 12px;font-size:12px}
h4{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--dim);
 margin:18px 0 8px;font-weight:500}
table{width:100%;border-collapse:collapse;font-size:12px}
table.mini td{padding:8px 0;border-bottom:1px solid var(--border-soft);vertical-align:top}
table.mini td:last-child{text-align:right;padding-left:16px}
table.mini tr:last-child td{border-bottom:0}
.wide-table td:first-child{color:var(--dim);width:170px}
table.data th{text-align:left;color:var(--dim);font-size:10px;text-transform:uppercase;
 letter-spacing:.06em;padding:10px 9px;border-bottom:1px solid var(--border);white-space:nowrap;
 font-weight:500}
table.data td{padding:10px 9px;border-bottom:1px solid var(--border-soft);vertical-align:top}
table.data tbody tr{cursor:pointer}
table.data tbody tr:hover{background:rgba(255,255,255,.035)}
.mono{font-family:"Cascadia Code",Consolas,monospace;font-size:11px}
.right{text-align:right}
.muted{color:var(--dim)}
.notice{background:var(--card);border:1px solid var(--border);border-left:2px solid var(--cyan);
 border-radius:10px;padding:11px 13px;color:var(--muted);font-size:11px;margin-bottom:20px;
 line-height:1.55}
.notice.quiet{border-left-color:var(--orange)}
.toolbar{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:16px}
input,select{background:var(--card-2);border:1px solid var(--border);color:var(--fg);
 padding:8px 11px;border-radius:8px;font:inherit;font-size:12px;min-width:180px}
input:focus,select:focus{outline:none;border-color:rgba(255,255,255,.25)}
.table-wrap{overflow:auto;max-height:500px;border:1px solid var(--border-soft);border-radius:10px}
.pager{display:flex;align-items:center;justify-content:flex-end;gap:12px;margin-top:14px;
 color:var(--dim);font-size:11px}
.pager button{background:var(--card-2);border:1px solid var(--border);color:var(--fg);
 padding:6px 11px;border-radius:8px;font:inherit;font-size:11px;cursor:pointer}
.pager button:hover:not(:disabled){border-color:rgba(255,255,255,.25)}
.pager button:disabled{opacity:.35;cursor:default}
.detail{min-height:64px}
.detail h3{margin:0 0 6px;font-size:14px;font-weight:500}
.trace{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin-top:14px}
.trace-step{border:1px solid var(--border-soft);border-left:2px solid var(--muted);
 border-radius:10px;padding:13px;background:var(--card-2);min-width:0}
.trace-step.a3{border-left-color:var(--cyan)}
.trace-step .t{color:var(--dim);font-size:10px;text-transform:uppercase;letter-spacing:.06em;
 font-weight:500;line-height:1.4}
.trace-step .v{font-size:15px;margin:7px 0;color:var(--fg);font-weight:500}
.trace-step .line{color:var(--muted);font-size:11px;margin-top:4px;line-height:1.45;
 overflow-wrap:anywhere}
.limits{margin:0;padding-left:18px;color:var(--muted)}
.limits li{margin-bottom:10px;line-height:1.55}
.decision-card{border:1px solid var(--border-soft);border-left-width:2px;border-radius:10px;
 padding:13px;background:var(--card-2)}
.decision-card.green{border-left-color:var(--green)}
.decision-card.orange{border-left-color:var(--orange)}
.decision-card.red{border-left-color:var(--red)}
.decision-name{font-weight:500;margin-bottom:5px;color:var(--fg)}
.decision-text{color:var(--muted);font-size:12px;line-height:1.5}
.rules{background:var(--card-2);border:1px solid var(--border-soft);border-radius:10px;
 padding:13px;max-height:250px;overflow:auto;color:var(--muted);font-size:11px;
 white-space:pre-wrap;margin:0;line-height:1.55}
.flow{display:flex;flex-direction:column;max-width:920px;margin:0 auto}
.flow-arrow{text-align:center;color:var(--dim);font-size:14px;line-height:20px}
.step{display:flex;gap:14px;background:var(--card-2);border:1px solid var(--border-soft);
 border-radius:10px;padding:14px 16px}
.step-num{width:28px;height:28px;border-radius:7px;border:1px solid var(--border);
 display:flex;align-items:center;justify-content:center;font-family:Consolas,monospace;
 color:var(--muted);font-size:11px;flex:none}
.step-body{min-width:0;flex:1}
.step-title{font-weight:500;margin-bottom:2px;color:var(--fg)}
.step-role{color:var(--dim);font-size:11px;margin-bottom:8px}
.step-meta{display:flex;flex-wrap:wrap;gap:5px 18px;color:var(--dim);font-size:11px;line-height:1.5}
.step-meta b{color:var(--fg);font-weight:500}
.step-meta span{overflow-wrap:anywhere}
@media(max-width:1100px){
 .mini-grid{grid-template-columns:repeat(2,minmax(0,1fr))}
 .grid.main,.grid.equal,.agent-grid{grid-template-columns:1fr}
 .cm-grid,.trace{grid-template-columns:1fr}
 .stats-grid.cols-3{grid-template-columns:1fr}
}
@media(max-width:900px){
 .sidebar{position:static;width:auto;height:auto;border-right:0;
  border-bottom:1px solid var(--border)}
 .nav{flex-direction:row;flex-wrap:wrap}.nav-label,.side-foot{display:none}
 main{margin-left:0}.topbar{padding:0 16px}.content{padding:18px 16px}
 .stats-grid.cols-2{grid-template-columns:1fr}
 .mini-grid{grid-template-columns:1fr}
}
</style>
<script>__PLOTLYJS__</script>
</head>
<body>
<aside class="sidebar">
 <div class="workspace">
  <div class="logo">S</div>
  <div><div class="workspace-name">SIEM Agentique</div><div class="workspace-sub">Prototype académique</div></div>
 </div>
 <div class="nav-label">Analyse</div>
 <nav class="nav">
  <button class="active" data-target="page1" data-label="Vue d'ensemble">__ICON_GRID__<span>Vue d'ensemble</span></button>
  <button data-target="page2" data-label="Analyse des événements">__ICON_LIST__<span>Analyse des événements</span></button>
 </nav>
 <div class="nav-label">Sécurité</div>
 <nav class="nav">
  <button data-target="page3" data-label="Performance des agents">__ICON_ACTIVITY__<span>Performance des agents</span></button>
  <button data-target="page4" data-label="Décisions de sécurité">__ICON_SHIELD__<span>Décisions de sécurité</span></button>
 </nav>
 <div class="nav-label">Système</div>
 <nav class="nav">
  <button data-target="page5" data-label="Exécution du pipeline">__ICON_LAYERS__<span>Exécution du pipeline</span></button>
 </nav>
 <div class="side-foot"><b>Jeu de données</b><br>UNSW-NB15 · exécution rejouée</div>
</aside>
<main>
 <div class="topbar">
  <div class="crumb">Analyse <span>/</span> <b id="crumb">Vue d'ensemble</b></div>
  <div class="top-actions"><span class="chip">UNSW-NB15</span><span class="chip accent">PROTOTYPE ACADÉMIQUE</span></div>
 </div>
 <div class="content">
  <section id="page1" class="page active">__PAGE1__</section>
  <section id="page2" class="page">__PAGE2__</section>
  <section id="page3" class="page">__PAGE3__</section>
  <section id="page4" class="page">__PAGE4__</section>
  <section id="page5" class="page">__PAGE5__</section>
 </div>
</main>
<script>
const DATA = __DATA__;
const COLS = DATA.events.columns || [];
const ROWS = (DATA.events.rows || []).map(function(values){
 var row = {};
 for (var i = 0; i < COLS.length; i++) row[COLS[i]] = values[i];
 return row;
});
const PAGE_SIZE = 25;
let currentPage = 0, filtered = ROWS.slice();

function esc(v){return (v===null||v===undefined)?'':String(v).replace(/[&<>"']/g,
 c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function pct(v){return (v===null||v===undefined)?'':(v*100).toFixed(1).replace('.',',')+' %';}
function int(v){return Number(v).toLocaleString('fr-FR');}
function resizeCharts(pageId){
 document.querySelectorAll('#'+pageId+' .js-plotly-plot').forEach(function(el){
  if(window.Plotly && Plotly.Plots) Plotly.Plots.resize(el);
 });
}
document.querySelectorAll('.nav button').forEach(function(btn){
 btn.addEventListener('click',function(){
  document.querySelectorAll('.nav button').forEach(function(b){b.classList.remove('active');});
  document.querySelectorAll('.page').forEach(function(p){p.classList.remove('active');});
  btn.classList.add('active');
  var target=btn.dataset.target;
  document.getElementById(target).classList.add('active');
  document.getElementById('crumb').textContent=btn.dataset.label;
  resizeCharts(target);
  window.scrollTo(0,0);
 });
});

var selCat=document.getElementById('f-category'),
    selDec=document.getElementById('f-decision'),
    selRes=document.getElementById('f-result'),
    search=document.getElementById('f-search');
(DATA.events.categories||[]).forEach(function(c){selCat.add(new Option(c,c));});
(DATA.events.decisions||[]).forEach(function(d){selDec.add(new Option(d,d));});
(DATA.events.results||[]).forEach(function(r){selRes.add(new Option(r,r));});

function applyFilters(){
 var q=(search.value||'').trim(), c=selCat.value, d=selDec.value, r=selRes.value;
 filtered=ROWS.filter(function(row){
  if(q && String(row.event_id).indexOf(q)===-1) return false;
  if(c && row.attack_cat!==c) return false;
  if(d && row.agent3_decision!==d) return false;
  if(r && row.agent1_prediction!==r && row.agent2_prediction!==r) return false;
  return true;
 });
 currentPage=0; renderTable();
}
[search,selCat,selDec,selRes].forEach(function(el){el.addEventListener('input',applyFilters);});

function renderTable(){
 var tbody=document.querySelector('#event-table tbody');
 var start=currentPage*PAGE_SIZE, slice=filtered.slice(start,start+PAGE_SIZE);
 tbody.innerHTML=slice.map(function(row,i){
  var real=row.real_label===1?'Attaque':(row.real_label===0?'Normal':'');
  var pred=row.predicted_label===1?'Attaque':'Normal';
  var agree=(row.real_label===null)?'':(row.predicted_label===row.real_label?' ✓':' ✗');
  return '<tr data-i="'+(start+i)+'">'+
   '<td class="mono">'+esc(row.event_id)+'</td>'+
   '<td>'+esc(real)+'</td><td>'+esc(pred)+esc(agree)+'</td>'+
   '<td>'+esc(row.attack_cat)+'</td>'+
   '<td>'+esc(row.agent1_prediction)+'</td><td>'+esc(row.agent2_prediction)+'</td>'+
   '<td><b>'+esc(row.agent3_decision)+'</b></td></tr>';
 }).join('')||'<tr><td colspan="7" class="muted">Aucun événement correspondant.</td></tr>';
 document.getElementById('page-info').textContent=
  int(filtered.length?start+1:0)+'–'+int(Math.min(start+PAGE_SIZE,filtered.length))+
  ' sur '+int(filtered.length)+
  ' · '+(ROWS.length===DATA.events.total?'dataset complet':int(ROWS.length)+' événements');
 document.getElementById('prev-page').disabled=(currentPage===0);
 document.getElementById('next-page').disabled=(start+PAGE_SIZE>=filtered.length);
 tbody.querySelectorAll('tr[data-i]').forEach(function(tr){
  tr.addEventListener('click',function(){showDetail(ROWS[Number(tr.dataset.i)]);});
 });
}
document.getElementById('prev-page').addEventListener('click',function(){
 if(currentPage>0){currentPage--;renderTable();}});
document.getElementById('next-page').addEventListener('click',function(){
 if((currentPage+1)*PAGE_SIZE<filtered.length){currentPage++;renderTable();}});

function showDetail(row){
 if(!row)return;
 var real=row.real_label===1?'Attaque':(row.real_label===0?'Normal':'');
 var pred=row.predicted_label===1?'Attaque':'Normal';
 var compare='';
 if(row.real_label!==null && row.real_label!==undefined){
  compare=' · '+(row.predicted_label===row.real_label?'prédiction conforme au label réel':'prédiction différente du label réel');
 }
 var t1='<div class="trace-step"><div class="t">Agent 1 · Fast Detection</div>'+
  '<div class="v">'+esc(row.agent1_prediction)+'</div>';
 if(row.agent1_probability!==null && row.agent1_probability!==undefined)
  t1+='<div class="line">Probabilité attaque : '+pct(row.agent1_probability)+'</div>';
 t1+='</div>';
 var t2='<div class="trace-step"><div class="t">Agent 2 · Behavioral Analysis</div>'+
  '<div class="v">'+esc(row.agent2_prediction)+'</div>';
 if(row.agent2_probability!==null && row.agent2_probability!==undefined)
  t2+='<div class="line">Probabilité attaque : '+pct(row.agent2_probability)+'</div>';
 if(row.confirmed_attack!==null && row.confirmed_attack!==undefined)
  t2+='<div class="line">Confirmé : '+(row.confirmed_attack?'oui':'non')+'</div>';
 t2+='</div>';
 var t3='<div class="trace-step a3"><div class="t">Agent 3 · Decision Agent</div>'+
  '<div class="v">'+esc(row.agent3_decision)+'</div>';
 if(row.agent3_confidence!==null && row.agent3_confidence!==undefined)
  t3+='<div class="line">Confiance : '+pct(row.agent3_confidence)+'</div>';
 t3+='<div class="line">Action : '+esc(row.agent3_action)+'</div>';
 var probs=[];
 if(row.agent3_prob_monitor!==null && row.agent3_prob_monitor!==undefined)
  probs.push('Monitor '+pct(row.agent3_prob_monitor));
 if(row.agent3_prob_alert!==null && row.agent3_prob_alert!==undefined)
  probs.push('Alert '+pct(row.agent3_prob_alert));
 if(row.agent3_prob_isolate!==null && row.agent3_prob_isolate!==undefined)
  probs.push('Isolate '+pct(row.agent3_prob_isolate));
 if(probs.length) t3+='<div class="line">'+probs.join(' · ')+'</div>';
 if(row.agent3_reason) t3+='<div class="line">Raison : '+esc(row.agent3_reason)+'</div>';
 t3+='</div>';
 document.getElementById('event-detail').innerHTML=
  '<h3>Event ID '+esc(row.event_id)+'</h3>'+
  '<div class="muted">Label réel : <b>'+esc(real)+'</b> · Catégorie : '+esc(row.attack_cat)+
  ' · Prédiction : <b>'+esc(pred)+'</b>'+esc(compare)+'</div>'+
  '<div class="trace">'+t1+t2+t3+'</div>';
}
renderTable();
resizeCharts('page1');
</script>
</body>
</html>
'''

# Les états techniques internes ne sont pas exposés dans la page.
EMBEDDED_DATA = {k: v for k, v in DATA.items() if k not in ("status", "sizes")}
EMBEDDED_DATA["pipeline"] = dict(DATA["pipeline"])
EMBEDDED_DATA["pipeline"]["artifacts"] = [
    a for a in DATA["pipeline"]["artifacts"] if a["status"] == "ok"
]

html_out = (TEMPLATE
            .replace("__PLOTLYJS__", get_plotlyjs())
            .replace("__DATA__", json.dumps(EMBEDDED_DATA, ensure_ascii=False))
            .replace("__ICON_GRID__", icon("grid", 15))
            .replace("__ICON_LIST__", icon("list", 15))
            .replace("__ICON_ACTIVITY__", icon("activity", 15))
            .replace("__ICON_SHIELD__", icon("shield", 15))
            .replace("__ICON_LAYERS__", icon("layers", 15))
            .replace("__PAGE1__", page1)
            .replace("__PAGE2__", page2)
            .replace("__PAGE3__", page3)
            .replace("__PAGE4__", page4)
            .replace("__PAGE5__", page5))

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", encoding="utf-8") as handle:
    handle.write(html_out)
print(f"Saved {OUT} ({OUT.stat().st_size} bytes)")
