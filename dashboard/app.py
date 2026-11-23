"""CommunityPulse dashboard (Part 5).

Shows the team's real results: aggregate activity (Part 1), the inactivity models
(Parts 2 and 3) and topic participation (Part 4). It reads only the summary files in
reports/, which hold counts and scores, never usernames or Reddit text.

Run from the project folder:
    streamlit run dashboard/app.py
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

# ---------------------------------------------------------------------------
# Colours: ASU brand primaries, with neutral greys for everything in the background.
# Gold is light on white, so gold marks get a black outline or a thicker line.
# ---------------------------------------------------------------------------
ACCENT = "#8C1D40"     # ASU maroon: the thing of interest (baseline models, flagged topics)
HIGHLIGHT = "#FFC627"  # ASU gold: one call-out (the reply-network model, leavers)
BLACK = "#000000"      # ASU rich black: outlines and text
GREY = "#8a8a8a"       # other named items
LIGHT = "#cfcfcf"      # background items, "other" topic, simple rules
BAND = "#e8e8e8"       # random-draw band
# For charts with many lines: ASU colours first, then tints and greys.
LINE_SEQUENCE = [ACCENT, HIGHLIGHT, BLACK, GREY, "#C9718D", "#B8860B", "#5A1029", LIGHT,
                 "#E3A9BA", "#4d4d4d", "#FFE08A", "#a6a6a6"]
SPLIT_COLOURS = {"Train": LIGHT, "Validation": GREY, "Test": ACCENT}
DARK = "#4d4d4d"       # network features on their own
FAMILY_COLOURS = {"Simple rule": LIGHT, "Baseline (individual activity)": ACCENT,
                  "Network features only": DARK, "Combined (individual + network)": HIGHLIGHT}
SET_NAMES = {"individual": "Individual activity", "network": "Network only",
             "combined": "Combined (individual + network)"}
# Akshit's network feature groups, copied from reports/part3_combined.md on part-3-network.
NETWORK_GROUPS = {
    "interaction": ["n_replies_sent", "out_degree", "in_degree", "reciprocal_partners", "reciprocity",
                    "repeat_partner_share", "top_partner_share"],
    "position": ["pagerank", "core_number", "clustering", "two_hop_reach"],
    "partners": ["partner_degree_mean", "partner_active_share", "partner_replies_mean"],
    "network_change": ["partner_change", "new_partner_share", "partner_retention"],
}
NETWORK_GROUP_NAMES = {"interaction": "Interaction", "position": "Position in the graph",
                       "partners": "Partners' activity", "network_change": "Change in partners"}

# Readable names for the raw keys inside the JSON files.
MODEL_NAMES = {
    "everyone inactive": "Guess everyone inactive",
    "rule: days since last activity": "Rule: days since last activity",
    "rule: fewer replies to others": "Rule: fewer replies to others",
    "logistic": "Logistic regression",
    "boosting": "Gradient boosting",
}
METRIC_NAMES = {"pr_auc": "PR-AUC", "precision": "Precision", "recall": "Recall",
                "f1": "F1", "roc_auc": "ROC-AUC"}
GROUP_NAMES = {"frequency": "Frequency", "recency": "Recency", "change": "Change in activity",
               "replies_received": "Replies received and partners", "tenure": "Tenure"}
# Rithik's feature groups, copied from src/communitypulse/features.py on part-2-baseline.
FEATURE_GROUPS = {
    "frequency": ["n_comments", "n_posts", "n_replies_to_others", "n_threads", "n_active_days"],
    "recency": ["days_since_last", "max_gap_days"],
    "change": ["recent_share", "change_vs_previous"],
    "replies_received": ["n_replies_received", "n_partners"],
    "tenure": ["tenure_days"],
}
SPLIT_NAMES = {"train": "Train", "validation": "Validation", "test": "Test"}
OTHER_LABEL = "Other (no keyword match)"

st.set_page_config(page_title="CommunityPulse", page_icon="📈", layout="wide")
# ASU look: maroon page title with a gold rule under it, and maroon section headings.
st.markdown(f"""<style>
h1 {{ color: {ACCENT}; border-bottom: 6px solid {HIGHLIGHT}; padding-bottom: 0.3rem; }}
h2, h3 {{ color: {ACCENT}; }}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Loading. Each file is optional: a missing one shows a note instead of a crash.
# ---------------------------------------------------------------------------
@st.cache_data
def read_json(path_text, modified_time):
    """Read a JSON file. modified_time is only there so an updated file is re-read."""
    return json.loads(Path(path_text).read_text())


def load(name):
    """Return the parsed file reports/<name>, or None if it is missing or broken."""
    path = REPORTS / name
    if not path.exists():
        return None
    try:
        return read_json(str(path), path.stat().st_mtime)
    except (json.JSONDecodeError, OSError):
        st.warning(f"`reports/{name}` could not be read. Ask its owner to regenerate it.")
        return None


def missing(what, owner):
    st.info(f"**{what}: in progress ({owner}).** This section fills in automatically "
            "when the results file is added to `reports/`.")


def style(fig, height=380):
    """Shared chart look: left-aligned title, light grid, readable fonts."""
    outline_gold(fig)
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=70, b=40),
        title=dict(x=0, xanchor="left", font=dict(size=17)),
        font=dict(size=13), legend=dict(orientation="h", y=-0.18, title_text=""),
        hoverlabel=dict(font_size=13),
    )
    return fig


def outline_gold(fig):
    """Add a black edge to gold bars and a thicker line to gold lines, so they show on white."""
    for trace in fig.data:
        if trace.type == "bar":
            colours = trace.marker.color
            has_gold = colours == HIGHLIGHT or (isinstance(colours, (list, tuple)) and HIGHLIGHT in colours)
            if has_gold:
                trace.marker.line = dict(color=BLACK, width=1)
        elif trace.type == "scatter" and trace.line.color == HIGHLIGHT:
            trace.line.width = 3
            trace.marker.line = dict(color=BLACK, width=1)


def source(text):
    st.caption(f"Source: {text}")


pipeline = load("pipeline_report.json")
activity = load("activity_monthly.json")
baseline = load("part2_baseline.json")
network = load("part3_combined.json") or load("part3_network.json")
topics = load("part4_topics.json")

topic_labels = {OTHER_LABEL: OTHER_LABEL}
if topics:
    topic_labels = {t["name"]: t["label"] for t in topics["topics"]}
    topic_labels["other"] = OTHER_LABEL
flagged_topics = []
if topics:
    flagged_topics = [r["topic"] for r in topics["reliance"] if r["relies_on_few"]]


# ---------------------------------------------------------------------------
# Small tables built from the JSON files, used by several tabs.
# ---------------------------------------------------------------------------
def snapshot_table():
    df = pd.DataFrame(pipeline["labels"]["by_snapshot"])
    df["split"] = [snapshot_split(d) for d in df["snapshot_date"]]
    return df


def snapshot_split(date):
    """Which split a snapshot belongs to, from Part 4's quarterly table or the dates."""
    if topics:
        for row in topics["quarterly"]:
            if row["snapshot_date"] == date:
                return SPLIT_NAMES[row["split"]]
    if date <= "2022-04-01":
        return "Train"
    return "Validation" if date <= "2023-01-01" else "Test"


def model_scores():
    """One row per model with its family and validation scores."""
    rows = []
    for key, scores in baseline["floors"].items():
        rows.append({"key": key, "family": "Simple rule", **scores})
    for key, scores in baseline["validation"].items():
        rows.append({"key": key, "family": "Baseline (individual activity)", **scores})
    if network and network.get("validation"):
        # Akshit's keys look like "combined / boosting". "individual / ..." repeats Part 2, so skip it.
        for key, scores in network["validation"].items():
            feature_set, _, model = key.partition(" / ")
            if feature_set == "individual":
                continue
            family = "Network features only" if feature_set == "network" else "Combined (individual + network)"
            name = f"{'Network only' if feature_set == 'network' else 'Combined'}: {MODEL_NAMES.get(model, model)}"
            rows.append({"key": key, "family": family, "name": name, **scores})
    df = pd.DataFrame(rows)
    df["model"] = [row.get("name") if isinstance(row.get("name"), str) else MODEL_NAMES.get(row["key"], row["key"])
                   for row in df.to_dict("records")]
    return df


def network_verdict():
    """(sentence, supported?) summarising Part 3's hypothesis test, or None."""
    if not network or not network.get("hypothesis"):
        return None
    h = network["hypothesis"]
    supported = any(v["supported"] for v in h.values())
    best = max(h, key=lambda m: h[m]["combined_pr_auc"])
    b = h[best]
    sentence = (f"Adding network features {'improves' if supported else 'does not improve'} prediction: "
                f"{MODEL_NAMES[best].lower()} scores PR-AUC {b['individual_pr_auc']:.3f} with individual "
                f"features and {b['combined_pr_auc']:.3f} combined (gain {b['gain']:+.4f}, 95% interval "
                f"{b['gain_ci'][0]:+.4f} to {b['gain_ci'][1]:+.4f}).")
    return sentence, supported


def best_baseline():
    """(name, PR-AUC) of the best baseline model on validation."""
    key, scores = max(baseline["validation"].items(), key=lambda kv: kv[1]["pr_auc"])
    return MODEL_NAMES.get(key, key), scores["pr_auc"]


def part_status():
    """One status line per part, worked out from which files exist."""
    status = {
        "Part 1 · Data pipeline (Basil)": "✅ Done" if pipeline else "⏳ Missing report",
        "Part 2 · Baseline (Rithik)": (
            "⏳ Not available" if not baseline else
            "✅ Validation and test" if baseline.get("test") else "🟡 Validation done, test held out"),
        "Part 3 · Reply network (Akshit)": (
            "⏳ In progress" if not network else
            "✅ Validation and test" if network.get("test") else "🟡 Validation done, test held out"),
        "Part 4 · Topics (Soham)": "✅ Done" if topics else "⏳ Missing report",
        "Part 5 · Dashboard and report (Mathew)": "🟡 Dashboard built, report in progress",
    }
    return status


# ---------------------------------------------------------------------------
# The proposal's promises, and where each is shown. Status updates with the files.
# ---------------------------------------------------------------------------
def promise_table():
    test_done = bool(baseline and baseline.get("test"))
    has_network = bool(network)
    rows = [
        ("One programming subreddit; posts, comments, timestamps and replies prepared", "Data and activity", pipeline),
        ("Bots and entries without authors excluded", "Data and activity", pipeline),
        ("Active contributor and future inactivity defined", "Overview", pipeline),
        ("Individual features: frequency, recency, change, replies received, partners", "Model results", baseline),
        ("Topic participation as a feature", "Model results", None),
        ("Baseline model on individual activity", "Model results", baseline),
        ("Reply graph and network features", "Model results", has_network),
        ("Individual-only vs. individual + interaction comparison", "Model results", has_network),
        ("Evaluation on later time periods, features from before each snapshot", "Overview", "partial" if not test_done else True),
        ("Precision, recall, F1 and PR-AUC", "Model results", baseline),
        ("False positives and false negatives analysed", "Model results", baseline),
        ("New users vs. long-time contributors", "Model results", baseline),
        ("Ablations: which feature groups help", "Model results", baseline),
        ("Whether network features improve prediction", "Model results", has_network),
        ("Topics from keywords and post flair", "Topics", topics),
        ("Topic labels checked by hand on a sample", "Topics", topics),
        ("Per topic: questions, unique contributors, share of answers by the most active", "Topics", topics),
        ("Distinct contributors per topic over time", "Topics", topics),
        ("Which topics rely on a small number of contributors", "Topics", topics),
        ("Interactive dashboard: activity, model results, topic involvement", "All tabs", True),
        ("Optional: responder recommendation", "Not attempted (optional)", "optional"),
    ]
    out = []
    for promise, where, state in rows:
        if state and promise.startswith("Whether network") and network_verdict():
            label = "✅ Shown: improves" if network_verdict()[1] else "✅ Shown: no improvement"
        elif state == "optional":
            label = "➖ Optional, future work"
        elif state == "partial":
            label = "🟡 Validation only; test held out"
        elif state is None and promise.startswith("Topic participation"):
            label = "🟡 Built by Part 4, not yet in a model"
        elif state:
            label = "✅ Shown"
        else:
            label = "⏳ In progress"
        out.append({"Promise in the proposal": promise, "Where": where, "Status": label})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Part 3 section of the Model results tab
# ---------------------------------------------------------------------------
def show_network_results():
    st.markdown("**Part 3, Akshit.** For each snapshot, a directed who-replied-to-whom graph is built "
                "from replies in the 90 days before it (one edge per ordered pair, weighted by the number "
                "of replies; the 90 days before that feed the change features), giving 17 network features. "
                "Three feature sets are compared with the same models, quarters, rows and evaluation code: "
                "individual activity, network only, and both. Each set gets its own settings and F1 "
                "threshold, tuned on validation over the same grid, so tuning can't favour one set.")
    verdict = network_verdict()
    if verdict:
        sentence, supported = verdict
        (st.success if supported else st.warning)(
            f"**{'Hypothesis supported' if supported else 'Hypothesis not supported'}.** {sentence}")

    rows = []
    for key, scores in network["validation"].items():
        feature_set, _, model = key.partition(" / ")
        rows.append({"set": SET_NAMES.get(feature_set, feature_set), "model": MODEL_NAMES.get(model, model),
                     "pr_auc": scores["pr_auc"]})
    sets = pd.DataFrame(rows)
    floor = baseline["floors"]["everyone inactive"]["pr_auc"] if baseline else None
    left, right = st.columns(2)
    with left:
        fig = px.bar(sets, x="set", y="pr_auc", color="model", barmode="group",
                     text=sets["pr_auc"].map("{:.3f}".format),
                     color_discrete_map={"Logistic regression": GREY, "Gradient boosting": ACCENT},
                     category_orders={"set": list(SET_NAMES.values())},
                     title="Network features carry signal, but add nothing on top of activity",
                     labels={"set": "", "pr_auc": "PR-AUC (validation)", "model": ""})
        fig.update_traces(textposition="outside")
        fig.update_yaxes(range=[0, 1])
        if floor:
            fig.add_hline(y=floor, line_dash="dot", line_color=GREY)
        st.plotly_chart(style(fig, 400))
        if floor:
            st.caption(f"Dotted line: guessing everyone inactive ({floor:.3f}).")
    with right:
        h = network["hypothesis"]
        gains = pd.DataFrame([{"model": MODEL_NAMES[m], "gain": v["gain"], "low": v["gain_ci"][0],
                               "high": v["gain_ci"][1]} for m, v in h.items()])
        fig = go.Figure(go.Scatter(
            x=gains["gain"], y=gains["model"], mode="markers",
            marker=dict(color=HIGHLIGHT, size=14, line=dict(color=BLACK, width=1)),
            error_x=dict(type="data", symmetric=False, array=gains["high"] - gains["gain"],
                         arrayminus=gains["gain"] - gains["low"], color=BLACK, thickness=2),
            hovertemplate="%{y}: gain %{x:+.4f}<extra></extra>"))
        fig.add_vline(x=0, line_color=GREY, line_dash="dot", annotation_text="no change",
                      annotation_position="top")
        fig.update_layout(title="The gain from network features is within noise",
                          xaxis_title="Change in PR-AUC from adding network features (95% interval)")
        fig.update_xaxes(range=[-0.01, 0.01], tickformat="+.3f")
        st.plotly_chart(style(fig, 400))
    st.caption("Intervals from 200 resamples of contributors. An interval that crosses zero means the "
               "change could be chance.")

    if network.get("redundancy"):
        red = pd.DataFrame(network["redundancy"])
        red["strength"] = red["spearman"].abs()
        red = red.sort_values("strength")
        high = int((red["strength"] >= 0.8).sum())
        fig = px.bar(red, x="strength", y="feature", orientation="h",
                     text=[f"{v:.2f} with {c}" for v, c in zip(red["spearman"], red["closest_individual"])],
                     title=f"Why: {high} of {len(red)} network features closely track an activity count",
                     labels={"strength": "Correlation with the closest individual feature (absolute Spearman)",
                             "feature": ""})
        fig.update_traces(marker_color=[ACCENT if v >= 0.8 else GREY for v in red["strength"]],
                          textposition="outside")
        fig.add_vline(x=0.8, line_dash="dot", line_color=GREY, annotation_text="0.8",
                      annotation_position="top")
        fig.update_xaxes(range=[0, 1.45])
        st.plotly_chart(style(fig, 560))
        weak = red[red["strength"] < 0.8]
        if len(weak) and "with_label" in weak:
            st.caption(f"Two reasons the gain is zero. The {high} maroon features restate volume: answering "
                       f"more people means more edges, and the baseline already holds replies and partners. "
                       f"The other {len(weak)} are not redundant, but each is only weakly tied to leaving "
                       f"(correlation with the label at most {weak['with_label'].abs().max():.2f}). "
                       f"The ablations below close the argument.")
        else:
            st.caption("Answering more people means more edges, so graph position mostly restates how "
                       "much someone comments. The baseline already holds replies and partners.")
        st.caption("Limitation: edges exist only between two known contributors, so the about 9.6% of "
                   "replies that answer a deleted author are missing from the graph.")

    left, right = st.columns(2)
    with left:
        if network.get("ablations"):
            ab = pd.DataFrame(network["ablations"])
            ab["group_name"] = ab["group"].map(NETWORK_GROUP_NAMES).fillna(ab["group"])
            ab["model_name"] = ab["model"].map(MODEL_NAMES)
            ab["low"] = [ci[0] for ci in ab["drop_loss_ci"]]
            ab["high"] = [ci[1] for ci in ab["drop_loss_ci"]]
            fig = px.scatter(ab, x="drop_loss", y="group_name", color="model_name",
                             error_x=ab["high"] - ab["drop_loss"], error_x_minus=ab["drop_loss"] - ab["low"],
                             color_discrete_map={"Logistic regression": GREY, "Gradient boosting": ACCENT},
                             title="No single network group helps",
                             labels={"drop_loss": "Fall in PR-AUC when the group is removed (95% interval)",
                                     "group_name": "", "model_name": ""})
            fig.update_traces(marker=dict(size=11))
            fig.add_vline(x=0, line_color=GREY, line_dash="dot")
            fig.update_xaxes(range=[-0.005, 0.005], tickformat="+.3f")
            st.plotly_chart(style(fig, 380))
    with right:
        if network.get("slices"):
            slice_name = st.selectbox("Gain for different groups of helpers", list(network["slices"]),
                                      format_func=lambda s: s.capitalize())
            sl = pd.DataFrame(network["slices"][slice_name])
            biggest = sl["gain"].abs().max()
            fig = px.bar(sl, x="slice", y="gain", text=sl["gain"].map("{:+.4f}".format),
                         title=f"No group of helpers gains more than {biggest:.3f} PR-AUC",
                         labels={"slice": slice_name.capitalize(), "gain": "Change in PR-AUC (logistic)"})
            fig.update_traces(marker_color=[HIGHLIGHT if g > 0 else GREY for g in sl["gain"]],
                              textposition="outside")
            fig.update_yaxes(range=[-0.02, 0.02], tickformat="+.3f")
            fig.add_hline(y=0, line_color=GREY)
            st.plotly_chart(style(fig, 330))
    if network.get("movement"):
        mv = network["movement"]
        st.caption(f"Compared with the individual model, the combined logistic model fixed "
                   f"{mv['fixed_by_network']:,} predictions and broke {mv['broken_by_network']:,}, out of "
                   f"{sum(mv.values()):,}.")

    groups = pd.DataFrame([{"Network group": NETWORK_GROUP_NAMES[g], "Features": ", ".join(cols)}
                           for g, cols in NETWORK_GROUPS.items()])
    st.dataframe(groups, hide_index=True, width="stretch")
    source("reports/part3_combined.json (Part 3, Akshit)")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("CommunityPulse")
st.sidebar.caption("r/learnprogramming, 2020–2023 · CSE 575 group project")

snapshots = [r["snapshot_date"] for r in pipeline["labels"]["by_snapshot"]] if pipeline else []
if snapshots:
    snap_start, snap_end = st.sidebar.select_slider(
        "Snapshots shown", options=snapshots, value=(snapshots[0], snapshots[-1]),
        help="Each snapshot is a quarter start. Features look back 90 days; the label looks forward 90 days.")
else:
    snap_start, snap_end = None, None

months = [m["month"] for m in activity["months"]] if activity else []
if months:
    month_start, month_end = st.sidebar.select_slider(
        "Months shown", options=months, value=(months[0], months[-1]))

topic_options = list(topic_labels) if topics else []
chosen_topics = st.sidebar.multiselect(
    "Topics", topic_options, default=topic_options,
    format_func=lambda t: topic_labels.get(t, t)) if topics else []

st.sidebar.divider()
st.sidebar.subheader("Project status")
for part, state in part_status().items():
    st.sidebar.markdown(f"**{part}**  \n{state}")


def in_snapshot_range(df, column):
    if snap_start is None:
        return df
    return df[(df[column] >= snap_start) & (df[column] <= snap_end)]


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("CommunityPulse")
st.markdown(
    "**Can we predict which active helpers in a programming subreddit will go inactive, "
    "and do interaction features help beyond individual activity?** We also ask which "
    "topics depend on a small group of helpers.")

overview_tab, data_tab, model_tab, topic_tab = st.tabs(
    ["Overview", "Data and activity", "Model results", "Topics"])


# ---------------------------------------------------------------------------
# Tab 1: Overview
# ---------------------------------------------------------------------------
with overview_tab:
    st.markdown("A summary of the whole project: key numbers, definitions, how the data "
                "is split in time, and what the proposal promised.")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    if pipeline:
        labels = pd.DataFrame(pipeline["labels"]["by_split"])
        total_rows = int(labels["rows"].sum())
        overall_rate = (labels["rows"] * labels["inactive_rate"]).sum() / total_rows
        c1.metric("Distinct contributors", f"{pipeline['distinct_contributors']:,}",
                  help="People with at least one comment or post in 2020–2023, after removing bots and deleted authors.")
        c2.metric("Labelled helper-snapshots", f"{total_rows:,}",
                  help="One row per active helper per quarterly snapshot.")
        c3.metric("Went inactive", f"{overall_rate:.1%}",
                  help="Share of labelled rows with no comment or post in the next 90 days.")
    if baseline:
        name, score = best_baseline()
        rule = baseline["floors"]["rule: days since last activity"]["pr_auc"]
        c4.metric("Best PR-AUC (validation)", f"{score:.3f}", f"{score - rule:+.3f} vs. simple rule",
                  help=f"{name}. The simple rule ranks people by days since their last activity.")
    if topics:
        c5.metric("Topics", f"{len(topics['topics'])} + other")
        c6.metric("Topics relying on few helpers", f"{len([t for t in flagged_topics if t != 'other'])}")

    findings = []
    if baseline:
        logistic = baseline["validation"]["logistic"]["pr_auc"]
        boosting = baseline["validation"]["boosting"]["pr_auc"]
        rule = baseline["floors"]["rule: days since last activity"]["pr_auc"]
        findings.append(f"**Inactivity can be predicted from activity alone:** the baseline, logistic "
                        f"regression, reaches PR-AUC {logistic:.3f} (gradient boosting {boosting:.3f}), "
                        f"against {rule:.3f} for ranking by days since last activity and 0.445 for "
                        "guessing everyone leaves. Recency matters most. (Part 2)")
    if network_verdict():
        sentence, supported = network_verdict()
        findings.append(f"**{'Hypothesis supported' if supported else 'Hypothesis not supported'}.** {sentence} "
                        "Network features mostly restate how much someone comments. (Part 3)")
    if topics:
        named = [topic_labels[t] for t in flagged_topics if t != "other"]
        leavers = [r["mean_answer_share_from_leavers"] for r in topics["fragility"] if r["topic"] != "all"]
        findings.append(f"**{len(named)} topics lean on a small group of helpers** "
                        f"({'; '.join(named)}), and {min(leavers):.0%}–{max(leavers):.0%} of each topic's "
                        "answers come from people who then go inactive. (Part 4)")
    if findings:
        st.subheader("Main findings")
        st.markdown("\n".join(f"{i}. {f}" for i, f in enumerate(findings, 1)))
        st.caption("All model scores are on the validation quarters; the test quarters are held out.")

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Definitions")
        st.markdown("""
| | |
|---|---|
| **Data source** | Pushshift per-subreddit dump (top 40k subreddits, by u/Watchful1), Academic Torrents; no license listed |
| **Community** | r/learnprogramming, Jan 2020 to Dec 2023 |
| **Snapshot** | First day of each quarter, Apr 2020 to Oct 2023 (15 in total) |
| **Active helper** | At least 5 comments replying to someone else in the 90 days before a snapshot |
| **Went inactive** | No comment or post at all in the 90 days after the snapshot |
| **Removed** | 19 bot accounts (checked by hand) and deleted authors |
| **No leakage** | Every feature uses only activity before the snapshot |
""")
        source("docs/decisions.md and docs/data_contract.md (Part 1, Basil)")
    with right:
        st.subheader("Split by time")
        if pipeline:
            snaps = snapshot_table()
            fig = px.bar(snaps, x="snapshot_date", y="rows", color="split",
                         color_discrete_map=SPLIT_COLOURS,
                         title="Models learn from the past and are judged on later quarters",
                         labels={"snapshot_date": "Snapshot", "rows": "Active helpers", "split": ""})
            fig.update_xaxes(type="date", tickformat="%b %Y", tickangle=0, title_text="")
            st.plotly_chart(style(fig, 360))
            split_rows = {SPLIT_NAMES[r["split"]]: r["rows"] for r in pipeline["labels"]["by_split"]}
            st.caption(f"Train {split_rows['Train']:,} rows (2020-04 to 2022-04) · validation "
                       f"{split_rows['Validation']:,} (2022-07 to 2023-01) · test "
                       f"{split_rows['Test']:,} (2023-04 to 2023-10), kept untouched until the final run.")

    st.subheader("What the proposal promised")
    promises = promise_table()
    st.dataframe(promises, hide_index=True, width="stretch", height=36 * (len(promises) + 1) + 3)
    st.caption("Status updates automatically as teammates add result files. The optional responder "
               "recommendation from the proposal was not attempted and is listed as future work.")


# ---------------------------------------------------------------------------
# Tab 2: Data and activity (Part 1)
# ---------------------------------------------------------------------------
with data_tab:
    st.markdown("How the community's activity changed over four years, how the raw data "
                "was cleaned, and how often active helpers went quiet. **Part 1, Basil.**")
    if activity:
        monthly = pd.DataFrame(activity["months"])
        monthly = monthly[(monthly["month"] >= month_start) & (monthly["month"] <= month_end)]
        left, right = st.columns(2)
        with left:
            peak = monthly.loc[monthly["comments"].idxmax()]
            fig = px.line(monthly, x="month", y="comments", markers=True,
                          title=f"Comments per month peaked at {peak['comments']:,} in {peak['month']}",
                          labels={"month": "Month", "comments": "Comments"})
            fig.update_traces(line_color=ACCENT)
            if "2023-06" in set(monthly["month"]):
                fig.add_annotation(x="2023-06", y=int(monthly.set_index("month").loc["2023-06", "comments"]),
                                   text="June 2023 Reddit protest", showarrow=True, ax=-90, ay=10)
            st.plotly_chart(style(fig))
        with right:
            fig = px.line(monthly, x="month", y="posts", markers=True,
                          title="Posts (questions and discussions) per month",
                          labels={"month": "Month", "posts": "Posts"})
            fig.update_traces(line_color=GREY)
            st.plotly_chart(style(fig))
        people = monthly.melt(id_vars="month", value_vars=["contributors", "helpers", "new_contributors"],
                              var_name="group", value_name="people")
        people["group"] = people["group"].map({
            "contributors": "All contributors", "helpers": "Helpers (replied to someone)",
            "new_contributors": "First-time contributors"})
        share_new = monthly["new_contributors"].sum() / monthly["contributors"].sum()
        share_helpers = monthly["helpers"].sum() / monthly["contributors"].sum()
        fig = px.line(people, x="month", y="people", color="group", markers=True,
                      color_discrete_map={"All contributors": GREY, "Helpers (replied to someone)": ACCENT,
                                          "First-time contributors": HIGHLIGHT},
                      title=f"About {share_helpers:.0%} of monthly contributors answer someone; {share_new:.0%} are first-timers",
                      labels={"month": "Month", "people": "People that month"})
        st.plotly_chart(style(fig, 400))
        source("reports/activity_monthly.json, built by dashboard/build_activity_summary.py from Part 1's tables")
    else:
        missing("Monthly activity", "Mathew: run dashboard/build_activity_summary.py")

    if pipeline:
        left, right = st.columns(2)
        with left:
            stages = []
            for kind in ["comments", "posts"]:
                f = pipeline["funnel"][kind]
                read = pipeline["ingest"][kind]["rows_read"]
                after_deleted = f["rows"] - f["deleted_author"]
                for step, value in [("In the archive (all years)", read), ("In 2020–2023", f["rows"]),
                                    ("Author not deleted", after_deleted),
                                    ("Not a bot (final)", after_deleted - f["bot"])]:
                    stages.append({"kind": kind.capitalize(), "step": step, "rows": value})
            stages = pd.DataFrame(stages)
            raw_total = stages.loc[stages["step"] == "In the archive (all years)", "rows"].sum()
            clean_total = stages.loc[stages["step"] == "Not a bot (final)", "rows"].sum()
            fig = px.bar(stages, x="rows", y="step", color="kind", facet_col="kind", orientation="h",
                         text=stages["rows"].map("{:,}".format),
                         color_discrete_map={"Comments": ACCENT, "Posts": GREY},
                         category_orders={"step": list(stages["step"].unique())},
                            title=f"From {raw_total / 1e6:.1f} million raw records to "
                               f"{clean_total / 1e6:.1f} million clean ones",
                         labels={"rows": "Records", "step": ""})
            fig.update_xaxes(matches=None, showticklabels=False, title_text="")
            fig.update_traces(textposition="auto")
            fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
            fig.update_layout(showlegend=False)
            st.plotly_chart(style(fig, 400))
            f = pipeline["funnel"]
            st.caption(f"Removed text is kept as a record but marked: {f['comments']['removed_text']:,} "
                       f"comments and {f['posts']['removed_text']:,} posts.")
        with right:
            snaps = in_snapshot_range(snapshot_table(), "snapshot_date")
            overall = pd.DataFrame(pipeline["labels"]["by_split"])
            overall_rate = (overall["rows"] * overall["inactive_rate"]).sum() / overall["rows"].sum()
            fig = px.line(snaps, x="snapshot_date", y="inactive_rate", markers=True,
                          title=f"About {overall_rate:.0%} of active helpers go quiet within 90 days",
                          labels={"snapshot_date": "Snapshot", "inactive_rate": "Went inactive"})
            fig.update_traces(line_color=ACCENT)
            fig.add_hline(y=overall_rate, line_dash="dot", line_color=GREY,
                          annotation_text=f"overall {overall_rate:.1%}", annotation_position="bottom right")
            fig.update_yaxes(tickformat=".0%", range=[0, 0.6])
            fig.update_xaxes(type="date", tickformat="%b %Y", tickangle=0, title_text="")
            st.plotly_chart(style(fig, 400))
        source("reports/pipeline_report.json (Part 1, Basil)")
    else:
        missing("Data pipeline report", "Basil")


# ---------------------------------------------------------------------------
# Tab 3: Model results (Parts 2 and 3)
# ---------------------------------------------------------------------------
with model_tab:
    st.markdown("How well each model predicts who goes inactive, which features matter, and "
                "where the models make mistakes. **Part 2, Rithik (baseline) · Part 3, Akshit "
                "(reply network).** All scores are on the **validation** quarters (2022-07 to "
                "2023-01); the test quarters are held out for one final run.")
    if not baseline:
        missing("Baseline results", "Rithik")
    else:
        scores = model_scores()
        metric = st.radio("Score", list(METRIC_NAMES)[:4], horizontal=True,
                          format_func=lambda m: METRIC_NAMES[m])
        order = scores.sort_values(metric)
        best = order.iloc[-1]
        rule = scores.set_index("key").loc["rule: days since last activity", metric]
        base_best = scores[scores["family"] == "Baseline (individual activity)"][metric].max()
        comb = scores[scores["family"] == "Combined (individual + network)"][metric]
        if len(comb):
            title = (f"Individual-only {base_best:.3f} vs. with network {comb.max():.3f} {METRIC_NAMES[metric]} "
                     f"(best model each): both beat the days-since-last-activity rule ({rule:.3f})")
        else:
            title = (f"{best['model']} scores {METRIC_NAMES[metric]} {best[metric]:.3f}, "
                     f"against {rule:.3f} for the days-since-last-activity rule")
        fig = px.bar(order, x=metric, y="model", color="family", orientation="h",
                     color_discrete_map=FAMILY_COLOURS, text=order[metric].map("{:.3f}".format),
                     title=title,
                     labels={metric: f"{METRIC_NAMES[metric]} (validation)", "model": "", "family": ""})
        fig.update_xaxes(range=[0, 1.05])
        fig.update_traces(textposition="outside")
        st.plotly_chart(style(fig, 380))
        st.caption("PR-AUC is the main score: about 45% of helpers go inactive, so guessing "
                   "'everyone inactive' already gets F1 0.616 but PR-AUC only 0.445. Thresholds for "
                   "precision, recall and F1 were chosen on validation, so those three are optimistic.")
        with st.expander("All scores as a table"):
            table = scores[["model", "family", "pr_auc", "roc_auc", "precision", "recall", "f1"]].rename(
                columns={"model": "Model", "family": "Type", **METRIC_NAMES})
            st.dataframe(table.round(3), hide_index=True, width="stretch")

        st.subheader("Reply network: does interaction help?")
        if network:
            show_network_results()
        else:
            missing("Reply-network model (individual + interaction features)", "Akshit")
            edges = f"{pipeline['tables']['reply_edges']['rows']:,} " if pipeline else ""
            st.markdown(
                f"**Planned comparison:** build the who-replied-to-whom graph from Part 1's {edges}"
                "reply edges, add network features, and score the combined model on the same quarters "
                "and rows as the baseline.")

        st.subheader("Which features matter")
        model_key = st.radio("Model", ["logistic", "boosting"], horizontal=True,
                             format_func=lambda k: MODEL_NAMES[k], index=0)
        ab = pd.DataFrame([a for a in baseline["ablations"] if a["model"] == model_key])
        ab["group_name"] = ab["group"].map(GROUP_NAMES)
        ab["low"] = [ci[0] for ci in ab["drop_loss_ci"]]
        ab["high"] = [ci[1] for ci in ab["drop_loss_ci"]]
        ab = ab.sort_values("drop_loss")
        top = ab.iloc[-1]
        left, right = st.columns(2)
        with left:
            fig = go.Figure(go.Bar(
                x=ab["drop_loss"], y=ab["group_name"], orientation="h",
                marker_color=[ACCENT if g != "replies_received" else HIGHLIGHT for g in ab["group"]],
                error_x=dict(type="data", symmetric=False, array=ab["high"] - ab["drop_loss"],
                             arrayminus=ab["drop_loss"] - ab["low"], color=GREY),
                hovertemplate="%{y}: PR-AUC falls by %{x:.4f}<extra></extra>"))
            fig.update_layout(title=f"Removing {top['group_name'].lower()} hurts most",
                              xaxis_title="Fall in PR-AUC when the group is removed (95% interval)")
            fig.add_vline(x=0, line_color=GREY)
            st.plotly_chart(style(fig, 360))
        with right:
            full = baseline["validation"][model_key]["pr_auc"]
            alone = ab.sort_values("only_pr_auc")
            fig = px.bar(alone, x="only_pr_auc", y="group_name", orientation="h",
                         text=alone["only_pr_auc"].map("{:.3f}".format),
                         title=f"{alone.iloc[-1]['group_name']} alone reaches PR-AUC "
                               f"{alone.iloc[-1]['only_pr_auc']:.3f}; all features {full:.3f}",
                         labels={"only_pr_auc": "PR-AUC using only this group", "group_name": ""})
            fig.update_traces(marker_color=GREY, textposition="outside")
            fig.add_vline(x=full, line_dash="dot", line_color=ACCENT,
                          annotation_text=f"all features {full:.3f}", annotation_position="top")
            fig.update_xaxes(range=[0, 1])
            st.plotly_chart(style(fig, 360))
        groups = pd.DataFrame([
            {"Feature group": GROUP_NAMES[g],
             "Type": "Interaction (simple counts)" if g == "replies_received" else "Individual activity",
             "Features": ", ".join(cols)} for g, cols in FEATURE_GROUPS.items()])
        st.dataframe(groups, hide_index=True, width="stretch")
        source("reports/part2_baseline.json (Part 2, Rithik). Intervals from 200 resamples of contributors.")

        st.subheader("Where the model gets it wrong")
        ea = baseline["error_analysis"]
        o = ea["outcomes"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Correctly flagged as leaving", f"{o['true positive']:,}")
        c2.metric("Correctly flagged as staying", f"{o['true negative']:,}")
        c3.metric("False alarms (stayed)", f"{o['false positive']:,}")
        c4.metric("Missed (left)", f"{o['false negative']:,}")
        st.caption("Logistic regression on validation, at the threshold that maximises F1.")

        left, right = st.columns(2)
        with left:
            slice_name = st.selectbox("Compare groups by", list(ea["slices"]), index=2,
                                      format_func=lambda s: s.capitalize())
            sl = pd.DataFrame(ea["slices"][slice_name])
            long = sl.melt(id_vars="slice", value_vars=["inactive_rate", "error_rate", "pr_auc"],
                           var_name="measure", value_name="value")
            long["measure"] = long["measure"].map({"inactive_rate": "Share who left",
                                                   "error_rate": "Error rate", "pr_auc": "PR-AUC"})
            low_err, high_err = sl["error_rate"].min(), sl["error_rate"].max()
            if slice_name == "tenure":
                title = (f"New helpers leave far more often, but the error rate is similar "
                         f"for every group ({low_err:.0%}–{high_err:.0%})")
            else:
                title = f"By {slice_name}: error rate {low_err:.0%}–{high_err:.0%}"
            fig = px.bar(long, x="slice", y="value", color="measure", barmode="group",
                         color_discrete_map={"Share who left": LIGHT, "Error rate": HIGHLIGHT, "PR-AUC": ACCENT},
                         title=title, labels={"slice": slice_name.capitalize(), "value": ""})
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
            st.plotly_chart(style(fig, 400))
            # PR-AUC rises with the share who left, so it can't be compared fairly across groups.
            st.caption("PR-AUC is higher where more people leave, so compare groups by error rate, "
                       "not PR-AUC.")
        with right:
            fp = pd.DataFrame(list(ea["false_positive_actions_in_horizon"].items()),
                              columns=["actions", "people"])
            few = fp.loc[fp["actions"].isin(["1 action", "2-3 actions"]), "people"].sum() / fp["people"].sum()
            fig = px.bar(fp, x="actions", y="people", text="people",
                         title=f"{few:.0%} of false alarms were nearly right: 1–3 actions in 90 days",
                         labels={"actions": "Comments and posts in the next 90 days", "people": "False alarms"})
            fig.update_traces(marker_color=GREY, textposition="outside")
            st.plotly_chart(style(fig, 400))
            st.caption(f"For comparison, helpers who stayed made a median of "
                       f"{ea['median_actions_in_horizon_for_people_who_stayed']:.0f} actions.")

        left, right = st.columns(2)
        with left:
            cal = pd.DataFrame(ea["calibration"])
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration",
                                     line=dict(color=LIGHT, dash="dot")))
            fig.add_trace(go.Scatter(x=cal["mean_score"], y=cal["inactive_rate"], mode="lines+markers",
                                     name="Logistic regression", line=dict(color=ACCENT)))
            fig.update_layout(title="Predicted risk matches the real share who left",
                              xaxis_title="Mean predicted risk (10 equal groups)",
                              yaxis_title="Share who actually left")
            st.plotly_chart(style(fig, 360))
        with right:
            bs = pd.DataFrame(ea["by_snapshot"])
            fig = px.bar(bs, x="snapshot", y="pr_auc", text=bs["pr_auc"].map("{:.3f}".format),
                         title="Scores hold steady across the validation quarters",
                         labels={"snapshot": "Validation snapshot", "pr_auc": "PR-AUC"})
            fig.update_traces(marker_color=ACCENT, textposition="outside")
            fig.update_yaxes(range=[0, 1])
            fig.update_xaxes(type="category")
            st.plotly_chart(style(fig, 360))
        source("reports/part2_baseline.json, error_analysis (Part 2, Rithik)")

        st.subheader("Test quarters")
        if baseline.get("test"):
            st.markdown("Scored once, after all choices were fixed on validation.")
            st.json(baseline["test"])
        else:
            st.info("The test quarters (2023-04 to 2023-10) have not been scored yet. They are run "
                    "once, after the reply-network model is final, so no choice is tuned on them.")


# ---------------------------------------------------------------------------
# Tab 4: Topics (Part 4)
# ---------------------------------------------------------------------------
with topic_tab:
    st.markdown("What people ask about, who answers, and which topics lean on a small group "
                "of helpers. **Part 4, Soham.** Each question gets one topic from keywords in its "
                "title, flair and body.")
    if not topics:
        missing("Topic analysis", "Soham")
    elif not chosen_topics:
        st.info("Choose at least one topic in the sidebar.")
    else:
        per = pd.DataFrame([r for r in topics["per_topic"] if r["topic"] in chosen_topics])
        per["label"] = per["topic"].map(topic_labels)
        rel = pd.DataFrame([r for r in topics["reliance"] if r["topic"] in chosen_topics])
        rel["label"] = rel["topic"].map(topic_labels)
        rel["excess"] = rel["mean_top10_share"] - rel["mean_null_top10"]

        def colour_for(topic):
            if topic == "other":
                return LIGHT
            return ACCENT if topic in flagged_topics else GREY

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Questions", f"{topics['counts']['questions']:,}")
        c2.metric("Direct answers", f"{topics['counts']['direct_answers_to_questions']:,}")
        named_flagged = [topic_labels[t] for t in flagged_topics if t != "other"]
        c3.metric("Topics relying on few helpers", len(named_flagged))
        c4.metric("Topic labels checked by hand", topics["validation"]["human"]["rows"])
        st.markdown(f"**Relying on few helpers:** {', '.join(named_flagged)}.")

        left, right = st.columns(2)
        with left:
            sizes = per.sort_values("share")
            named = sizes[sizes["topic"] != "other"]
            fig = px.bar(sizes, x="share", y="label", orientation="h",
                         text=sizes["share"].map("{:.1%}".format),
                         title=(f"{named.iloc[-1]['label']} and {named.iloc[-2]['label']} are the largest topics"
                                if len(named) >= 2 else "Share of questions per topic"),
                         labels={"share": "Share of questions", "label": ""})
            fig.update_traces(marker_color=[colour_for(t) for t in sizes["topic"]], textposition="outside")
            fig.update_xaxes(tickformat=".0%", range=[0, sizes["share"].max() * 1.2])
            st.plotly_chart(style(fig, 440))
        with right:
            ex = rel.sort_values("excess")
            n_flagged = sum(t in flagged_topics and t != "other" for t in ex["topic"])
            fig = px.bar(ex, x="excess", y="label", orientation="h",
                         text=ex["excess"].map(lambda v: f"{v * 100:+.1f} pts"),
                         title=(f"{n_flagged} topics lean on their top 10 helpers more than chance"
                                if n_flagged else "Top-10 share of answers compared with a random draw"),
                         labels={"excess": "Top-10 share of answers above a random draw", "label": ""})
            fig.update_traces(marker_color=[colour_for(t) for t in ex["topic"]], textposition="outside")
            fig.update_xaxes(tickformat="+.0%", range=[min(ex["excess"].min(), 0) - 0.03, ex["excess"].max() + 0.03])
            fig.add_vline(x=0, line_color=GREY)
            st.plotly_chart(style(fig, 440))
        st.caption("Maroon = relies on few helpers: the top 10 answerers wrote more of the answers than a "
                   "random same-size draw (95th percentile, 200 draws) in every quarter. This rule was "
                   "set after seeing the data; with the planned rule (at least half the quarters), 9 of "
                   "12 topics qualify. 'Other' meets the rule but mixes many subjects.")

        pick = st.selectbox("Look at one topic over time", chosen_topics,
                            index=chosen_topics.index("csharp_dotnet") if "csharp_dotnet" in chosen_topics else 0,
                            format_func=lambda t: topic_labels[t])
        q = pd.DataFrame([r for r in topics["quarterly"] if r["topic"] == pick])
        q = in_snapshot_range(q, "snapshot_date")
        left, right = st.columns(2)
        with left:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=q["snapshot_date"], y=q["null_top10_p95"], mode="lines",
                                     line=dict(color=LIGHT, width=1), name="Random draw, 95th percentile"))
            fig.add_trace(go.Scatter(x=q["snapshot_date"], y=q["null_top10_mean"], mode="lines",
                                     fill="tonexty", fillcolor=BAND, line=dict(color=LIGHT, width=1),
                                     name="Random draw, mean"))
            fig.add_trace(go.Scatter(x=q["snapshot_date"], y=q["top10_share"], mode="lines+markers",
                                     line=dict(color=colour_for(pick), width=3), name="Observed"))
            flagged_count = int(q["flagged"].sum())
            fig.update_layout(title=f"{topic_labels[pick]}: above chance in {flagged_count} of {len(q)} quarters shown",
                              yaxis_title="Answers written by the top 10", xaxis_title="Snapshot")
            fig.update_yaxes(tickformat=".0%", rangemode="tozero")
            fig.update_xaxes(type="date", tickformat="%b %Y", tickangle=0, title_text="")
            st.plotly_chart(style(fig, 400))
        with right:
            fig = px.line(q, x="snapshot_date", y=["n_answerers", "n_questions"], markers=True,
                          color_discrete_map={"n_answerers": ACCENT, "n_questions": GREY},
                          title=f"{topic_labels[pick]}: questions and distinct answerers per quarter",
                          labels={"snapshot_date": "Snapshot", "value": "Count", "variable": ""})
            fig.for_each_trace(lambda t: t.update(name={"n_answerers": "Distinct answerers",
                                                        "n_questions": "Questions"}[t.name]))
            fig.update_xaxes(type="date", tickformat="%b %Y", tickangle=0, title_text="")
            st.plotly_chart(style(fig, 400))

        st.markdown("**Distinct answerers over time**")
        default_lines = [t for t in chosen_topics if t in flagged_topics and t != "other"] + \
                        [t for t in ["career_learning"] if t in chosen_topics]
        line_topics = st.multiselect("Topics to compare", chosen_topics, default=default_lines or chosen_topics[:4],
                                     format_func=lambda t: topic_labels[t])
        ans = pd.DataFrame([{"topic": t, "snapshot_date": d, "answerers": n}
                            for t, by_date in topics["answerers_by_snapshot"].items()
                            if t in line_topics for d, n in by_date.items()],
                           columns=["topic", "snapshot_date", "answerers"])
        ans = in_snapshot_range(ans, "snapshot_date")
        ans["label"] = ans["topic"].map(topic_labels)
        as_index = st.toggle("Show answerers as change since the first quarter shown", value=True)
        if as_index:
            first = ans.sort_values("snapshot_date").groupby("topic")["answerers"].transform("first")
            ans["value"] = ans["answerers"] / first
            y_title = "Answerers relative to first quarter (1 = no change)"
        else:
            ans["value"] = ans["answerers"]
            y_title = "Distinct answerers in the 90 days before"
        if ans.empty:
            st.info("Choose at least one topic to compare.")
        else:
            fig = px.line(ans, x="snapshot_date", y="value", color="label", markers=True,
                          color_discrete_sequence=LINE_SEQUENCE,
                          title="Distinct answerers per topic, per quarter",
                          labels={"snapshot_date": "Snapshot", "value": y_title, "label": ""})
            fig.update_xaxes(type="date", tickformat="%b %Y", tickangle=0, title_text="")
            if as_index:
                fig.add_hline(y=1, line_dash="dot", line_color=GREY)
            st.plotly_chart(style(fig, 440))

        left, right = st.columns(2)
        with left:
            un = per.sort_values("unanswered_rate")
            overall = next(r for r in topics["per_topic"] if r["topic"] == "all questions")["unanswered_rate"]
            fig = go.Figure()
            fig.add_trace(go.Bar(x=un["unanswered_rate"], y=un["label"], orientation="h",
                                 name="All questions",
                                 marker_color=[HIGHLIGHT if t == un.iloc[-1]["topic"] else colour_for(t) for t in un["topic"]]))
            fig.add_trace(go.Scatter(x=un["unanswered_rate_with_body"], y=un["label"], mode="markers",
                                     name="Questions whose text was not removed",
                                     marker=dict(color=BLACK, size=9, line=dict(color="white", width=2))))
            fig.add_vline(x=overall, line_dash="dot", line_color=GREY,
                          annotation_text=f"all {overall:.0%}", annotation_position="top")
            fig.update_layout(title=f"{un.iloc[-1]['label']} questions go unanswered most often",
                              xaxis_title="Questions with no direct answer")
            fig.update_xaxes(tickformat=".0%")
            st.plotly_chart(style(fig, 440))
        with right:
            fr = pd.DataFrame([r for r in topics["fragility"] if r["topic"] in chosen_topics])
            fr["label"] = fr["topic"].map(topic_labels)
            fr = fr.sort_values("mean_answer_share_from_leavers")
            fig = go.Figure()
            for _, r in fr.iterrows():
                fig.add_trace(go.Scatter(x=[r["mean_top10_inactive_rate"], r["mean_answer_share_from_leavers"]],
                                         y=[r["label"], r["label"]], mode="lines",
                                         line=dict(color=BAND, width=2), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=fr["mean_top10_inactive_rate"], y=fr["label"], mode="markers",
                                     name="Top-10 answerers who left", marker=dict(color=GREY, size=10)))
            fig.add_trace(go.Scatter(x=fr["mean_answer_share_from_leavers"], y=fr["label"], mode="markers+text",
                                     name="Answers written by people who left",
                                     text=fr["mean_answer_share_from_leavers"].map("{:.0%}".format),
                                     textposition="middle right",
                                     marker=dict(color=HIGHLIGHT, size=11, line=dict(color=BLACK, width=1))))
            fig.update_layout(title=f"Top helpers rarely leave, yet {fr['mean_answer_share_from_leavers'].min():.0%}–"
                                    f"{fr['mean_answer_share_from_leavers'].max():.0%}<br>of answers come from people who do",
                              margin=dict(t=90))
            fig.update_xaxes(tickformat=".0%", range=[0, 0.55])
            st.plotly_chart(style(fig, 440))
        st.caption("Leaving = no comment or post in the next 90 days. Means over the 12 train and "
                   "validation snapshots; test quarters are left out.")

        st.subheader("Per-topic summary")
        table = per[["label", "questions", "share", "direct_answers", "answerers", "top10_share",
                     "n_for_half", "unanswered_rate"]].copy()
        table = table.merge(rel[["topic", "quarters_flagged", "quarters_eligible"]].assign(
            label=rel["label"]), on="label", how="left").drop(columns="topic")
        table["Relies on few"] = table["label"].isin(named_flagged)
        table = table.sort_values("questions", ascending=False)
        st.dataframe(table, hide_index=True, width="stretch", height=36 * (len(table) + 1) + 3, column_config={
            "label": "Topic", "questions": st.column_config.NumberColumn("Questions", format="localized"),
            "share": st.column_config.NumberColumn("Share", format="percent"),
            "direct_answers": st.column_config.NumberColumn("Direct answers", format="localized"),
            "answerers": st.column_config.NumberColumn("Distinct answerers", format="localized"),
            "top10_share": st.column_config.NumberColumn("Answers by top 10", format="percent"),
            "n_for_half": st.column_config.NumberColumn("People who wrote half the answers", format="localized"),
            "unanswered_rate": st.column_config.NumberColumn("Unanswered", format="percent"),
            "quarters_flagged": "Quarters above chance", "quarters_eligible": "Quarters checked",
        })

        st.subheader("How accurate are the topics?")
        v = topics["validation"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Agreement with hand labels (κ)", f"{v['human']['cohen_kappa']:.2f}",
                  help=f"{v['human']['scored']} questions labelled by a team member, without seeing the keyword topic.")
        c2.metric("Agreement with ChatGPT labels (κ)", f"{v['chatgpt']['cohen_kappa']:.2f}",
                  help=f"{v['chatgpt']['scored']} sampled questions labelled by ChatGPT.")
        c3.metric("Hand labels: weighted accuracy", f"{v['human']['weighted_accuracy']:.0%}")
        prec = pd.DataFrame([{"topic": t, "ChatGPT sample (25 per topic)": p}
                             for t, p in v["chatgpt"]["precision"].items() if t in chosen_topics])
        prec["label"] = prec["topic"].map(topic_labels)
        prec = prec.sort_values("ChatGPT sample (25 per topic)")
        named_prec = prec.loc[prec["topic"] != "other", "ChatGPT sample (25 per topic)"]
        if named_prec.empty:
            named_prec = prec["ChatGPT sample (25 per topic)"]
        fig = px.bar(prec, x="ChatGPT sample (25 per topic)", y="label", orientation="h",
                     text=prec["ChatGPT sample (25 per topic)"].map("{:.2f}".format),
                     title=f"Named topics agree with ChatGPT on {named_prec.min():.0%}–"
                           f"{named_prec.max():.0%} of sampled questions",
                     labels={"label": "", "ChatGPT sample (25 per topic)": "Precision against ChatGPT labels"})
        fig.update_traces(marker_color=[colour_for(t) for t in prec["topic"]], textposition="outside")
        fig.add_vline(x=0.6, line_dash="dot", line_color=GREY,
                      annotation_text="below 0.6: weaker evidence", annotation_position="top")
        fig.update_xaxes(range=[0, 1.05])
        st.plotly_chart(style(fig, 440))
        st.caption("Weakest: web and 'other'. A wrongly assigned question pulls a topic toward the "
                   "random-draw level, so flagged topics are unlikely to be flagged by mistake, but "
                   "their excess is probably understated.")
        source("reports/part4_topics.json (Part 4, Soham)")

st.divider()
st.caption("CommunityPulse · CSE 575 · Aggregates only: no usernames or Reddit text are shown. "
           "Scores are on validation quarters unless marked test.")
