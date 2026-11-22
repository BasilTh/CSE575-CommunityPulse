"""Describe participation by topic: who answers, how concentrated it is, and which topics rely on few people.

Run from the project root after scripts/build_topics.py:

    python scripts/analyze_topics.py

Writes data/topics/topic_quarterly.parquet, reports/part4_topics.md and reports/part4_topics.json.
The reports hold no usernames and no timestamps of when they were made, so two runs give identical files.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from communitypulse.concentration import (
    FRAGILITY_COLUMNS,
    add_fragility,
    concentration,
    direct_answers,
    multi_label_counts,
    quarterly_topic_stats,
    relies_on_few,
    thread_comments,
)
from communitypulse.config import load_config
from communitypulse.topic_report import render_topics_report
from communitypulse.topics import OTHER, load_topic_config

config = load_config(Path("configs/pipeline.toml"))
topic_config = load_topic_config(config.root / "configs" / "topics.toml")
names = list(topic_config.names)
topics_dir = config.root / "data" / "topics"

post_topics = pd.read_parquet(topics_dir / "post_topics.parquet")
comments = pd.read_parquet(
    config.processed_dir / "comments.parquet",
    columns=["author", "created_utc", "post_id", "parent_kind", "is_reply_to_other"],
)
askers = pd.read_parquet(config.interim_dir / "posts.parquet", columns=["id", "author"])
contributor_posts = pd.read_parquet(config.processed_dir / "posts.parquet", columns=["author", "created_utc"])
labels = pd.read_parquet(
    config.processed_dir / "contributor_labels.parquet", columns=["author", "snapshot_date", "snapshot_utc", "split", "is_inactive"]
)

questions = post_topics[post_topics["is_question"]]
answers = direct_answers(comments, post_topics)
threads = thread_comments(comments, post_topics, askers)
snapshots = labels[["snapshot_date", "snapshot_utc", "split"]].drop_duplicates().sort_values("snapshot_utc")

# ---- Quarterly table ----
rng = np.random.default_rng(topic_config.seed)
quarterly = quarterly_topic_stats(post_topics, answers, threads, snapshots, config.observation_days, topic_config, rng)
quarterly = add_fragility(
    quarterly, answers, labels, comments, contributor_posts, config.horizon_days, topic_config.top_k, config.observation_days
)
quarterly.to_parquet(topics_dir / "topic_quarterly.parquet", index=False)
reliance = relies_on_few(quarterly, topic_config)

# The same fragility measures over all answers, as a baseline for the topic rows.
everyone = add_fragility(
    snapshots.assign(topic="all"), answers.assign(topic="all"), labels, comments, contributor_posts,
    config.horizon_days, topic_config.top_k, config.observation_days,
)


# ---- Whole-period tables ----
def coverage_row(rows: pd.DataFrame, name: str) -> dict:
    matched = rows["n_matched_topics"].clip(upper=3)
    return {
        "questions": name,
        "n": len(rows),
        "other_share": float((rows["primary_topic"] == OTHER).mean()),
        "labels_per_post": {("3+" if k == 3 else str(k)): float(v) for k, v in matched.value_counts(normalize=True).sort_index().items()},
    }


coverage = [
    coverage_row(questions, "all"),
    coverage_row(questions[~questions["body_removed"]], "body kept"),
    coverage_row(questions[questions["body_removed"]], "body removed"),
]
answered = set(answers["post_id"])


def topic_summary(topic: str, asked: pd.DataFrame, topic_answers: pd.DataFrame, topic_threads: pd.DataFrame) -> dict:
    stats = concentration(topic_answers["author"].value_counts().to_numpy(), topic_config.top_k)
    with_body = asked[~asked["body_removed"]]
    return {
        "topic": topic,
        "questions": len(asked),
        "share": len(asked) / len(questions),
        "direct_answers": stats["n_total"],
        "answerers": stats["n_people"],
        "thread_contributors": int(topic_threads["author"].nunique()),
        "top10_share": stats["top10_share"],
        "top1pct_share": stats["top1pct_share"],
        "n_for_half": stats["n_for_half"],
        "gini": stats["gini"],
        "hhi": stats["hhi"],
        "unanswered_rate": float((~asked["post_id"].isin(answered)).mean()),
        "unanswered_rate_with_body": float((~with_body["post_id"].isin(answered)).mean()),
    }


per_topic = [
    topic_summary(t, questions[questions["primary_topic"] == t], answers[answers["topic"] == t], threads[threads["topic"] == t])
    for t in names
]
all_questions = topic_summary("all questions", questions, answers, threads)

post_types = pd.crosstab(post_topics["post_type"], post_topics["primary_topic"]).reindex(columns=names, fill_value=0)
answerers_matrix = quarterly.pivot(index="topic", columns="snapshot_date", values="n_answerers").reindex(names)

# Multi-label view: each question counts once for every topic it matched.
any_match = multi_label_counts(questions, answers, names, topic_config.top_k).set_index("topic")
multi_label = [
    {
        "topic": row["topic"],
        "questions_primary": row["questions"],
        "questions_any_match": any_match.loc[row["topic"], "questions"],
        "answerers_primary": row["answerers"],
        "answerers_any_match": any_match.loc[row["topic"], "answerers"],
        "top10_share_primary": row["top10_share"],
        "top10_share_any_match": any_match.loc[row["topic"], "top10_share"],
    }
    for row in per_topic
]

# Reliance and fragility summaries per topic.
observed = quarterly[quarterly["n_direct_answers"] >= topic_config.min_quarter_answers]
reliance_rows = []
for row in reliance.to_dict("records"):
    own = observed[observed["topic"] == row["topic"]]
    reliance_rows.append(
        {**row, "mean_top10_share": own["top10_share"].mean(), "mean_null_top10": own["null_top10_mean"].mean(),
         "mean_null_top10_p95": own["null_top10_p95"].mean()}
    )
with_baseline = pd.concat([quarterly, everyone], ignore_index=True)
labelled_quarters = with_baseline[with_baseline["split"] != "test"]


def fragility_row(topic: str) -> dict:
    own = labelled_quarters[labelled_quarters["topic"] == topic]
    row = {"topic": topic, "quarters": int(own["answer_share_from_leavers"].notna().sum())}
    for column in FRAGILITY_COLUMNS:
        row[f"median_{column}"] = own[column].median()
        row[f"mean_{column}"] = own[column].mean()
    return row


fragility = [fragility_row(t) for t in [*names, "all"]]


# ---- JSON ----
def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else round(float(value), 4)
    return value


def records(frame: pd.DataFrame) -> list[dict]:
    return frame.to_dict("records")


def validation_summary(name: str) -> dict | None:
    """Headline numbers from reports/part4_validation_<name>.json, if validate_topics.py has written it."""
    path = config.root / "reports" / f"part4_validation_{name}.json"
    if not path.exists():
        return None
    scored = json.loads(path.read_text(encoding="utf-8"))
    keys = ["annotator", "validated_by_hand", "rows", "scored", "unclear", "weighted_accuracy",
            "weighted_lenient_accuracy", "sample_accuracy", "cohen_kappa", "other_has_topic_rate", "comparison"]
    return {**{k: scored.get(k) for k in keys}, "precision": {r["topic"]: r["precision"] for r in scored["per_topic"]}}


report = clean(
    {
        "patterns_frozen_before_labelling": topic_config.patterns_frozen,
        "dev_pass_changes": list(topic_config.dev_changes),
        "counts": {
            "posts": len(post_topics),
            "questions": len(questions),
            "direct_answers_to_questions": len(answers),
            "thread_comments_in_question_threads": len(threads),
        },
        "coverage": coverage,
        "topics": [
            {"name": t.name, "label": t.label, "patterns": len(t.patterns) + len(t.case_sensitive)} for t in topic_config.topics
        ],
        "post_type_by_topic": {post_type: row.to_dict() for post_type, row in post_types.iterrows()},
        "per_topic": [*per_topic, all_questions],
        "answerers_by_snapshot": {t: row.to_dict() for t, row in answerers_matrix.iterrows()},
        "reliance_rule": {
            "top_k": topic_config.top_k, "null_draws": topic_config.null_draws, "null_quantile": topic_config.null_quantile,
            "min_quarter_answers": topic_config.min_quarter_answers, "min_flagged_share": topic_config.min_flagged_share,
            "planned_min_flagged_share": topic_config.planned_min_flagged_share,
            "seed": topic_config.seed,
        },
        "reliance": reliance_rows,
        "fragility": fragility,
        "multi_label": multi_label,
        "validation": {"chatgpt": validation_summary("chatgpt"), "human": validation_summary("human")},
        "quarterly": records(quarterly),
    }
)
reports = config.root / "reports"
(reports / "part4_topics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

# ---- Markdown ----
(reports / "part4_topics.md").write_text(render_topics_report(report, topic_config), encoding="utf-8")
print("Wrote data/topics/topic_quarterly.parquet, reports/part4_topics.md and reports/part4_topics.json")
print(f"Questions {len(questions):,}; direct answers {len(answers):,}; quarterly rows {len(quarterly)}")
print("Relies on few people:", ", ".join(r["topic"] for r in reliance_rows if r["relies_on_few"]) or "none")
