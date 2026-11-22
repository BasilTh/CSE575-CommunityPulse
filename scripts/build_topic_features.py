"""Build topic participation features for every labelled contributor and snapshot.

Run from the project root after scripts/build_topics.py:

    python scripts/build_topic_features.py

Writes data/features/topic_features.parquet: the same rows, in the same order, as
contributor_labels, without the label. Merge on (author, snapshot_utc) with validate="one_to_one".
Each feature uses only replies with created_utc < snapshot_utc.
"""

import sys
from pathlib import Path

import pandas as pd

from communitypulse.config import load_config
from communitypulse.topics import OTHER, UNKNOWN, build_topic_features, load_topic_config

config = load_config(Path("configs/pipeline.toml"))
topic_config = load_topic_config(config.root / "configs" / "topics.toml")
output = config.root / "data" / "features" / "topic_features.parquet"

labels = pd.read_parquet(config.processed_dir / "contributor_labels.parquet")
comments = pd.read_parquet(
    config.processed_dir / "comments.parquet", columns=["author", "created_utc", "post_id", "is_reply_to_other"]
)
post_topics = pd.read_parquet(config.root / "data" / "topics" / "post_topics.parquet", columns=["post_id", "primary_topic"])

features = build_topic_features(
    labels.drop(columns=["is_inactive"]), comments, post_topics, config.observation_days, topic_config.topic_names
)

# Every reply to someone else in the window has exactly one thread topic, so the sum must match the labels.
reply_columns = [f"topic_replies_{name}" for name in [*topic_config.topic_names, OTHER, UNKNOWN]]
mismatch = (features[reply_columns].sum(axis=1) != labels["n_observation_replies"]).sum()
if mismatch:
    sys.exit(f"{mismatch} rows disagree with n_observation_replies in contributor_labels.parquet")
if not features[["author", "snapshot_utc"]].equals(labels[["author", "snapshot_utc"]]):
    sys.exit("rows are not in the same order as contributor_labels.parquet")

output.parent.mkdir(parents=True, exist_ok=True)
features.to_parquet(output, index=False)
unknown_share = features["topic_replies_unknown"].sum() / features[reply_columns].sum().sum()
print(f"Wrote {len(features):,} rows to {output.relative_to(config.root)}")
print(f"Replies in threads with an unknown topic: {unknown_share:.2%}")
