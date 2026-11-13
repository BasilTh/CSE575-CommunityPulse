"""Build the individual activity features for every labelled contributor and snapshot.

Run from the project root after getting the tables:

    python scripts/build_features.py

Writes data/features/individual_features.parquet, which is ignored by Git like the rest of data/.
"""

import sys
from pathlib import Path

import pandas as pd

from communitypulse.config import load_config, to_timestamp
from communitypulse.features import build_individual_features

config = load_config(Path("configs/pipeline.toml"))
processed, interim = config.processed_dir, config.interim_dir
output = config.root / "data" / "features" / "individual_features.parquet"

labels = pd.read_parquet(processed / "contributor_labels.parquet")
comments = pd.read_parquet(
    processed / "comments.parquet", columns=["author", "created_utc", "post_id", "is_reply_to_other"]
)
posts = pd.read_parquet(processed / "posts.parquet", columns=["author", "created_utc"])
edges = pd.read_parquet(processed / "reply_edges.parquet", columns=["responder", "replied_to", "created_utc"])
first_seen = pd.read_parquet(interim / "author_first_seen.parquet")

features = build_individual_features(
    labels, comments, posts, edges, first_seen, config.observation_days, to_timestamp(config.start)
)

# The labels count replies to others the same way, so any difference means a bug.
mismatch = (features["n_replies_to_others"] != labels["n_observation_replies"]).sum()
if mismatch:
    sys.exit(f"{mismatch} rows disagree with n_observation_replies in contributor_labels.parquet")

output.parent.mkdir(parents=True, exist_ok=True)
features.to_parquet(output, index=False)
print(f"Wrote {len(features):,} rows to {output.relative_to(config.root)}")
