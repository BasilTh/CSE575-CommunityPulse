"""Build the reply-graph interaction and network features for every labelled contributor and snapshot.

Run from the project root after getting the tables:

    python scripts/build_network_features.py

Writes data/features/network_features.parquet, which is ignored by Git like the rest of data/.
"""

import sys
from pathlib import Path

import pandas as pd

from communitypulse.config import load_config, to_timestamp
from communitypulse.network import NETWORK_FEATURE_COLUMNS, build_network_features

config = load_config(Path("configs/pipeline.toml"))
processed = config.processed_dir
output = config.root / "data" / "features" / "network_features.parquet"

labels = pd.read_parquet(processed / "contributor_labels.parquet")
edges = pd.read_parquet(processed / "reply_edges.parquet", columns=["responder", "replied_to", "created_utc"])
comments = pd.read_parquet(processed / "comments.parquet", columns=["author", "created_utc"])
posts = pd.read_parquet(processed / "posts.parquet", columns=["author", "created_utc"])

features = build_network_features(
    labels, edges, comments, posts, config.observation_days, to_timestamp(config.start)
)

# Every labelled row must come back exactly once, with no feature accidentally left empty.
if len(features) != len(labels):
    sys.exit(f"expected {len(labels):,} rows, built {len(features):,}")
empty = [column for column in NETWORK_FEATURE_COLUMNS if features[column].isna().all()]
if empty:
    sys.exit(f"these features are missing for every row: {', '.join(empty)}")

output.parent.mkdir(parents=True, exist_ok=True)
features.to_parquet(output, index=False)
print(f"Wrote {len(features):,} rows to {output.relative_to(config.root)}")
missing = features[NETWORK_FEATURE_COLUMNS].isna().mean().sort_values(ascending=False)
for name, share in missing[missing > 0].items():
    print(f"  {name}: missing for {share:.1%} of rows")
