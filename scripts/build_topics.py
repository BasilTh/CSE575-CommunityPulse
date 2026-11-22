"""Assign a topic to every post, and write the blind validation sample.

Run from the project root after getting the tables:

    python scripts/build_topics.py              # post_topics, plus the validation sample if it doesn't exist
    python scripts/build_topics.py --resample   # also overwrite the validation sample
    python scripts/build_topics.py --dev        # also write the dev sample used to tune the patterns

Writes data/topics/post_topics.parquet and data/topics/validation_sample.csv. Both stay out of Git:
the sample holds Reddit text. The dev sample (data/topics/validation_dev.csv) shows the predicted
topic, because it is only for tuning patterns. The validation sample never does.
"""

import argparse
import time
from pathlib import Path

import pandas as pd

from communitypulse.config import load_config
from communitypulse.topics import OTHER, assign_topics, load_topic_config, validation_sample

parser = argparse.ArgumentParser()
parser.add_argument("--resample", action="store_true", help="overwrite an existing validation sample")
parser.add_argument("--dev", action="store_true", help="also write the dev sample for tuning patterns")
args = parser.parse_args()

config = load_config(Path("configs/pipeline.toml"))
topic_config = load_topic_config(config.root / "configs" / "topics.toml")
out_dir = config.root / "data" / "topics"
out_dir.mkdir(parents=True, exist_ok=True)

columns = ["id", "author", "created_utc", "title", "selftext", "link_flair_text", "distinguished"]
posts = pd.read_parquet(config.interim_dir / "posts.parquet", columns=columns)

started = time.perf_counter()
post_topics = assign_topics(posts, topic_config, config.bot_accounts)
elapsed = time.perf_counter() - started
if not post_topics["post_id"].is_unique:
    raise SystemExit("post_id is not unique in data/interim/posts.parquet")
post_topics.to_parquet(out_dir / "post_topics.parquet", index=False)
print(f"Wrote {len(post_topics):,} rows to data/topics/post_topics.parquet ({elapsed:.0f} s to classify)")


def other_share(rows: pd.DataFrame) -> str:
    return f"{(rows['primary_topic'] == OTHER).mean():.1%} other of {len(rows):,}"


questions = post_topics[post_topics["is_question"]]
print(f"Questions: {len(questions):,}")
print(f"  all:          {other_share(questions)}")
print(f"  body kept:    {other_share(questions[~questions['body_removed']])}")
print(f"  body removed: {other_share(questions[questions['body_removed']])}")
shares = questions["primary_topic"].value_counts(normalize=True).reindex(topic_config.names, fill_value=0)
for name, share in shares.items():
    print(f"  {name:<16} {share:6.1%}")


def write_sample(path: Path, seed: int, with_prediction: bool) -> None:
    sample = validation_sample(post_topics, posts, topic_config, seed)
    if with_prediction:
        predicted = post_topics.set_index("post_id").loc[sample["post_id"], ["primary_topic", "matched_topics"]]
        sample = sample.assign(
            predicted_topic=predicted["primary_topic"].to_numpy(), matched_topics=predicted["matched_topics"].to_numpy()
        )
    sample.to_csv(path, index=False, encoding="utf-8")
    print(f"Wrote {len(sample)} rows to {path.relative_to(config.root)}")


if args.dev:
    write_sample(out_dir / "validation_dev.csv", topic_config.dev_seed, with_prediction=True)

sample_path = out_dir / "validation_sample.csv"
if not topic_config.patterns_frozen:
    print("Patterns are not frozen ([dev_pass] patterns_frozen = false), so no validation sample was written")
elif args.resample or not sample_path.exists():
    write_sample(sample_path, topic_config.seed, with_prediction=False)
else:
    print(f"Kept the existing {sample_path.relative_to(config.root)} (use --resample to overwrite it)")
