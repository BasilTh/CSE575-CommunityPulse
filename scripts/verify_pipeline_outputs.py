"""Check the pipeline's outputs against a separate recomputation from the raw dumps.

Run from the project root after the pipeline:

    python scripts/verify_pipeline_outputs.py

Apart from reading settings and raw files, this deliberately shares no logic with the
pipeline. It uses plain dicts and sets, so a bug in the pandas code cannot hide itself.
"""

import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import zstandard

from communitypulse.config import load_config, to_timestamp

config = load_config(Path("configs/pipeline.toml"))
START, END = to_timestamp(config.start), to_timestamp(config.end)
failures = []


def check(name, condition, detail=""):
    print(f"{'PASS' if condition else 'FAIL'}  {name} {detail}", flush=True)
    if not condition:
        failures.append(name)


def records(path):
    with open(path, "rb") as raw:
        with zstandard.ZstdDecompressor(max_window_size=2**31).stream_reader(raw) as stream:
            for line in io.BufferedReader(stream):
                yield json.loads(line)


def base36(number):
    digits = "0123456789abcdefghijklmnopqrstuvwxyz"
    out = ""
    while number:
        number, remainder = divmod(number, 36)
        out = digits[remainder] + out
    return out


def is_contributor(author):
    return bool(author) and author != "[deleted]" and author.casefold() not in config.bot_accounts


def parent_author(parent, comment_info, post_info):
    if not parent:
        return None
    info = (comment_info if parent.startswith("t1_") else post_info).get(parent[3:])
    return info[0] if info else None


comment_info = {}
for row in records(config.raw_comments):
    created = int(float(row["created_utc"]))
    if START <= created < END:
        parent = row.get("parent_id")
        if isinstance(parent, int):
            parent = "t1_" + base36(parent)
        retrieved = row.get("retrieved_on") or row.get("retrieved_utc") or 0
        previous = comment_info.get(row["id"])
        if previous is None or retrieved >= previous[3]:
            comment_info[row["id"]] = (row.get("author"), created, parent, retrieved)

post_info = {}
for row in records(config.raw_posts):
    created = int(float(row["created_utc"]))
    if START <= created < END:
        post_info[row["id"]] = (row.get("author"), created)

comments = pd.read_parquet(config.processed_dir / "comments.parquet")
posts = pd.read_parquet(config.processed_dir / "posts.parquet")
edges = pd.read_parquet(config.processed_dir / "reply_edges.parquet")
activity = pd.read_parquet(config.processed_dir / "user_activity_monthly.parquet")
labels = pd.read_parquet(config.processed_dir / "contributor_labels.parquet")

raw_comments = {key: value for key, value in comment_info.items() if is_contributor(value[0])}
raw_posts = {key: value for key, value in post_info.items() if is_contributor(value[0])}

check("comment rows match the raw recount", len(comments) == len(raw_comments), f"{len(comments):,}")
check("post rows match the raw recount", len(posts) == len(raw_posts), f"{len(posts):,}")
check("comment ids match the raw recount", set(comments["id"]) == set(raw_comments))
check("post ids match the raw recount", set(posts["id"]) == set(raw_posts))
check("comment and post ids are unique", comments["id"].is_unique and posts["id"].is_unique)

people = set(comments["author"]) | set(posts["author"]) | set(edges["responder"]) | set(edges["replied_to"])
check("no deleted authors or bots remain", all(is_contributor(person) for person in people))
check("timestamps are inside the window", comments["created_utc"].between(START, END - 1).all())
check("no reply edge points to its own author", (edges["responder"] != edges["replied_to"]).all())
check("activity n_comments adds up to comment rows", activity["n_comments"].sum() == len(comments))
check("activity n_posts adds up to post rows", activity["n_posts"].sum() == len(posts))
check("activity n_replies_received adds up to edges", activity["n_replies_received"].sum() == len(edges))

raw_edges = 0
replies_to_others = []
for author, created, parent, _ in raw_comments.values():
    target = parent_author(parent, comment_info, post_info)
    if is_contributor(target) and target != author:
        raw_edges += 1
    if target != author:
        replies_to_others.append((author, created))
check("edge count matches the raw recount", len(edges) == raw_edges, f"{len(edges):,}")

all_activity = [(value[0], value[1]) for value in raw_comments.values()]
all_activity += [(value[0], value[1]) for value in raw_posts.values()]

check("every snapshot has labels", set(labels["snapshot_date"]) == {d.isoformat() for d in config.snapshot_dates})
for snapshot in config.snapshot_dates:
    snapshot_ts = to_timestamp(snapshot)
    observation_start = snapshot_ts - config.observation_days * 86400
    horizon_end = snapshot_ts + config.horizon_days * 86400
    counts = {}
    for author, created in replies_to_others:
        if observation_start <= created < snapshot_ts:
            counts[author] = counts.get(author, 0) + 1
    active = {author for author, count in counts.items() if count >= config.min_observation_replies}
    returned = {author for author, created in all_activity if snapshot_ts <= created < horizon_end}
    table = labels[labels["snapshot_date"] == snapshot.isoformat()]
    check(
        f"labels for {snapshot}",
        set(table["author"]) == active and set(table.loc[table["is_inactive"], "author"]) == active - returned,
        f"active={len(active):,} inactive={len(active - returned):,} split={config.split_for(snapshot)}",
    )

print(f"\nchecked at {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC. Failures: {failures or 'none'}")
sys.exit(1 if failures else 0)
