"""Stream the raw .zst dumps into typed Parquet files, keeping only the study window.

The dumps mix value types across years: created_utc appears as an int, a float and a
string, and some 2023 comments store parent_id as a bare base-10 integer. Everything is
normalized here so that later stages can rely on a single schema.
"""

from __future__ import annotations

import io
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Callable

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import zstandard

from communitypulse.config import PipelineConfig, to_timestamp

DELETED_AUTHOR = "[deleted]"
BATCH_ROWS = 100_000
BASE36_DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"

COMMENT_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("author", pa.string()),
        ("created_utc", pa.int64()),
        ("post_id", pa.string()),
        ("parent_id", pa.string()),
        ("body", pa.string()),
        ("score", pa.int64()),
        ("distinguished", pa.string()),
        ("retrieved_utc", pa.int64()),
    ]
)

POST_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("author", pa.string()),
        ("created_utc", pa.int64()),
        ("title", pa.string()),
        ("selftext", pa.string()),
        ("link_flair_text", pa.string()),
        ("num_comments", pa.int64()),
        ("score", pa.int64()),
        ("distinguished", pa.string()),
        ("retrieved_utc", pa.int64()),
    ]
)


def parse_int(value: object) -> int | None:
    """Convert an int, float or numeric string to int. Blank values become None."""
    if value is None or value == "":
        return None
    return int(float(value))


def to_base36(number: int) -> str:
    if number < 0:
        raise ValueError(f"cannot convert a negative id: {number}")
    digits = ""
    while number:
        number, remainder = divmod(number, 36)
        digits = BASE36_DIGITS[remainder] + digits
    return digits or "0"


def normalize_parent_id(value: object) -> str | None:
    """Return the parent id as t1_<comment> or t3_<post>.

    An integer parent_id is the base-10 form of a comment id. Every one of the 136 such
    values in the dump matched an existing comment id after conversion to base 36.
    """
    if value is None or value == "":
        return None
    if isinstance(value, int):
        return f"t1_{to_base36(value)}"
    if isinstance(value, str) and value[:3] in ("t1_", "t3_"):
        return value
    raise ValueError(f"unrecognized parent_id: {value!r}")


def normalize_comment(row: dict) -> dict:
    link_id = row.get("link_id") or ""
    return {
        "id": row["id"],
        "author": row.get("author"),
        "created_utc": parse_int(row["created_utc"]),
        "post_id": link_id.removeprefix("t3_") or None,
        "parent_id": normalize_parent_id(row.get("parent_id")),
        "body": row.get("body"),
        "score": parse_int(row.get("score")),
        "distinguished": row.get("distinguished"),
        "retrieved_utc": parse_int(row.get("retrieved_on") or row.get("retrieved_utc")),
    }


def normalize_post(row: dict) -> dict:
    return {
        "id": row["id"],
        "author": row.get("author"),
        "created_utc": parse_int(row["created_utc"]),
        "title": row.get("title"),
        "selftext": row.get("selftext"),
        "link_flair_text": row.get("link_flair_text"),
        "num_comments": parse_int(row.get("num_comments")),
        "score": parse_int(row.get("score")),
        "distinguished": row.get("distinguished"),
        "retrieved_utc": parse_int(row.get("retrieved_on") or row.get("retrieved_utc")),
    }


def read_zst_records(path: Path) -> Iterator[dict]:
    """Yield one JSON record per line without decompressing the whole file to disk."""
    decompressor = zstandard.ZstdDecompressor(max_window_size=2**31)
    with open(path, "rb") as raw:
        with decompressor.stream_reader(raw) as stream:
            for line in io.BufferedReader(stream):
                yield json.loads(line)


def ingest_records(
    records: Iterable[dict],
    normalize: Callable[[dict], dict],
    schema: pa.Schema,
    out_path: Path,
    start_ts: int,
    end_ts: int,
    first_seen: dict[str, int],
) -> dict:
    """Write the in-window rows to Parquet and record each author's earliest activity.

    first_seen covers all of history, including years before the study window, so that
    long-standing contributors are not mistaken for new ones in the early snapshots.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_name(out_path.name + ".part")
    rows_read = rows_kept = 0
    batch: list[dict] = []
    with pq.ParquetWriter(partial, schema, compression="zstd") as writer:
        for record in records:
            rows_read += 1
            row = normalize(record)
            author, created = row["author"], row["created_utc"]
            if author and author != DELETED_AUTHOR:
                first_seen[author] = min(created, first_seen.get(author, created))
            if start_ts <= created < end_ts:
                rows_kept += 1
                batch.append(row)
                if len(batch) >= BATCH_ROWS:
                    writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                    batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=schema))
    partial.replace(out_path)
    return {"rows_read": rows_read, "rows_in_window": rows_kept}


def run_ingest(config: PipelineConfig) -> dict:
    start_ts, end_ts = to_timestamp(config.start), to_timestamp(config.end)
    first_seen: dict[str, int] = {}
    stats = {
        "comments": ingest_records(
            read_zst_records(config.raw_comments),
            normalize_comment,
            COMMENT_SCHEMA,
            config.interim_dir / "comments.parquet",
            start_ts,
            end_ts,
            first_seen,
        ),
        "posts": ingest_records(
            read_zst_records(config.raw_posts),
            normalize_post,
            POST_SCHEMA,
            config.interim_dir / "posts.parquet",
            start_ts,
            end_ts,
            first_seen,
        ),
    }
    authors = pd.DataFrame(
        sorted(first_seen.items()), columns=["author", "first_seen_utc"]
    )
    authors.to_parquet(config.interim_dir / "author_first_seen.parquet", index=False)
    return stats
