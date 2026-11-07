"""Run the Part 1 data pipeline from the raw dumps to the shared Parquet tables.

    python -m communitypulse.pipeline                 # everything
    python -m communitypulse.pipeline --skip-ingest   # reuse data/interim
    python -m communitypulse.pipeline --check         # compare local tables with the report

The report contains no timestamps, so two identical runs produce an identical file. That
is what the final reproducibility run checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from communitypulse.activity import build_user_activity
from communitypulse.clean import add_author_flags, deduplicate
from communitypulse.config import PipelineConfig, load_config
from communitypulse.ingest import run_ingest
from communitypulse.labels import build_labels, summarize_labels
from communitypulse.link_replies import add_parent_authors, build_reply_edges, parent_status_counts

# Files in data/interim that teammates also receive in the release zip.
INTERIM_TABLES = ("posts", "author_first_seen")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_raw_files(config: PipelineConfig) -> None:
    for path, expected in (
        (config.raw_comments, config.comments_sha256),
        (config.raw_posts, config.posts_sha256),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. See 'Get the data' in README.md.")
        actual = file_sha256(path)
        if actual != expected:
            raise ValueError(f"{path.name} has sha256 {actual}, expected {expected}")


def content_hash(frame: pd.DataFrame) -> str:
    """A hash of the table's values, independent of how Parquet laid out the file."""
    return hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()).hexdigest()


def table_summary(frame: pd.DataFrame) -> dict:
    return {"rows": len(frame), "content_sha256": content_hash(frame)}


def contributor_funnel(flagged: pd.DataFrame) -> dict[str, int]:
    return {
        "rows": len(flagged),
        "deleted_author": int(flagged["is_deleted_author"].sum()),
        "bot": int(flagged["is_bot"].sum()),
        "removed_text": int(flagged["is_removed_text"].sum()),
        "contributor": int(flagged["is_contributor"].sum()),
    }


def build_outputs(config: PipelineConfig) -> dict:
    # Each step replaces the previous table, so large intermediate copies are freed early.
    comments = pd.read_parquet(config.interim_dir / "comments.parquet")
    posts = pd.read_parquet(config.interim_dir / "posts.parquet")
    comments_read, posts_read = len(comments), len(posts)

    comments = add_author_flags(deduplicate(comments), "body", config.bot_accounts)
    posts = add_author_flags(deduplicate(posts), "selftext", config.bot_accounts)
    duplicates_removed = {"comments": comments_read - len(comments), "posts": posts_read - len(posts)}
    funnel = {"comments": contributor_funnel(comments), "posts": contributor_funnel(posts)}

    comments = add_parent_authors(comments, posts)
    edges = build_reply_edges(comments)
    parent_counts = parent_status_counts(comments)

    drop_flags = ["is_deleted_author", "is_bot", "is_contributor"]
    comments = comments[comments["is_contributor"]].drop(columns=drop_flags).reset_index(drop=True)
    posts = posts[posts["is_contributor"]].drop(columns=drop_flags).reset_index(drop=True)

    activity = build_user_activity(comments, posts, edges)
    labels = build_labels(
        comments,
        posts,
        config.snapshot_dates,
        config.observation_days,
        config.horizon_days,
        config.min_observation_replies,
        config.split_for,
    )

    tables = {
        "comments": comments,
        "posts": posts,
        "reply_edges": edges,
        "user_activity_monthly": activity,
        "contributor_labels": labels,
    }
    config.processed_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(config.processed_dir / f"{name}.parquet", index=False, compression="zstd")

    return {
        "duplicates_removed": duplicates_removed,
        "funnel": funnel,
        "contributor_comment_parents": parent_counts,
        "distinct_contributors": int(pd.concat([comments["author"], posts["author"]]).nunique()),
        "labels": summarize_labels(labels),
        "tables": {name: table_summary(table) for name, table in tables.items()},
    }


def check_tables(config: PipelineConfig) -> list[dict]:
    """Compare each local table with the committed report and return one result per table."""
    report = json.loads(config.report_path.read_text(encoding="utf-8"))
    results = []
    for directory, tables in (
        (config.processed_dir, report["tables"]),
        (config.interim_dir, report["interim_tables"]),
    ):
        for name, expected in tables.items():
            path = directory / f"{name}.parquet"
            rows, status = None, "MISSING"
            if path.exists():
                table = pd.read_parquet(path)
                rows = len(table)
                status = "OK" if table_summary(table) == expected else "DIFFERENT"
            results.append(
                {
                    "file": f"{directory.name}/{name}.parquet",
                    "expected_rows": expected["rows"],
                    "rows": rows,
                    "status": status,
                }
            )
    return results


def format_check_results(results: list[dict]) -> str:
    """Lay out check results as a table, ending with an overall verdict."""
    width = max(len(result["file"]) for result in results)
    lines = [f"{'File':<{width}}  {'Expected rows':>13}  {'Your rows':>9}  Result"]
    for result in results:
        rows = "-" if result["rows"] is None else f"{result['rows']:,}"
        lines.append(f"{result['file']:<{width}}  {result['expected_rows']:>13,}  {rows:>9}  {result['status']}")
    failed = sum(result["status"] != "OK" for result in results)
    lines.append("")
    if failed:
        lines.append(f"{failed} of {len(results)} files do not match the team's report.")
    else:
        lines.append(f"All {len(results)} files match the team's report.")
    return "\n".join(lines)


def run_pipeline(config: PipelineConfig, skip_ingest: bool = False) -> dict:
    verify_raw_files(config)
    report = {
        "subreddit": config.subreddit,
        "window": [config.start.isoformat(), config.end.isoformat()],
        "input_sha256": {
            config.raw_comments.name: config.comments_sha256,
            config.raw_posts.name: config.posts_sha256,
        },
    }
    if skip_ingest:
        if config.report_path.exists():
            report["ingest"] = json.loads(config.report_path.read_text(encoding="utf-8")).get("ingest")
    else:
        report["ingest"] = run_ingest(config)
    report.update(build_outputs(config))
    report["interim_tables"] = {
        name: table_summary(pd.read_parquet(config.interim_dir / f"{name}.parquet")) for name in INTERIM_TABLES
    }

    config.report_path.parent.mkdir(parents=True, exist_ok=True)
    # A fixed newline keeps the report byte-identical on Windows, macOS and Linux.
    config.report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the CommunityPulse data pipeline.")
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.toml"))
    parser.add_argument("--skip-ingest", action="store_true", help="reuse the Parquet files in data/interim")
    parser.add_argument("--check", action="store_true", help="compare local tables with the report and stop")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.check:
        results = check_tables(config)
        print(format_check_results(results))
        return 0 if all(result["status"] == "OK" for result in results) else 1
    report = run_pipeline(config, skip_ingest=args.skip_ingest)
    for name, table in report["tables"].items():
        print(f"{name}: {table['rows']:,} rows")
    print(f"report: {config.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
