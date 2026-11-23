"""Monthly activity totals for the dashboard (Part 5).

Reads two Part 1 tables, which contain usernames and stay out of Git:
    data/processed/user_activity_monthly.parquet   one row per contributor per month
    data/interim/author_first_seen.parquet         when each person first appeared

Writes reports/activity_monthly.json, which holds only counts per month, so it is
safe to commit. Run from the project folder:
    python dashboard/build_activity_summary.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ACTIVITY = ROOT / "data" / "processed" / "user_activity_monthly.parquet"
FIRST_SEEN = ROOT / "data" / "interim" / "author_first_seen.parquet"
PIPELINE_REPORT = ROOT / "reports" / "pipeline_report.json"
OUTPUT = ROOT / "reports" / "activity_monthly.json"


def main():
    activity = pd.read_parquet(ACTIVITY)
    first_seen = pd.read_parquet(FIRST_SEEN)

    # Turn each person's first-seen timestamp into a "YYYY-MM" month, so it can be
    # compared with the month column of the activity table.
    first_seen["first_month"] = (
        pd.to_datetime(first_seen["first_seen_utc"], unit="s").dt.strftime("%Y-%m"))
    activity = activity.merge(first_seen[["author", "first_month"]], on="author", how="left")

    # A contributor is "new" in the month they first appeared anywhere in the
    # subreddit's history (back to 2009), not just in our 2020-2023 window.
    activity["is_new"] = activity["month"] == activity["first_month"]
    # A "helper" is someone who replied to another person at least once that month.
    activity["is_helper"] = activity["n_replies_to_others"] > 0

    # One row per month. Every column is a total, so no usernames survive this step.
    monthly = activity.groupby("month").agg(
        posts=("n_posts", "sum"),
        comments=("n_comments", "sum"),
        replies_to_others=("n_replies_to_others", "sum"),
        contributors=("author", "nunique"),
        helpers=("is_helper", "sum"),
        new_contributors=("is_new", "sum"),
    ).reset_index()

    check_totals(monthly)
    rows = monthly.to_dict(orient="records")
    # Convert numpy integers to plain ints so json can write them.
    rows = [{k: (v if k == "month" else int(v)) for k, v in row.items()} for row in rows]
    OUTPUT.write_text(json.dumps({
        "source": "data/processed/user_activity_monthly.parquet, data/interim/author_first_seen.parquet",
        "note": "Counts per month for contributors after removing bots and deleted authors. "
                "new_contributors = first activity in the subreddit's whole history that month. "
                "helpers = contributors with at least one reply to someone else that month.",
        "months": rows,
    }, indent=2) + "\n")
    print(f"Wrote {OUTPUT.relative_to(ROOT)}: {len(rows)} months")


def check_totals(monthly):
    """Stop if our totals disagree with Part 1's report, or if a name could leak."""
    report = json.loads(PIPELINE_REPORT.read_text())
    expected_comments = report["tables"]["comments"]["rows"]
    expected_posts = report["tables"]["posts"]["rows"]
    if monthly["comments"].sum() != expected_comments:
        raise SystemExit(f"Comment total {monthly['comments'].sum()} != {expected_comments}")
    if monthly["posts"].sum() != expected_posts:
        raise SystemExit(f"Post total {monthly['posts'].sum()} != {expected_posts}")
    if "author" in monthly.columns:
        raise SystemExit("The output still has an author column")


if __name__ == "__main__":
    main()
