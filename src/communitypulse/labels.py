"""Create the prediction table: who was active at each snapshot, and who then went inactive.

For a snapshot time t:
  observation window = [t - observation_days, t)   features may use only this period or earlier
  inactivity window  = [t, t + horizon_days)       decides the label and must never become a feature

A contributor is active at t with at least min_observation_replies comments replying to
someone else in the observation window. The label is_inactive is True when that person has
no comments or posts at all in the inactivity window.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, timedelta

import pandas as pd

from communitypulse.config import to_timestamp


def build_labels(
    comments: pd.DataFrame,
    posts: pd.DataFrame,
    snapshot_dates: Iterable[date],
    observation_days: int,
    horizon_days: int,
    min_observation_replies: int,
    split_for,
) -> pd.DataFrame:
    """Return one row per active contributor per snapshot. Inputs hold contributors only."""
    replies = comments.loc[comments["is_reply_to_other"], ["author", "created_utc"]]
    activity = pd.concat(
        [comments[["author", "created_utc"]], posts[["author", "created_utc"]]], ignore_index=True
    )
    rows = []
    for snapshot in snapshot_dates:
        snapshot_ts = to_timestamp(snapshot)
        observation_start = to_timestamp(snapshot - timedelta(days=observation_days))
        horizon_end = to_timestamp(snapshot + timedelta(days=horizon_days))

        in_observation = replies["created_utc"].between(observation_start, snapshot_ts - 1)
        counts = replies.loc[in_observation, "author"].value_counts()
        active = counts[counts >= min_observation_replies]

        in_horizon = activity["created_utc"].between(snapshot_ts, horizon_end - 1)
        returned = set(activity.loc[in_horizon, "author"])

        rows.append(
            pd.DataFrame(
                {
                    "author": active.index.astype("str"),
                    "snapshot_date": snapshot.isoformat(),
                    "snapshot_utc": snapshot_ts,
                    "split": split_for(snapshot),
                    "n_observation_replies": active.to_numpy(dtype="int64"),
                    "is_inactive": [author not in returned for author in active.index],
                }
            )
        )
    labels = pd.concat(rows, ignore_index=True)
    return labels.sort_values(["snapshot_utc", "author"], kind="stable").reset_index(drop=True)


def summarize_labels(labels: pd.DataFrame) -> dict[str, list[dict]]:
    """Row counts and inactivity rates by snapshot and by split."""

    def table(column: str) -> list[dict]:
        grouped = labels.groupby(column, sort=True)["is_inactive"].agg(["size", "mean"]).reset_index()
        return [
            {column: row[column], "rows": int(row["size"]), "inactive_rate": round(float(row["mean"]), 4)}
            for row in grouped.to_dict("records")
        ]

    return {"by_snapshot": table("snapshot_date"), "by_split": table("split")}
