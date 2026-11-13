"""Individual activity features for each row of the prediction table.

For a snapshot time t, every feature uses only rows with created_utc < t:
  observation window = [t - observation_days, t)
  previous window    = [t - 2 * observation_days, t - observation_days), for change in activity

The tables are filtered by exact timestamp rather than read from user_activity_monthly, because
a month's row can include activity after a snapshot that falls inside that month.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DAY = 86400
RECENT_DAYS = 30

FEATURE_GROUPS = {
    "frequency": ["n_comments", "n_posts", "n_replies_to_others", "n_threads", "n_active_days"],
    "recency": ["days_since_last", "max_gap_days"],
    "change": ["recent_share", "change_vs_previous"],
    "replies_received": ["n_replies_received", "n_partners"],
    "tenure": ["tenure_days"],
}
FEATURE_COLUMNS = [column for columns in FEATURE_GROUPS.values() for column in columns]
KEY_COLUMNS = ["author", "snapshot_date", "snapshot_utc", "split", "is_inactive"]


def _in_window(frame: pd.DataFrame, start: int, end: int, column: str = "created_utc") -> pd.DataFrame:
    return frame[(frame[column] >= start) & (frame[column] < end)]


def _features_at(
    snapshot_utc: int,
    authors: pd.Index,
    comments: pd.DataFrame,
    posts: pd.DataFrame,
    edges: pd.DataFrame,
    first_seen: pd.Series,
    observation_days: int,
    data_start_utc: int,
) -> pd.DataFrame:
    start = snapshot_utc - observation_days * DAY
    c = _in_window(comments, start, snapshot_utc)
    c = c[c["author"].isin(authors)]
    p = _in_window(posts, start, snapshot_utc)
    p = p[p["author"].isin(authors)]
    e = _in_window(edges, start, snapshot_utc)

    by_author = c.groupby("author")
    out = pd.DataFrame(index=authors)
    out["n_comments"] = by_author.size()
    out["n_replies_to_others"] = by_author["is_reply_to_other"].sum()
    out["n_threads"] = by_author["post_id"].nunique()
    out["n_posts"] = p.groupby("author").size()

    times = pd.concat([c[["author", "created_utc"]], p[["author", "created_utc"]]], ignore_index=True)
    out["n_active_days"] = (times["created_utc"] // DAY).groupby(times["author"]).nunique()
    last = times.groupby("author")["created_utc"].max()
    out["days_since_last"] = (snapshot_utc - last) / DAY
    ordered = times.sort_values(["author", "created_utc"], kind="stable")
    internal_gap = ordered.groupby("author")["created_utc"].diff().groupby(ordered["author"]).max()
    out["max_gap_days"] = np.maximum(internal_gap.reindex(authors).fillna(0), snapshot_utc - last) / DAY

    n_events = out["n_comments"].fillna(0) + out["n_posts"].fillna(0)
    recent = times[times["created_utc"] >= snapshot_utc - RECENT_DAYS * DAY].groupby("author").size()
    out["recent_share"] = recent.reindex(authors).fillna(0) / n_events

    previous_start = start - observation_days * DAY
    if previous_start < data_start_utc:
        # The previous window starts before the data does, so a count of zero would be wrong.
        out["change_vs_previous"] = np.nan
    else:
        previous = pd.concat(
            [_in_window(comments, previous_start, start)["author"], _in_window(posts, previous_start, start)["author"]]
        ).value_counts()
        out["change_vs_previous"] = np.log1p(n_events) - np.log1p(previous.reindex(authors).fillna(0))

    received = e[e["replied_to"].isin(authors)]
    out["n_replies_received"] = received.groupby("replied_to").size()
    sent = e[e["responder"].isin(authors)]
    both_directions = pd.concat(
        [
            sent[["responder", "replied_to"]].set_axis(["author", "partner"], axis=1),
            received[["replied_to", "responder"]].set_axis(["author", "partner"], axis=1),
        ],
        ignore_index=True,
    )
    out["n_partners"] = both_directions.groupby("author")["partner"].nunique()
    out["tenure_days"] = (snapshot_utc - first_seen.reindex(authors)) / DAY

    counts = FEATURE_GROUPS["frequency"] + FEATURE_GROUPS["replies_received"]
    out[counts] = out[counts].fillna(0).astype("int64")
    out.index.name = "author"
    return out.reset_index().assign(snapshot_utc=snapshot_utc)


def build_individual_features(
    labels: pd.DataFrame,
    comments: pd.DataFrame,
    posts: pd.DataFrame,
    edges: pd.DataFrame,
    first_seen: pd.DataFrame,
    observation_days: int,
    data_start_utc: int,
) -> pd.DataFrame:
    """Return the label table's keys and label with one column per individual feature."""
    first_seen_utc = first_seen.set_index("author")["first_seen_utc"]
    parts = [
        _features_at(
            int(snapshot_utc), pd.Index(group["author"].unique()), comments, posts, edges,
            first_seen_utc, observation_days, data_start_utc,
        )
        for snapshot_utc, group in labels.groupby("snapshot_utc", sort=True)
    ]
    features = pd.concat(parts, ignore_index=True)
    table = labels[KEY_COLUMNS].merge(features, on=["author", "snapshot_utc"], how="left", validate="one_to_one")
    return table[KEY_COLUMNS + FEATURE_COLUMNS]
