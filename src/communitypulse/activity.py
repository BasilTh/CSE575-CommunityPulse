"""Build the temporal user-history table: one row per contributor per active month."""

from __future__ import annotations

import pandas as pd

COUNT_COLUMNS = [
    "n_comments",
    "n_replies_to_others",
    "n_threads",
    "n_posts",
    "n_replies_received",
    "n_partners",
]


def _month(timestamps: pd.Series) -> pd.Series:
    return pd.to_datetime(timestamps, unit="s", utc=True).dt.strftime("%Y-%m")


def build_user_activity(
    comments: pd.DataFrame, posts: pd.DataFrame, edges: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate contributor activity by calendar month. Months with no activity have no row."""
    by_comment = (
        comments.assign(month=_month(comments["created_utc"]))
        .groupby(["author", "month"])
        .agg(
            n_comments=("id", "size"),
            n_replies_to_others=("is_reply_to_other", "sum"),
            n_threads=("post_id", "nunique"),
        )
    )
    by_post = (
        posts.assign(month=_month(posts["created_utc"]))
        .groupby(["author", "month"])
        .agg(n_posts=("id", "size"))
    )
    edge_months = edges.assign(month=_month(edges["created_utc"]))
    received = edge_months.groupby(["replied_to", "month"]).agg(n_replies_received=("comment_id", "size"))
    received.index = received.index.set_names(["author", "month"])
    both_directions = pd.concat(
        [
            edge_months[["responder", "replied_to", "month"]].set_axis(["author", "partner", "month"], axis=1),
            edge_months[["replied_to", "responder", "month"]].set_axis(["author", "partner", "month"], axis=1),
        ],
        ignore_index=True,
    )
    partners = both_directions.groupby(["author", "month"]).agg(n_partners=("partner", "nunique"))

    activity = by_comment.join([by_post, received, partners], how="outer").fillna(0)
    activity = activity[COUNT_COLUMNS].astype("int64")
    return activity.reset_index().sort_values(["author", "month"], kind="stable").reset_index(drop=True)
