"""Resolve who each comment replied to and build the reply edge list.

This runs before deleted authors and bots are dropped. Those rows are still needed to
look up a parent and to tell "the parent's author is deleted" apart from "the parent is
outside the study window".
"""

from __future__ import annotations

import pandas as pd

PARENT_FOUND = "found"
PARENT_AUTHOR_DELETED = "author_deleted"
PARENT_IS_BOT = "bot"
PARENT_OUTSIDE_WINDOW = "outside_window"


def add_parent_authors(comments: pd.DataFrame, posts: pd.DataFrame) -> pd.DataFrame:
    """Add parent_kind, parent_author, parent_status and is_reply_to_other.

    Both inputs need the flags from clean.add_author_flags. parent_author is set only when
    the parent was written by a contributor. A comment whose parent author is unknown still
    counts as a reply to someone else, because the thread shows it answered another record.
    """
    linked = comments.copy()
    kind = linked["parent_id"].str.slice(0, 3).map({"t1_": "comment", "t3_": "post"})
    parent_key = linked["parent_id"].str.slice(3)

    parents = pd.concat(
        [
            comments[["id", "author", "is_deleted_author", "is_bot"]].assign(parent_kind="comment"),
            posts[["id", "author", "is_deleted_author", "is_bot"]].assign(parent_kind="post"),
        ],
        ignore_index=True,
    ).rename(columns={"id": "parent_key", "author": "resolved_author"})

    lookup = pd.DataFrame({"parent_key": parent_key, "parent_kind": kind}, index=linked.index)
    matched = lookup.merge(parents, how="left", on=["parent_key", "parent_kind"], validate="many_to_one")
    matched.index = linked.index

    found = matched["resolved_author"].notna() | matched["is_deleted_author"].notna()
    is_deleted = matched["is_deleted_author"].eq(True)
    is_bot = matched["is_bot"].eq(True)

    status = pd.Series(PARENT_FOUND, index=linked.index, dtype="str")
    status[~found] = PARENT_OUTSIDE_WINDOW
    status[is_deleted] = PARENT_AUTHOR_DELETED
    status[is_bot] = PARENT_IS_BOT

    linked["parent_kind"] = kind
    linked["parent_status"] = status
    linked["parent_author"] = matched["resolved_author"].where(status == PARENT_FOUND)
    linked["is_reply_to_other"] = ~linked["parent_author"].eq(linked["author"]).fillna(False).astype(bool)
    return linked


def build_reply_edges(linked_comments: pd.DataFrame) -> pd.DataFrame:
    """One row per reply from one contributor to a different, known contributor."""
    usable = linked_comments[
        linked_comments["is_contributor"]
        & (linked_comments["parent_status"] == PARENT_FOUND)
        & linked_comments["is_reply_to_other"]
    ]
    edges = usable[["id", "post_id", "created_utc", "author", "parent_author", "parent_kind"]]
    return edges.rename(
        columns={"id": "comment_id", "author": "responder", "parent_author": "replied_to"}
    ).reset_index(drop=True)


def parent_status_counts(linked_comments: pd.DataFrame) -> dict[str, int]:
    contributors = linked_comments[linked_comments["is_contributor"]]
    return {key: int(value) for key, value in contributors["parent_status"].value_counts().items()}
