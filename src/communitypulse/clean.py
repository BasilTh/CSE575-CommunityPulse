"""Remove duplicate records and flag rows from deleted authors and bots."""

from __future__ import annotations

from collections.abc import Collection

import pandas as pd

from communitypulse.ingest import DELETED_AUTHOR

REMOVED_TEXT = ("[removed]", "[deleted]")


def deduplicate(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the most recently retrieved copy of each id and return rows in time order."""
    newest_last = frame.sort_values(["id", "retrieved_utc"], kind="stable", na_position="first")
    unique = newest_last.drop_duplicates("id", keep="last")
    return unique.sort_values(["created_utc", "id"], kind="stable").reset_index(drop=True)


def add_author_flags(
    frame: pd.DataFrame, text_column: str, bot_accounts: Collection[str]
) -> pd.DataFrame:
    """Add is_deleted_author, is_bot, is_removed_text and is_contributor.

    bot_accounts must be casefolded. Matching uses a reviewed list of names because volume
    is not a usable signal here: the most active accounts include prolific human helpers.
    """
    flagged = frame.copy()
    flagged["is_deleted_author"] = flagged["author"].isna() | (flagged["author"] == DELETED_AUTHOR)
    flagged["is_bot"] = flagged["author"].str.casefold().isin(bot_accounts).fillna(False).astype(bool)
    flagged["is_removed_text"] = flagged[text_column].isin(REMOVED_TEXT)
    flagged["is_contributor"] = ~(flagged["is_deleted_author"] | flagged["is_bot"])
    return flagged
