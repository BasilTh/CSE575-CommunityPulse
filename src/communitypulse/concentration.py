"""How concentrated answering is within each topic, and whether a topic relies on few people.

A direct answer is a top-level comment on a question by someone other than the asker. Windows
match the labels: for snapshot t, the window is [t - observation_days, t), and answers and
comments are counted by their own created_utc, questions by the post's created_utc.

"Relies on few people" compares a topic's top-k answer share with a null model: the same number
of answers drawn at random, without replacement, from all direct answers in that window. That
adjusts for topic size, since a small topic has a high top-k share by chance alone.

Fragility looks at what happened after the snapshot, so it is for analysis only and must never
become a feature.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from communitypulse.topics import OTHER, TopicConfig

DAY = 86400


# ---- Concentration measures ----


def _values(counts) -> np.ndarray:
    return np.asarray(counts, dtype="float64").ravel()


def gini(counts) -> float:
    """Gini coefficient over the given people, zeros included. nan when nobody has a count."""
    x = np.sort(_values(counts))
    n, total = len(x), x.sum()
    if n == 0 or total == 0:
        return float("nan")
    ranks = np.arange(1, n + 1)
    return float(2 * (ranks * x).sum() / (n * total) - (n + 1) / n)


def hhi(counts) -> float:
    """Herfindahl-Hirschman index: the sum of squared shares. 1/n for n equal people."""
    x = _values(counts)
    total = x.sum()
    return float(((x / total) ** 2).sum()) if total > 0 else float("nan")


def _check_k(k: int) -> None:
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")


def top_k_share(counts, k: int) -> float:
    """Share held by the k largest. 1.0 when there are k people or fewer."""
    _check_k(k)
    x = np.sort(_values(counts))[::-1]
    total = x.sum()
    return float(x[:k].sum() / total) if total > 0 else float("nan")


def top_fraction_share(counts, fraction: float) -> float:
    """Share held by the top fraction of people, with at least one person."""
    n_people = len(_values(counts))
    return top_k_share(counts, max(1, math.ceil(fraction * n_people)))


def n_for_share(counts, share: float = 0.5) -> int:
    """The fewest people who together hold at least `share` of the total."""
    if not 0 < share <= 1:
        raise ValueError(f"share must be in (0, 1], got {share}")
    x = np.sort(_values(counts))[::-1]
    total = x.sum()
    if total == 0:
        return 0
    return int(np.searchsorted(np.cumsum(x), share * total, side="left") + 1)


def concentration(counts, top_k: int = 10) -> dict:
    x = _values(counts)
    return {
        "n_people": int((x > 0).sum()),
        "n_total": int(x.sum()),
        "top10_share": top_k_share(x, top_k),
        "top1pct_share": top_fraction_share(x, 0.01),
        "n_for_half": n_for_share(x, 0.5),
        "gini": gini(x),
        "hhi": hhi(x),
    }


# ---- Answers and threads ----


def _questions(post_topics: pd.DataFrame) -> pd.DataFrame:
    rows = post_topics.loc[post_topics["is_question"], ["post_id", "primary_topic"]]
    return rows.rename(columns={"primary_topic": "topic"})


def direct_answers(comments: pd.DataFrame, post_topics: pd.DataFrame) -> pd.DataFrame:
    """Top-level comments on questions by someone other than the asker, with the question's topic."""
    top_level = comments.loc[
        (comments["parent_kind"] == "post") & comments["is_reply_to_other"], ["author", "created_utc", "post_id"]
    ]
    return top_level.merge(_questions(post_topics), on="post_id", how="inner").reset_index(drop=True)


def thread_comments(comments: pd.DataFrame, post_topics: pd.DataFrame, posts: pd.DataFrame) -> pd.DataFrame:
    """Every comment in a question thread except the asker's own, with the question's topic.

    `posts` supplies the asker (columns id, author), because post_topics holds no usernames.
    """
    askers = posts[["id", "author"]].rename(columns={"id": "post_id", "author": "asker"})
    rows = comments[["author", "created_utc", "post_id"]].merge(_questions(post_topics), on="post_id", how="inner")
    rows = rows.merge(askers, on="post_id", how="left")
    return rows.loc[rows["author"] != rows["asker"], ["author", "created_utc", "post_id", "topic"]].reset_index(drop=True)


def multi_label_counts(questions: pd.DataFrame, answers: pd.DataFrame, names, top_k: int) -> pd.DataFrame:
    """Questions, answerers and top-k share per topic when a question counts for every topic it matched.

    A question with no match counts as other. Counts overlap across topics.
    """
    topics = questions["matched_topics"].where(questions["matched_topics"] != "", OTHER).str.split("|")
    exploded = questions[["post_id"]].assign(topic=topics).explode("topic")
    by_topic = answers[["author", "post_id"]].merge(exploded, on="post_id")
    rows = []
    for topic in names:
        stats = concentration(by_topic.loc[by_topic["topic"] == topic, "author"].value_counts().to_numpy(), top_k)
        rows.append({"topic": topic, "questions": int((exploded["topic"] == topic).sum()),
                     "answerers": stats["n_people"], "top10_share": stats["top10_share"]})
    return pd.DataFrame(rows)


# ---- Null model ----


def null_top_k_shares(pool_codes: np.ndarray, n: int, k: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    """Top-k share of n answers drawn without replacement from the pool, once per draw."""
    _check_k(k)
    pool_codes = np.asarray(pool_codes)
    if n == 0:
        return np.full(draws, np.nan)
    if n > len(pool_codes):
        raise ValueError(f"cannot draw {n} answers from a pool of {len(pool_codes)}")
    shares = np.empty(draws)
    for draw in range(draws):
        counts = np.bincount(pool_codes[rng.choice(len(pool_codes), size=n, replace=False)])
        top = np.partition(counts, -k)[-k:] if len(counts) > k else counts
        shares[draw] = top.sum() / n
    return shares


# ---- Quarterly statistics ----


def _in_window(frame: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    return frame[(frame["created_utc"] >= start) & (frame["created_utc"] < end)]


def _topic_row(topic, questions, answered, answers, threads, pool_codes, config, rng) -> dict:
    asked = questions[questions["primary_topic"] == topic]
    unanswered = int((~asked["post_id"].isin(answered)).sum())
    counts = answers.loc[answers["topic"] == topic, "author"].value_counts().to_numpy()
    stats = concentration(counts, config.top_k)
    has_answers = stats["n_total"] > 0
    null = null_top_k_shares(pool_codes, stats["n_total"], config.top_k, config.null_draws, rng)
    null_mean = float(null.mean()) if has_answers else float("nan")
    null_p95 = float(np.quantile(null, config.null_quantile)) if has_answers else float("nan")
    return {
        "topic": topic,
        "n_questions": len(asked),
        "n_unanswered": unanswered,
        "unanswered_rate": unanswered / len(asked) if len(asked) else float("nan"),
        "n_direct_answers": stats["n_total"],
        "n_answerers": stats["n_people"],
        "n_thread_contributors": int(threads.loc[threads["topic"] == topic, "author"].nunique()),
        "top10_share": stats["top10_share"],
        "top1pct_share": stats["top1pct_share"],
        "n_for_half": stats["n_for_half"],
        "gini": stats["gini"],
        "hhi": stats["hhi"],
        "null_top10_mean": null_mean,
        "null_top10_p95": null_p95,
        "flagged": bool(has_answers and stats["top10_share"] > null_p95),
    }


def quarterly_topic_stats(
    post_topics: pd.DataFrame,
    answers: pd.DataFrame,
    threads: pd.DataFrame,
    snapshots: pd.DataFrame,
    observation_days: int,
    config: TopicConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """One row per snapshot and topic (including other). `snapshots` has snapshot_date, snapshot_utc, split."""
    questions = post_topics.loc[post_topics["is_question"], ["post_id", "created_utc", "primary_topic"]]
    answered = pd.Index(answers["post_id"].unique())
    rows = []
    for snapshot in snapshots.sort_values("snapshot_utc").itertuples(index=False):
        start, end = snapshot.snapshot_utc - observation_days * DAY, snapshot.snapshot_utc
        window_answers = _in_window(answers, start, end)
        pool_codes = pd.factorize(window_answers["author"], sort=True)[0]
        window = (_in_window(questions, start, end), answered, window_answers, _in_window(threads, start, end))
        for topic in config.names:
            row = _topic_row(topic, *window, pool_codes, config, rng)
            rows.append({"snapshot_date": snapshot.snapshot_date, "snapshot_utc": int(snapshot.snapshot_utc),
                         "split": snapshot.split, **row})
    return pd.DataFrame(rows)


def relies_on_few(quarterly: pd.DataFrame, config: TopicConfig) -> pd.DataFrame:
    """A topic relies on few people if at least min_flagged_share of its eligible quarters are flagged."""
    rows = []
    for topic in config.names:
        own = quarterly[quarterly["topic"] == topic]
        eligible = own[own["n_direct_answers"] >= config.min_quarter_answers]
        flagged = int(eligible["flagged"].sum())
        share = flagged / len(eligible) if len(eligible) else float("nan")
        rows.append(
            {
                "topic": topic,
                "quarters_eligible": len(eligible),
                "quarters_flagged": flagged,
                "flagged_share": share,
                "relies_on_few": bool(len(eligible) and share >= config.min_flagged_share),
            }
        )
    return pd.DataFrame(rows)


# ---- Fragility (analysis only) ----


def returned_authors(comments: pd.DataFrame, posts: pd.DataFrame, start_utc: int, end_utc: int) -> set[str]:
    """Everyone with a comment or post in [start_utc, end_utc).

    ANALYSIS ONLY. Called with a window after the snapshot, this is the label definition and
    uses the future. Never build a feature from it.
    """
    commenters = _in_window(comments, start_utc, end_utc)["author"]
    posters = _in_window(posts, start_utc, end_utc)["author"]
    return set(commenters) | set(posters)


def _fragility_row(window_answers: pd.DataFrame, inactive: pd.Series, returned: set[str], top_k: int) -> dict:
    counts = window_answers["author"].value_counts()
    ordered = counts.rename("n").reset_index().sort_values(["n", "author"], ascending=[False, True], kind="stable")
    top = inactive.reindex(ordered["author"].head(top_k)).dropna()
    labelled = inactive.reindex(counts.index).dropna()
    leavers = ~window_answers["author"].isin(returned)
    return {
        "top10_inactive_rate": float(top.astype(bool).mean()) if len(top) else float("nan"),
        "labelled_answerer_inactive_rate": float(labelled.astype(bool).mean()) if len(labelled) else float("nan"),
        "answer_share_from_leavers": float(leavers.mean()) if len(window_answers) else float("nan"),
    }


FRAGILITY_COLUMNS = ["top10_inactive_rate", "labelled_answerer_inactive_rate", "answer_share_from_leavers"]


def add_fragility(
    quarterly: pd.DataFrame,
    answers: pd.DataFrame,
    labels: pd.DataFrame,
    comments: pd.DataFrame,
    posts: pd.DataFrame,
    horizon_days: int,
    top_k: int,
    observation_days: int = 90,
) -> pd.DataFrame:
    """Add fragility columns to the quarterly table. Test-split rows stay NaN (data-contract rule 4)."""
    values = {}
    for snapshot_utc, split in quarterly[["snapshot_utc", "split"]].drop_duplicates().itertuples(index=False):
        if split == "test":
            continue
        window = _in_window(answers, snapshot_utc - observation_days * DAY, snapshot_utc)
        at_snapshot = labels[labels["snapshot_utc"] == snapshot_utc]
        inactive = at_snapshot.set_index("author")["is_inactive"].astype("object")
        returned = returned_authors(comments, posts, snapshot_utc, snapshot_utc + horizon_days * DAY)
        for topic, topic_answers in window.groupby("topic", sort=False):
            values[(snapshot_utc, topic)] = _fragility_row(topic_answers, inactive, returned, top_k)
    rows = [values.get(key, {}) for key in zip(quarterly["snapshot_utc"], quarterly["topic"])]
    extra = pd.DataFrame(rows, index=quarterly.index).reindex(columns=FRAGILITY_COLUMNS).astype("float64")
    return pd.concat([quarterly.drop(columns=FRAGILITY_COLUMNS, errors="ignore"), extra], axis=1)
