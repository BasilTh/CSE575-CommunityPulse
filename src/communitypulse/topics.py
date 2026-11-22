"""Assign each post a topic from keyword patterns in its title, flair and body.

Every post gets one primary topic: the topic with the highest score, where

    score = title_weight * matches in title and flair + min(matches in body, body_match_cap)

A tie goes to the topic listed first in configs/topics.toml, and a score of 0 means "other".
Every topic with a match is kept in `matched_topics`, so multi-label views stay possible.

Only text present when the post was made is used. `score`, `num_comments`, `retrieved_utc`
and the flair-derived `post_type` never decide a topic.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

OTHER = "other"
UNKNOWN = "unknown"
REMOVED_MARKERS = frozenset({"[removed]", "[deleted]"})
URL_PATTERN = r"https?://\S+"
USER_MENTION = re.compile(r"(?<!\w)/?u/[\w-]+", flags=re.IGNORECASE)
NO_FLAIR = "none"
OTHER_FLAIR = "other_flair"


@dataclass(frozen=True)
class Topic:
    name: str
    label: str
    patterns: tuple[str, ...]
    case_sensitive: tuple[str, ...]
    examples: tuple[str, ...]

    @property
    def insensitive_regex(self) -> str | None:
        return _join(self.patterns)

    @property
    def sensitive_regex(self) -> str | None:
        return _join(self.case_sensitive)


@dataclass(frozen=True)
class TopicConfig:
    topics: tuple[Topic, ...]
    title_weight: int
    body_match_cap: int
    non_question_types: frozenset[str]
    flair_types: Mapping[str, str]
    per_topic: int
    seed: int
    dev_seed: int
    excerpt_chars: int
    top_k: int
    null_draws: int
    null_quantile: float
    min_quarter_answers: int
    min_flagged_share: float
    planned_min_flagged_share: float | None = None
    patterns_frozen: bool = False
    dev_changes: tuple[str, ...] = ()

    @property
    def topic_names(self) -> tuple[str, ...]:
        return tuple(topic.name for topic in self.topics)

    @property
    def names(self) -> tuple[str, ...]:
        """Topic names in precedence order, then "other"."""
        return (*self.topic_names, OTHER)


def _join(patterns: Sequence[str]) -> str | None:
    return "|".join(f"(?:{pattern})" for pattern in patterns) if patterns else None


def _topic_from(entry: Mapping) -> Topic:
    topic = Topic(
        name=entry["name"],
        label=entry["label"],
        patterns=tuple(entry["patterns"]),
        case_sensitive=tuple(entry.get("case_sensitive", ())),
        examples=tuple(entry.get("examples", ())),
    )
    for pattern in (*topic.patterns, *topic.case_sensitive):
        try:
            re.compile(pattern)
        except re.error as error:
            raise ValueError(f"topic {topic.name}: invalid pattern {pattern!r}: {error}") from error
    return topic


def load_topic_config(path: Path) -> TopicConfig:
    """Read configs/topics.toml. Names must be unique, "other" is reserved, patterns must compile."""
    settings = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    topics = tuple(_topic_from(entry) for entry in settings["topics"])
    names = [topic.name for topic in topics]
    if len(set(names)) != len(names):
        raise ValueError(f"topic names must be unique: {names}")
    if OTHER in names or UNKNOWN in names:
        raise ValueError(f'"{OTHER}" and "{UNKNOWN}" are reserved and cannot be topic names')
    classify, validation, reliance = settings["classify"], settings["validation"], settings["reliance"]
    dev_pass = settings.get("dev_pass", {})
    return TopicConfig(
        topics=topics,
        title_weight=classify["title_weight"],
        body_match_cap=classify["body_match_cap"],
        non_question_types=frozenset(classify["non_question_types"]),
        flair_types=dict(settings["flair_types"]),
        per_topic=validation["per_topic"],
        seed=validation["seed"],
        dev_seed=validation["dev_seed"],
        excerpt_chars=validation["excerpt_chars"],
        top_k=reliance["top_k"],
        null_draws=reliance["null_draws"],
        null_quantile=reliance["null_quantile"],
        min_quarter_answers=reliance["min_quarter_answers"],
        min_flagged_share=reliance["min_flagged_share"],
        planned_min_flagged_share=reliance.get("planned_min_flagged_share"),
        patterns_frozen=bool(dev_pass.get("patterns_frozen", False)),
        dev_changes=tuple(dev_pass.get("changes", ())),
    )


# ---- Classification ----


def normalize_flair(flair: pd.Series, flair_types: Mapping[str, str]) -> pd.Series:
    """Map raw flair text to a post_type: a known type, "other_flair", or "none" when missing."""
    normalized = flair.fillna("").astype("str").str.split().str.join(" ").str.casefold()
    mapped = normalized.map(flair_types).fillna(OTHER_FLAIR)
    return mapped.where(normalized != "", NO_FLAIR).astype("str")


def is_removed(selftext: pd.Series) -> pd.Series:
    return selftext.fillna("").str.strip().isin(REMOVED_MARKERS)


def clean_body(selftext: pd.Series) -> pd.Series:
    """Removed or missing bodies become "", and URLs are stripped so domains don't count as topics."""
    text = selftext.fillna("").astype("str")
    text = text.where(~is_removed(text), "")
    return text.str.replace(URL_PATTERN, " ", regex=True)


def _count(text: pd.Series, topic: Topic) -> pd.Series:
    total = pd.Series(0, index=text.index, dtype="int64")
    if topic.insensitive_regex:
        total = total + text.str.count(topic.insensitive_regex, flags=re.IGNORECASE).astype("int64")
    if topic.sensitive_regex:
        total = total + text.str.count(topic.sensitive_regex).astype("int64")
    return total


def topic_scores(titles: pd.Series, bodies: pd.Series, config: TopicConfig) -> pd.DataFrame:
    """One int64 column per topic, in config order. `titles` should already include flair text."""
    titles = titles.fillna("").astype("str")
    bodies = bodies.fillna("").astype("str")
    columns = {
        topic.name: config.title_weight * _count(titles, topic)
        + _count(bodies, topic).clip(upper=config.body_match_cap)
        for topic in config.topics
    }
    return pd.DataFrame(columns, index=titles.index).astype("int64")


def primary_topics(scores: pd.DataFrame) -> pd.Series:
    """Highest-scoring topic; idxmax keeps the first column on ties. All-zero rows are "other"."""
    best = scores.idxmax(axis=1)
    return best.where(scores.max(axis=1) > 0, OTHER).astype("str")


def matched_topic_lists(scores: pd.DataFrame) -> pd.Series:
    hits = scores.to_numpy() > 0
    names = list(scores.columns)
    joined = ["|".join(name for name, hit in zip(names, row) if hit) for row in hits]
    return pd.Series(joined, index=scores.index, dtype="str")


def title_with_flair(posts: pd.DataFrame) -> pd.Series:
    flair = posts["link_flair_text"].fillna("").astype("str")
    return (posts["title"].fillna("").astype("str") + " " + flair).str.strip()


def question_mask(posts: pd.DataFrame, post_type: pd.Series, config: TopicConfig, bot_accounts: frozenset[str]) -> pd.Series:
    """Questions: not by a bot, not moderator-distinguished, and not a resource or tutorial post."""
    is_bot = posts["author"].fillna("").astype("str").str.casefold().isin(bot_accounts)
    is_mod = posts["distinguished"].fillna("").astype("str").eq("moderator")
    sharing = post_type.isin(config.non_question_types)
    return ~is_bot & ~is_mod & ~sharing


def assign_topics(posts: pd.DataFrame, config: TopicConfig, bot_accounts: frozenset[str]) -> pd.DataFrame:
    """The post_topics table: one row per post, no author or text columns."""
    post_type = normalize_flair(posts["link_flair_text"], config.flair_types)
    scores = topic_scores(title_with_flair(posts), clean_body(posts["selftext"]), config)
    matched = matched_topic_lists(scores)
    table = pd.DataFrame(
        {
            "post_id": posts["id"].astype("str"),
            "created_utc": posts["created_utc"].astype("int64"),
            "is_question": question_mask(posts, post_type, config, bot_accounts).astype("bool"),
            "post_type": post_type,
            "body_removed": is_removed(posts["selftext"]).astype("bool"),
            "primary_topic": primary_topics(scores),
            "matched_topics": matched,
            "n_matched_topics": (scores > 0).sum(axis=1).astype("int64"),
        },
        index=posts.index,
    )
    score_columns = scores.add_prefix("score_")
    return pd.concat([table, score_columns], axis=1).reset_index(drop=True)


# ---- Validation sample ----

SAMPLE_COLUMNS = ["post_id", "month", "title", "flair", "body_excerpt", "human_topic", "notes"]


def mask_users(text: pd.Series) -> pd.Series:
    return text.str.replace(USER_MENTION, "u/[user]", regex=True)


def body_excerpt(selftext: pd.Series, max_chars: int) -> pd.Series:
    text = selftext.fillna("").astype("str")
    collapsed = mask_users(text.str.split().str.join(" "))
    excerpt = collapsed.str.slice(0, max_chars)
    return excerpt.where(~is_removed(text), "(body removed)")


def validation_sample(post_topics: pd.DataFrame, posts: pd.DataFrame, config: TopicConfig, seed: int) -> pd.DataFrame:
    """Up to `per_topic` questions per predicted topic, shuffled, with no author and no prediction."""
    questions = post_topics.loc[post_topics["is_question"], ["post_id", "primary_topic"]]
    strata = []
    for name in config.names:
        group = questions[questions["primary_topic"] == name]
        strata.append(group.sample(n=min(config.per_topic, len(group)), random_state=seed))
    chosen = pd.concat(strata).sample(frac=1, random_state=seed)["post_id"]

    text = posts.set_index(posts["id"].astype("str")).loc[chosen.to_numpy()]
    month = pd.to_datetime(text["created_utc"], unit="s", utc=True).dt.strftime("%Y-%m")
    return pd.DataFrame(
        {
            "post_id": chosen.to_numpy(),
            "month": month.to_numpy(),
            "title": mask_users(text["title"].fillna("").astype("str")).to_numpy(),
            "flair": text["link_flair_text"].fillna("").astype("str").to_numpy(),
            "body_excerpt": body_excerpt(text["selftext"], config.excerpt_chars).to_numpy(),
            "human_topic": "",
            "notes": "",
        },
        columns=SAMPLE_COLUMNS,
    )


# ---- Topic participation features ----

DAY = 86400
KEY_COLUMNS = ["author", "snapshot_date", "snapshot_utc", "split"]
TOPIC_SUMMARY_COLUMNS = ["topic_n_topics", "topic_entropy", "topic_top_share", "topic_log_peers"]


def topic_feature_columns(names: Sequence[str]) -> list[str]:
    """Feature columns for the given topic names (without "other"): replies per topic, then summaries."""
    return [*(f"topic_replies_{name}" for name in [*names, OTHER, UNKNOWN]), *TOPIC_SUMMARY_COLUMNS]


def _summaries(counts: pd.DataFrame, peers: pd.Series, named: Sequence[str]) -> pd.DataFrame:
    """Summaries over known topics (named plus other). Rows with no known replies get zeros."""
    known = counts[[*named, OTHER]].to_numpy(dtype="float64")
    total = known.sum(axis=1)
    safe = np.where(total > 0, total, 1.0)
    shares = known / safe[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -np.where(shares > 0, shares * np.log(shares), 0.0).sum(axis=1)
    log_peers = (known * np.log1p(peers.reindex([*named, OTHER]).to_numpy(dtype="float64"))).sum(axis=1) / safe
    return pd.DataFrame(
        {
            "topic_n_topics": (counts[list(named)].to_numpy() > 0).sum(axis=1).astype("int64"),
            "topic_entropy": np.where(total > 0, entropy, 0.0) + 0.0,
            "topic_top_share": np.where(total > 0, shares.max(axis=1, initial=0.0), 0.0),
            "topic_log_peers": np.where(total > 0, log_peers, 0.0),
        },
        index=counts.index,
    )


def build_topic_features(
    labels: pd.DataFrame,
    comments: pd.DataFrame,
    post_topics: pd.DataFrame,
    observation_days: int,
    topic_names: Sequence[str],
) -> pd.DataFrame:
    """Replies to others by thread topic in [t - observation_days, t), for every labels row.

    Uses only comments with created_utc < snapshot_utc, and only the thread's primary topic, which
    comes from text written when the post was made. A thread missing from post_topics is "unknown".
    """
    named = list(topic_names)
    known, every = [*named, OTHER], [*named, OTHER, UNKNOWN]
    topic_of = post_topics.set_index("post_id")["primary_topic"]
    replies = comments.loc[comments["is_reply_to_other"], ["author", "created_utc", "post_id"]]
    replies = replies.assign(topic=replies["post_id"].map(topic_of).fillna(UNKNOWN).astype("str"))
    parts = []
    for snapshot_utc, rows in labels.groupby("snapshot_utc", sort=False):
        start = snapshot_utc - observation_days * DAY
        window = replies[(replies["created_utc"] >= start) & (replies["created_utc"] < snapshot_utc)]
        counts = window.groupby(["author", "topic"]).size().unstack(fill_value=0)
        counts = counts.reindex(columns=every, fill_value=0).reindex(rows["author"], fill_value=0)
        counts.index = rows.index
        peers = window.groupby("topic")["author"].nunique().reindex(known, fill_value=0)
        replies_by_topic = counts.astype("int64").add_prefix("topic_replies_")
        parts.append(pd.concat([replies_by_topic, _summaries(counts, peers, named)], axis=1))
    features = pd.concat(parts).reindex(labels.index)
    output = pd.concat([labels[KEY_COLUMNS], features[topic_feature_columns(named)]], axis=1)
    return output.reset_index(drop=True)
