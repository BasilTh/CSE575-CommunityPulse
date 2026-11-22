"""Score predicted topics against labels from an annotator, and compare two annotators.

Labels are the topic names, "other" or "unclear". They are stripped and casefolded, blank rows are
skipped, and anything else raises an error that names the row.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from communitypulse.topics import OTHER

UNCLEAR = "unclear"
Z_95 = 1.959964


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. (nan, nan) when n is 0."""
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    half = z * ((p * (1 - p) / n + z**2 / (4 * n**2)) ** 0.5) / denominator
    return center - half, center + half


def cohen_kappa(first: Sequence[str], second: Sequence[str]) -> float:
    first, second = pd.Series(list(first), dtype="str"), pd.Series(list(second), dtype="str")
    if len(first) == 0:
        return float("nan")
    observed = float((first.to_numpy() == second.to_numpy()).mean())
    a, b = first.value_counts(normalize=True), second.value_counts(normalize=True)
    expected = float(sum(a.get(k, 0.0) * b.get(k, 0.0) for k in set(a.index) | set(b.index)))
    if expected == 1.0:
        return 1.0 if observed == 1.0 else float("nan")
    return (observed - expected) / (1 - expected)


def parse_labels(labeled: pd.DataFrame, allowed: Sequence[str]) -> tuple[pd.DataFrame, int]:
    """Normalized (post_id, human_topic) rows, and how many were blank. Unknown labels raise."""
    labels = labeled["human_topic"].fillna("").astype("str").str.strip().str.casefold()
    allowed_set = set(allowed)
    for position, (post_id, label) in enumerate(zip(labeled["post_id"], labels)):
        if label and label not in allowed_set:
            raise ValueError(
                f"row {position + 2} of the labels file (post_id {post_id}): unknown label {label!r}. "
                f"Allowed: {', '.join(allowed)}"
            )
    kept = pd.DataFrame({"post_id": labeled["post_id"].astype("str").str.strip(), "human_topic": labels})
    blank = int((kept["human_topic"] == "").sum())
    kept = kept[kept["human_topic"] != ""].reset_index(drop=True)
    duplicated = kept.loc[kept["post_id"].duplicated(), "post_id"].tolist()
    if duplicated:
        raise ValueError(f"post_id labelled more than once: {duplicated[:5]}")
    return kept, blank


def _topic_precision(rows: pd.DataFrame, name: str, share: float) -> dict:
    predicted = rows[rows["primary_topic"] == name]
    clear = predicted[predicted["human_topic"] != UNCLEAR]
    correct = int((clear["human_topic"] == name).sum())
    lenient = int(clear["lenient"].sum())
    low, high = wilson_interval(correct, len(clear))
    return {
        "topic": name,
        "population_share": share,
        "labelled": len(predicted),
        "unclear": len(predicted) - len(clear),
        "scored": len(clear),
        "correct": correct,
        "precision": correct / len(clear) if len(clear) else float("nan"),
        "precision_ci95": [low, high],
        "lenient_correct": lenient,
        "lenient_precision": lenient / len(clear) if len(clear) else float("nan"),
    }


def _weighted(per_topic: list[dict], key: str) -> float:
    covered = [row for row in per_topic if row["scored"] > 0]
    weight = sum(row["population_share"] for row in covered)
    return sum(row["population_share"] * row[key] for row in covered) / weight if weight else float("nan")


def score_validation(labeled: pd.DataFrame, post_topics: pd.DataFrame, population_shares: Mapping[str, float]) -> dict:
    """Precision per predicted topic, weighted accuracy, kappa and a confusion matrix.

    `population_shares` maps every topic name, including "other", to its share of all questions,
    and also defines which labels are allowed (plus "unclear"). Blank labels are skipped.
    """
    names = list(population_shares)
    labels, blank = parse_labels(labeled, [*names, UNCLEAR])
    predictions = post_topics.set_index("post_id")[["primary_topic", "matched_topics"]]
    missing = sorted(set(labels["post_id"]) - set(predictions.index))
    if missing:
        raise ValueError(f"{len(missing)} labelled post_id values are not in post_topics: {missing[:5]}")
    rows = labels.join(predictions, on="post_id")
    in_matched = [h in m.split("|") for h, m in zip(rows["human_topic"], rows["matched_topics"])]
    rows = rows.assign(lenient=(rows["human_topic"] == rows["primary_topic"]) | pd.Series(in_matched, index=rows.index))

    per_topic = [_topic_precision(rows, name, float(population_shares[name])) for name in names]
    clear = rows[rows["human_topic"] != UNCLEAR]
    predicted_other = clear[clear["primary_topic"] == OTHER]
    confusion = pd.crosstab(rows["primary_topic"], rows["human_topic"]).reindex(
        index=names, columns=[*names, UNCLEAR], fill_value=0
    )
    return {
        "rows": len(labeled),
        "blank": blank,
        "unclear": int((rows["human_topic"] == UNCLEAR).sum()),
        "scored": len(clear),
        "per_topic": per_topic,
        "sample_accuracy": float((clear["human_topic"] == clear["primary_topic"]).mean()) if len(clear) else float("nan"),
        "weighted_accuracy": _weighted(per_topic, "precision"),
        "weighted_lenient_accuracy": _weighted(per_topic, "lenient_precision"),
        "cohen_kappa": cohen_kappa(clear["primary_topic"], clear["human_topic"]),
        "other_has_topic_rate": float((predicted_other["human_topic"] != OTHER).mean()) if len(predicted_other) else float("nan"),
        "confusion": {name: {k: int(v) for k, v in row.items()} for name, row in confusion.iterrows()},
    }


# ---- Reading label files and comparing annotators ----

LABEL_COLUMNS = ("post_id", "human_topic")


def read_labels(path) -> pd.DataFrame:
    """Read a labels CSV. Handles Excel's UTF-8 BOM; needs post_id and human_topic, other columns are ignored."""
    labeled = pd.read_csv(path, dtype="str", keep_default_na=False, encoding="utf-8-sig")
    labeled.columns = [str(column).strip() for column in labeled.columns]
    missing = [column for column in LABEL_COLUMNS if column not in labeled.columns]
    if missing:
        raise ValueError(f"{path} is missing column(s): {', '.join(missing)}")
    return labeled


def _accuracy(labels: pd.Series, predicted: pd.Series) -> float:
    return float((labels.to_numpy() == predicted.to_numpy()).mean()) if len(labels) else float("nan")


def compare_annotators(first: pd.DataFrame, second: pd.DataFrame, post_topics: pd.DataFrame, names: Sequence[str]) -> dict:
    """Agreement between two annotators on the rows both labelled, and each one's accuracy against the keywords.

    `first` and `second` hold post_id and human_topic. Agreement and kappa use rows where both gave a
    topic (not unclear); raw agreement including unclear is reported too. Accuracy against the keyword
    topics uses the same rows for both annotators, so the two numbers are comparable.
    """
    allowed = [*names, UNCLEAR]
    a, _ = parse_labels(first, allowed)
    b, _ = parse_labels(second, allowed)
    both = a.merge(b, on="post_id", suffixes=("_first", "_second"))
    both = both.join(post_topics.set_index("post_id")["primary_topic"], on="post_id")
    if both["primary_topic"].isna().any():
        raise ValueError(f"post_id not in post_topics: {both.loc[both['primary_topic'].isna(), 'post_id'].tolist()[:5]}")
    clear = both[(both["human_topic_first"] != UNCLEAR) & (both["human_topic_second"] != UNCLEAR)]
    confusion = pd.crosstab(both["human_topic_first"], both["human_topic_second"])
    order = [label for label in allowed if label in confusion.index or label in confusion.columns]
    confusion = confusion.reindex(index=order, columns=order, fill_value=0)
    return {
        "both_labelled": len(both),
        "both_clear": len(clear),
        "agreement": _accuracy(clear["human_topic_first"], clear["human_topic_second"]),
        "agreement_with_unclear": _accuracy(both["human_topic_first"], both["human_topic_second"]),
        "cohen_kappa": cohen_kappa(clear["human_topic_first"], clear["human_topic_second"]),
        "first_accuracy_vs_keywords": _accuracy(clear["human_topic_first"], clear["primary_topic"]),
        "second_accuracy_vs_keywords": _accuracy(clear["human_topic_second"], clear["primary_topic"]),
        "confusion": {row: {col: int(v) for col, v in values.items()} for row, values in confusion.iterrows()},
    }
