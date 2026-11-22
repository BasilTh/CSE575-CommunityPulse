"""Pure data preparation for the Part 4 figures, read from reports/part4_topics.json and the ChatGPT validation report.

Nothing here touches matplotlib, so it can be tested without rendering. communitypulse.figures re-exports
every public name.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from communitypulse.topic_validation import wilson_interval

OTHER = "other"
ALL_QUESTIONS = "all questions"
ALL_ANSWERS = "all"
OTHER_LABEL = "Other (no keyword match)"
ALL_ANSWERS_LABEL = "All answers"
GROWTH_WINDOW = 4  # quarters averaged at each end for the growth ratio
FLAT_BAND = 0.03  # a growth ratio within 3% of 1 counts as flat
HEADROOM = 1.1  # axis limits are the largest plotted value times this
FRAGILITY_SPLITS = ("train", "validation")
EXPECTED_FLAGGED = ("databases", "java_jvm", "csharp_dotnet", "c_systems")
EXPECTED_FELL = ("python",)
EXPECTED_FLAT = ("csharp_dotnet",)
TOPIC_REPORT = "part4_topics.json"
VALIDATION_REPORT = "part4_validation_chatgpt.json"


@dataclass(frozen=True)
class ReliancePanel:
    """One topic's quarterly top-10 share against the random-draw null, for the F2 small multiples."""

    topic: str
    label: str
    flagged: bool  # relies on few and is a named topic: drawn in the accent colour
    meets_rule: bool  # relies on few, including `other`
    excess: float  # mean observed top-10 share minus mean null top-10 share
    quarters_flagged: int
    quarters_eligible: int
    x: tuple[float, ...]
    observed: tuple[float, ...]
    null_mean: tuple[float, ...]
    null_p95: tuple[float, ...]


def topic_labels(report: dict) -> dict[str, str]:
    """Display label per topic name, `other` included."""
    return {**{t["name"]: t["label"] for t in report["topics"]}, OTHER: OTHER_LABEL}


def flagged_topics(report: dict) -> tuple[str, ...]:
    """Named topics that rely on few answerers, in report order. `other` meets the rule too but is a mixed bucket."""
    return tuple(r["topic"] for r in report["reliance"] if r["relies_on_few"] and r["topic"] != OTHER)


def _parse_snapshot(date: str) -> tuple[int, int]:
    try:
        year, month, day = (int(part) for part in date.split("-"))
    except ValueError as error:
        raise ValueError(f"snapshot date must look like YYYY-MM-DD, got {date!r}") from error
    if day != 1 or month not in (1, 4, 7, 10):
        raise ValueError(f"snapshot date must be the first day of a quarter, got {date!r}")
    return year, month


def _window_quarter(date: str) -> tuple[int, int]:
    """The (year, quarter) of the 90-day window that ends on a snapshot date."""
    year, month = _parse_snapshot(date)
    quarter = (month - 1) // 3
    return (year - 1, 4) if quarter == 0 else (year, quarter)


def quarter_label(date: str) -> str:
    """Name a snapshot by the quarter it summarises: 2020-04-01 -> "2020 Q1", 2021-01-01 -> "2020 Q4"."""
    year, quarter = _window_quarter(date)
    return f"{year} Q{quarter}"


def quarter_position(date: str) -> float:
    """X position of a snapshot's window on a year axis: 2020 Q1 -> 2020.0, 2020 Q4 -> 2020.75."""
    year, quarter = _window_quarter(date)
    return year + (quarter - 1) / 4


def size_rows(report: dict) -> tuple[tuple[str, str, float], ...]:
    """(topic, label, share of questions), largest first, without the all-questions row."""
    labels = topic_labels(report)
    rows = [(p["topic"], labels[p["topic"]], p["share"]) for p in report["per_topic"] if p["topic"] != ALL_QUESTIONS]
    return tuple(sorted(rows, key=lambda row: (-row[2], row[0])))


def unanswered_rows(report: dict) -> tuple[tuple[str, str, float, float], ...]:
    """(topic, label, unanswered rate, unanswered rate with body), highest rate first."""
    labels = topic_labels(report)
    rows = [
        (p["topic"], labels[p["topic"]], p["unanswered_rate"], p["unanswered_rate_with_body"])
        for p in report["per_topic"]
        if p["topic"] != ALL_QUESTIONS
    ]
    return tuple(sorted(rows, key=lambda row: (-row[2], row[0])))


def overall_unanswered(report: dict) -> float:
    """Unanswered rate over all questions."""
    return next(p["unanswered_rate"] for p in report["per_topic"] if p["topic"] == ALL_QUESTIONS)


def precision_rows(report: dict) -> tuple[tuple[str, str, float], ...]:
    """(topic, label, keyword precision against the ChatGPT labels), highest first."""
    labels = topic_labels(report)
    precision = report["validation"]["chatgpt"]["precision"]
    rows = [(topic, labels[topic], value) for topic, value in precision.items()]
    return tuple(sorted(rows, key=lambda row: (-row[2], row[0])))


def _quarters_by_topic(report: dict) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for record in report["quarterly"]:
        grouped.setdefault(record["topic"], []).append(record)
    return {topic: sorted(records, key=lambda r: r["snapshot_date"]) for topic, records in grouped.items()}


def _panel(rule: dict, records: list[dict], label: str, flagged: frozenset[str]) -> ReliancePanel:
    return ReliancePanel(
        topic=rule["topic"],
        label=label,
        flagged=rule["topic"] in flagged,
        meets_rule=rule["relies_on_few"],
        excess=rule["mean_top10_share"] - rule["mean_null_top10"],
        quarters_flagged=rule["quarters_flagged"],
        quarters_eligible=rule["quarters_eligible"],
        x=tuple(quarter_position(r["snapshot_date"]) for r in records),
        observed=tuple(r["top10_share"] for r in records),
        null_mean=tuple(r["null_top10_mean"] for r in records),
        null_p95=tuple(r["null_top10_p95"] for r in records),
    )


def reliance_panels(report: dict) -> tuple[ReliancePanel, ...]:
    """One panel per topic (`other` included), largest excess over the null first."""
    labels = topic_labels(report)
    flagged = frozenset(flagged_topics(report))
    quarters = _quarters_by_topic(report)
    panels = [_panel(rule, quarters[rule["topic"]], labels[rule["topic"]], flagged) for rule in report["reliance"]]
    return tuple(sorted(panels, key=lambda p: (-p.excess, p.topic)))


def answerer_series(report: dict) -> dict[str, tuple[tuple[str, int], ...]]:
    """Distinct answerers per snapshot for each topic, as (snapshot date, count) in date order."""
    return {topic: tuple(sorted(counts.items())) for topic, counts in report["answerers_by_snapshot"].items()}


def growth_ratio(values, k: int = GROWTH_WINDOW) -> float:
    """Mean of the last k values over the mean of the first k."""
    values = list(values)
    if k < 1 or len(values) < k:
        raise ValueError(f"need at least k={k} values, got {len(values)}")
    first = sum(values[:k]) / k
    if first <= 0:
        raise ValueError("the first k values must have a positive mean")
    return (sum(values[-k:]) / k) / first


def growth_ratios(report: dict) -> dict[str, float]:
    """Growth ratio of distinct answerers for each topic."""
    return {topic: growth_ratio(count for _, count in series) for topic, series in answerer_series(report).items()}


def fragility_rows(report: dict) -> tuple[tuple[str, str, float, float], ...]:
    """(topic, label, mean top-10 inactive rate, mean answer share from leavers), by leaver share, "all" last."""
    labels = {**topic_labels(report), ALL_ANSWERS: ALL_ANSWERS_LABEL}
    rows = [
        (f["topic"], labels[f["topic"]], f["mean_top10_inactive_rate"], f["mean_answer_share_from_leavers"])
        for f in report["fragility"]
    ]
    topics = sorted((row for row in rows if row[0] != ALL_ANSWERS), key=lambda row: (-row[3], row[0]))
    return (*topics, *(row for row in rows if row[0] == ALL_ANSWERS))


def percent_range(values) -> tuple[int, int]:
    """Lowest and highest value as whole percentages, the way the figure titles quote them."""
    values = list(values)
    return round(100 * min(values)), round(100 * max(values))


def load_report(reports_dir: Path) -> dict:
    """The topic report, plus per-topic (correct, scored) counts from the ChatGPT validation report."""
    reports_dir = Path(reports_dir)
    report = json.loads((reports_dir / TOPIC_REPORT).read_text(encoding="utf-8"))
    validation = json.loads((reports_dir / VALIDATION_REPORT).read_text(encoding="utf-8"))
    return with_validation_counts(report, validation)


def with_validation_counts(report: dict, validation: dict) -> dict:
    """A copy of the report with `validation_counts`; raises if the two reports disagree on precision."""
    counts = {row["topic"]: (row["correct"], row["scored"]) for row in validation["per_topic"]}
    for topic, value in report["validation"]["chatgpt"]["precision"].items():
        correct, scored = counts[topic]
        if abs(correct / scored - value) > 1e-3:
            raise ValueError(f"validation reports disagree on {topic}: {correct}/{scored} vs {value}")
    return {**report, "validation_counts": counts}


def precision_intervals(report: dict) -> dict[str, tuple[float, float, int]]:
    """(lower, upper, n) of the Wilson 95% interval of each topic's precision."""
    return {
        topic: (*wilson_interval(correct, scored), scored)
        for topic, (correct, scored) in report["validation_counts"].items()
    }


def growth_category(ratio: float) -> str:
    """"grew", "flat" (within FLAT_BAND of 1) or "fell"."""
    if abs(ratio - 1) < FLAT_BAND:
        return "flat"
    return "grew" if ratio > 1 else "fell"


def growth_groups(report: dict) -> dict[str, tuple[str, ...]]:
    """Named topics (not `other`) by growth category, in report order."""
    ratios = growth_ratios(report)
    named = [t for t in report["answerers_by_snapshot"] if t != OTHER]
    return {c: tuple(t for t in named if growth_category(ratios[t]) == c) for c in ("grew", "flat", "fell")}


def planned_rule_count(report: dict) -> tuple[int, int]:
    """How many of the plotted topics would meet the pre-registered, looser reliance rule, out of how many."""
    planned = report["reliance_rule"]["planned_min_flagged_share"]
    rules = report["reliance"]
    return sum(r["flagged_share"] >= planned for r in rules), len(rules)


def quarter_span(dates) -> str:
    """"2020 Q1–2023 Q3" for the windows ending on the first and last snapshot dates."""
    dates = sorted(dates)
    return f"{quarter_label(dates[0])}–{quarter_label(dates[-1])}"


def quarterly_span(report: dict) -> str:
    return quarter_span({r["snapshot_date"] for r in report["quarterly"]})


def fragility_span(report: dict) -> str:
    """Quarters behind the fragility means: the train and validation snapshots."""
    dates = {r["snapshot_date"] for r in report["quarterly"] if r["split"] in FRAGILITY_SPLITS}
    expected = report["fragility"][0]["quarters"]
    if len(dates) != expected:
        raise ValueError(f"fragility uses {expected} snapshots but the report has {len(dates)} train/validation ones")
    return quarter_span(dates)


def axis_limit(values) -> float:
    """Upper axis limit with room above the largest plotted value."""
    return HEADROOM * max(values)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"figure title no longer matches the data: {message}")


def check_takeaways(report: dict) -> None:
    """Raise ValueError if a claim made in a figure title or caption is no longer true of the report."""
    _require(flagged_topics(report) == EXPECTED_FLAGGED, f"flagged topics are {flagged_topics(report)}")
    unanswered = unanswered_rows(report)
    _require(unanswered[0][0] == "data_ml", f"{unanswered[0][0]} has the highest unanswered rate")
    sizes = size_rows(report)
    named = [row[0] for row in sizes if row[0] != OTHER]
    _require(set(named[:2]) == {"web", "career_learning"}, f"the two largest named topics are {named[:2]}")
    other_share = next(row[2] for row in sizes if row[0] == OTHER)
    _require(0.2 <= other_share < 0.25, f"`other` holds {other_share:.1%} of questions, not almost a quarter")
    career = next(p for p in reliance_panels(report) if p.topic == "career_learning")
    _require(career.excess < 0, "career_learning is no longer below the random draw")
    groups = growth_groups(report)
    _require(groups["fell"] == EXPECTED_FELL, f"topics that lost answerers are {groups['fell']}")
    _require(groups["flat"] == EXPECTED_FLAT, f"topics with flat answerer counts are {groups['flat']}")
    _require(2 * len(groups["grew"]) > sum(map(len, groups.values())), "most topics no longer gained answerers")
    ratios = growth_ratios(report)
    _require(max(ratios, key=ratios.get) == "data_ml", "data_ml no longer has the largest growth ratio")
    top10 = [row[2] for row in fragility_rows(report)]
    _require(max(top10) < 0.1, "a topic's top-10 answerers leave at 10% or more")
    _require("validation_counts" in report, "per-topic validation counts are missing; use load_report")
