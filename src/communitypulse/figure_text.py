"""Titles, subtitles, notes and captions for the Part 4 figures, built from the report.

Anything that quotes a number or names a topic is computed here, so the text follows the data; the claims
that are worded by hand are guarded by figure_data.check_takeaways.
"""

from __future__ import annotations

from communitypulse.figure_data import (
    ALL_ANSWERS,
    GROWTH_WINDOW,
    OTHER,
    flagged_topics,
    fragility_rows,
    fragility_span,
    growth_groups,
    growth_ratios,
    percent_range,
    planned_rule_count,
    precision_intervals,
    precision_rows,
    quarterly_span,
    topic_labels,
)

CORPUS_SPAN = "2020 Q1–2023 Q4"  # every question in the corpus, as in reports/part4_topics.md
SHORT_LABELS = {"csharp_dotnet": "C#"}
NUMBER_WORDS = ("No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve")


def count_word(n: int) -> str:
    return NUMBER_WORDS[n] if 0 <= n < len(NUMBER_WORDS) else str(n)


def _short(report: dict, topic: str) -> str:
    return SHORT_LABELS.get(topic, topic_labels(report)[topic])


def _and(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


# F1
def title_sizes(report: dict) -> str:
    return "Web and career questions lead; almost a quarter match no topic"


def subtitle_sizes(report: dict) -> str:
    n = count_word(len(flagged_topics(report))).lower()
    return (
        f"Share of {report['counts']['questions']:,} questions by keyword topic, {CORPUS_SPAN}. "
        f"Blue: the {n} topics that rely on few answerers"
    )


# F2
def title_reliance(report: dict) -> str:
    n = count_word(len(flagged_topics(report)))
    return f"{n} topics rely on their top {report['reliance_rule']['top_k']} answerers more than chance predicts"


def subtitle_reliance(report: dict) -> str:
    return (
        f"Share of direct answers by the top {report['reliance_rule']['top_k']} answerers per quarter, "
        f"{quarterly_span(report)}, against a random draw of the same size"
    )


def _share_phrase(share: float) -> str:
    return "every quarter" if share >= 1 else f"at least {100 * share:.0f}% of quarters"


def note_reliance(report: dict) -> str:
    rule = report["reliance_rule"]
    qualify, total = planned_rule_count(report)
    return (
        f"Blue = above the band in {_share_phrase(rule['min_flagged_share'])} (rule set after seeing the data; "
        f"with the planned ≥{100 * rule['planned_min_flagged_share']:.0f}% rule, {qualify} of {total} qualify)"
    )


# F3
def title_answerers(report: dict) -> str:
    groups = growth_groups(report)
    ratios = growth_ratios(report)
    named = sum(map(len, groups.values()))
    lead = "Most topics" if 2 * len(groups["grew"]) > named else f"{count_word(len(groups['grew']))} of {named} topics"
    parts = [f"{_short(report, t)} fell {round(100 * (1 - ratios[t]))}%" for t in groups["fell"]]
    if groups["flat"]:
        parts.append(f"{_and([_short(report, t) for t in groups['flat']])} stayed flat")
    return f"{lead} gained answerers" + (f"; {', '.join(parts)}" if parts else "")


def subtitle_answerers(report: dict) -> str:
    return f"Distinct people with a direct answer per quarter, {quarterly_span(report)}. Each panel has its own scale"


# F4
def title_unanswered(report: dict) -> str:
    return "Data and ML questions go unanswered most often"


def subtitle_unanswered(report: dict) -> str:
    return f"Share of questions with no direct answer, {CORPUS_SPAN}; dot = questions whose body was not removed"


# F5
def title_fragility(report: dict) -> str:
    low, high = percent_range(row[3] for row in fragility_rows(report) if row[0] != ALL_ANSWERS)
    return f"Top answerers rarely leave, yet {low}–{high}% of answers come from people who do"


def subtitle_fragility(report: dict) -> str:
    n = report["fragility"][0]["quarters"]
    return (
        f"Mean over {n} train/validation snapshots, {fragility_span(report)}; "
        "leaving = no comment or post in the next 90 days"
    )


def top10_range_label(report: dict) -> str:
    low, high = percent_range(row[2] for row in fragility_rows(report) if row[0] != ALL_ANSWERS)
    return f"top-10 answerers who left ({low}–{high}%)"


# F6
def title_validation(report: dict) -> str:
    named = [row for row in precision_rows(report) if row[0] != OTHER]
    low, high = percent_range(row[2] for row in named)
    return f"The {len(named)} keyword topics agree with ChatGPT on {low}–{high}% of sampled questions"


def subtitle_validation(report: dict) -> str:
    intervals = precision_intervals(report)
    named = sorted({n for t, (_, _, n) in intervals.items() if t != OTHER})
    span = f"{named[0]}" if len(named) == 1 else f"{named[0]}–{named[-1]}"
    return (
        f"Precision against ChatGPT labels on n = {span} questions per topic ({intervals[OTHER][2]} for other), "
        "unclear labels dropped"
    )


def note_validation(report: dict) -> str:
    human = report["validation"]["human"]
    if not human:
        return "No human check yet."
    text = (
        f"Human check ({human['scored']} questions): accuracy {human['weighted_accuracy']:.2f}, "
        f"κ {human['cohen_kappa']:.2f} vs keywords"
    )
    if human.get("comparison"):
        text += f"; agrees with ChatGPT on {100 * human['comparison']['agreement']:.0f}%"
    return text


def weak_topics(report: dict) -> list[str]:
    return [label for topic, label, value in precision_rows(report) if topic != OTHER and value < 0.6]


# README captions, one per figure stem
def captions(report: dict) -> dict[str, str]:
    ratios = growth_ratios(report)
    return {
        "part4_sizes": "Share of questions per keyword topic; blue marks the topics that rely on few answerers.",
        "part4_reliance": (
            "Headline. The band runs from the random draw's mean to its 95th percentile, which is the threshold; "
            f"it is not a full interval. {note_reliance(report)}. Other (no keyword match) meets the rule but mixes "
            "topics, so it is grey."
        ),
        "part4_answerers": (
            f"Each panel has its own scale. ×ratio is the mean of the last {GROWTH_WINDOW} quarters over the first "
            f"{GROWTH_WINDOW}; within 3% of 1 counts as flat. Data and ML grew most (×{ratios['data_ml']:.2f})."
        ),
        "part4_unanswered": "Dots exclude questions whose body was removed; the rule marks the rate over all questions.",
        "part4_fragility": (
            "Grey: share of the top 10 answerers who left; orange: share of answers written by people who left. "
            "Means, because every median top-10 inactive rate is 0."
        ),
        "part4_validation": (
            f"Appendix. {note_validation(report)}. Below 0.6, so weaker evidence: {'; '.join(weak_topics(report))}."
        ),
    }
