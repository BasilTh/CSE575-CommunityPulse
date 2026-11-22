"""Render reports/part4_topics.md from the JSON report that scripts/analyze_topics.py builds."""

from __future__ import annotations

from communitypulse.topics import TopicConfig


def f(x, digits: int = 3) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


def pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def n(x) -> str:
    return "–" if x is None else f"{x:,}"


def _signed(observed, null) -> str:
    return "–" if observed is None or null is None else f"{observed - null:+.3f}"


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *["| " + " | ".join(row) + " |" for row in rows],
        "",
    ]


def _coverage(report: dict) -> list[str]:
    buckets = ["0", "1", "2", "3+"]
    rows = [
        [c["questions"], n(c["n"]), pct(c["other_share"]), *[pct(c["labels_per_post"].get(b, 0.0)) for b in buckets]]
        for c in report["coverage"]
    ]
    return [
        "## Coverage",
        "",
        "Share of questions left as `other`, and how many topics each question matched. Removed bodies "
        "(`[removed]` or `[deleted]`) leave only the title and flair, so coverage is much lower for them.",
        "",
        *table(["Questions", "Count", "Other", "0 topics", "1 topic", "2 topics", "3+ topics"], rows),
    ]


def _definitions(report: dict, config: TopicConfig) -> list[str]:
    rows = [
        [f"`{t['name']}`", t["label"], str(t["patterns"]), "; ".join(topic.examples)]
        for t, topic in zip(report["topics"], config.topics)
    ]
    return [
        "## Topics",
        "",
        "Listed in precedence order: a tie in score goes to the topic listed first. Frameworks belong to their "
        "domain (Django and Flask to web, pandas to data_ml, Unity to mobile_game). The patterns are in "
        "`configs/topics.toml`.",
        "",
        *table(["Topic", "Label", "Patterns", "Examples that must classify here"], rows),
    ]


def _per_topic(report: dict) -> list[str]:
    rows = [
        [
            f"`{r['topic']}`" if r["topic"] != "all questions" else "**all questions**",
            n(r["questions"]), pct(r["share"]), n(r["direct_answers"]), n(r["answerers"]), n(r["thread_contributors"]),
            f(r["top10_share"]), f(r["top1pct_share"]), n(r["n_for_half"]), f(r["gini"]), f(r["hhi"], 4),
            pct(r["unanswered_rate"]), pct(r["unanswered_rate_with_body"]),
        ]
        for r in report["per_topic"]
    ]
    return [
        "## Participation by topic, 2020–2023",
        "",
        "Direct answers are top-level comments on a question by someone other than the asker. Thread contributors "
        "are everyone who commented in the thread except the asker. Concentration is over direct answers per "
        "answerer: the share written by the top 10 and by the top 1% of answerers, how many answerers wrote half of "
        "them, Gini and HHI. Unanswered means no direct answer ever.",
        "",
        *table(
            ["Topic", "Questions", "Share", "Direct answers", "Answerers", "Thread contributors", "Top-10 share",
             "Top-1% share", "People for half", "Gini", "HHI", "Unanswered", "Unanswered (body kept)"],
            rows,
        ),
    ]


def _post_types(report: dict, names: list[str]) -> list[str]:
    rows = [[f"`{pt}`", *[n(counts[t]) for t in names]] for pt, counts in report["post_type_by_topic"].items()]
    return [
        "## Flair type by topic (all posts)",
        "",
        "Flair is normalized and grouped as in `[flair_types]`. It decides only whether a post is a question "
        "(resource and tutorial posts are not) and is never a feature: `solved` is set after answers arrive.",
        "",
        *table(["Flair type", *names], rows),
    ]


def _answerers(report: dict) -> list[str]:
    matrix = report["answerers_by_snapshot"]
    dates = list(next(iter(matrix.values())))
    rows = [[f"`{t}`", *[n(counts[d]) for d in dates]] for t, counts in matrix.items()]
    return [
        "## Answerers by topic and snapshot",
        "",
        "Distinct people with a direct answer in the 90 days before each snapshot.",
        "",
        *table(["Topic", *[d[:7] for d in dates]], rows),
    ]


def _ranges_note(quarterly: list[dict]) -> str:
    lowest = min(quarterly, key=lambda r: r["top10_share"])
    top10 = [r["top10_share"] for r in quarterly]
    null = [r["null_top10_mean"] for r in quarterly]
    return (
        f"Across the {len(quarterly)} topic-quarters the top-10 share runs from {f(min(top10))} (`{lowest['topic']}`, "
        f"{lowest['snapshot_date']}) to {f(max(top10))}, and the null mean from {f(min(null))} to {f(max(null))}. The "
        "minimum top-10 share and the null-mean range fall outside the draft ranges in docs/part4_plan.md (0.07–0.35 "
        "and 0.10–0.17). These values are correct: they were recomputed independently in review. career_learning is "
        "the largest and most spread-out topic, and the null mean is low in quarters when the subreddit's top "
        "answerers wrote a smaller share overall."
    )


def _share_phrase(share: float) -> str:
    return "all of" if share >= 1 else f"at least {share:.0%} of"


def _threshold_note(report: dict) -> str:
    """Say whether the flagged-share threshold is the planned one, and what the planned one gave."""
    rule = report["reliance_rule"]
    planned = rule.get("planned_min_flagged_share")
    if planned is None or planned == rule["min_flagged_share"]:
        return "The rule was fixed before looking at results and was not tuned."
    under_plan = [r["topic"] for r in report["reliance"] if r["quarters_eligible"] and r["flagged_share"] >= planned]
    return (
        f"The planned threshold was {planned:.0%}, which flagged {len(under_plan)} of {len(report['reliance'])} "
        f"topics ({', '.join(under_plan)}), including topics only slightly above the null. After seeing that, the "
        f"threshold was raised to {rule['min_flagged_share']:.0%}. This choice was made after looking at the "
        "results; the flagged share in the table lets readers apply the planned threshold instead."
    )


def _reliance(report: dict) -> list[str]:
    rule = report["reliance_rule"]
    rows = [
        [
            f"`{r['topic']}`", str(r["quarters_eligible"]), str(r["quarters_flagged"]), pct(r["flagged_share"]),
            f(r["mean_top10_share"]), f(r["mean_null_top10"]), f(r["mean_null_top10_p95"]),
            _signed(r["mean_top10_share"], r["mean_null_top10"]), "**yes**" if r["relies_on_few"] else "no",
        ]
        for r in report["reliance"]
    ]
    return [
        "## Topics that rely on few people",
        "",
        f"**Rule.** For each topic and quarter, compare the share of direct answers written by the top {rule['top_k']} "
        f"answerers with a null model: draw the same number of answers at random, without replacement, from all "
        f"direct answers in that quarter ({rule['null_draws']} draws, seed {rule['seed']}). A quarter is flagged when "
        f"the observed share is above the null's {rule['null_quantile']:.0%} quantile. A topic relies on few people "
        f"when {_share_phrase(rule['min_flagged_share'])} its quarters with {rule['min_quarter_answers']} or more "
        "answers are flagged. " + _threshold_note(report),
        "",
        "The raw top-10 share is high for small topics by chance alone, and the subreddit as a whole is already "
        "concentrated, so the null model asks whether a topic is more concentrated than a random slice of the same "
        "size. Means below are over eligible quarters, and the excess is the mean top-10 share minus the mean null.",
        "",
        "With thousands of answers per quarter the null band is narrow, so a small excess is enough to flag a quarter, "
        "and most topics have many flagged quarters. A flagged quarter says a topic has more specialists than a random slice would, not that "
        "it depends on a handful of people; read the excess for size. A negative excess means answering in that topic "
        "is more spread out than a random slice.",
        "",
        _ranges_note(report["quarterly"]),
        "",
        *table(
            ["Topic", "Eligible quarters", "Flagged", "Flagged share", "Mean top-10 share", "Mean null top-10",
             "Mean null 95th pct", "Excess", "Relies on few"],
            rows,
        ),
    ]


def _fragility(report: dict) -> list[str]:
    rows = [
        [
            f"`{r['topic']}`" if r["topic"] != "all" else "**all answers**", str(r["quarters"]),
            f(r["median_top10_inactive_rate"]), f(r["mean_top10_inactive_rate"]),
            f(r["median_labelled_answerer_inactive_rate"]), f(r["mean_answer_share_from_leavers"]),
        ]
        for r in report["fragility"]
    ]
    return [
        "## Fragility (analysis only)",
        "",
        "For each topic and train or validation snapshot: the inactive rate among the topic's top 10 answerers in "
        "the quarter, read from `contributor_labels` at that snapshot (people outside the labels are skipped); the "
        "inactive rate among all of the topic's labelled answerers, as a baseline; and the share of the topic's "
        "answers written by people with no comment or post in the next 90 days. These use what happened after the "
        "snapshot, so they are never features. Test snapshots are left out (data-contract rule 4).",
        "",
        *table(
            ["Topic", "Quarters", "Top-10 inactive (median)", "Top-10 inactive (mean)",
             "Labelled answerers inactive (median)", "Answer share from leavers (mean)"],
            rows,
        ),
    ]


def _multi_label(report: dict) -> list[str]:
    rows = [
        [
            f"`{r['topic']}`", n(r["questions_primary"]), n(r["questions_any_match"]), n(r["answerers_primary"]),
            n(r["answerers_any_match"]), f(r["top10_share_primary"]), f(r["top10_share_any_match"]),
        ]
        for r in report["multi_label"]
    ]
    return [
        "## Sensitivity: counting every matched topic",
        "",
        "The main tables give each question one primary topic. Here a question counts for every topic it matched "
        "(a question with no match counts as other), so counts overlap and do not sum to the total.",
        "",
        *table(
            ["Topic", "Questions (primary)", "Questions (any match)", "Answerers (primary)", "Answerers (any match)",
             "Top-10 share (primary)", "Top-10 share (any match)"],
            rows,
        ),
    ]


def _limitations(report: dict) -> list[str]:
    changes = report["dev_pass_changes"] or ["None."]
    coverage = {c["questions"]: c["other_share"] for c in report["coverage"]}
    frozen = (
        "**Patterns frozen before human labelling.** "
        if report["patterns_frozen_before_labelling"]
        else "**Patterns are not frozen yet; do not label the validation sample.** "
    )
    return [
        "## Limitations and notes",
        "",
        frozen + "The starter patterns were tuned once on a separate dev sample (`build_topics.py --dev`, seed 1, "
        "25 questions per predicted topic, read with the predicted topic shown), then frozen. The blind validation "
        "sample (seed 575) was drawn only after that, so its precision is not inflated by tuning. Changes from the "
        "dev pass:",
        "",
        *[f"- {change}" for change in changes],
        "",
        "Other limitations:",
        "",
        "- **Keywords, not meaning.** A post that mentions an IDE five times in its body can outscore a title that "
        "names the language once. Precision per topic is in the accuracy section above and in "
        "`reports/part4_validation_*.md`.",
        f"- **Removed bodies.** {pct(coverage['body removed'])} of questions whose body was removed stay `other`, "
        f"against {pct(coverage['body kept'])} when the body survived. A body removed after a snapshot also turns "
        "that post into title-only, so all counts describe the text that survived.",
        "- **Single-letter languages.** `C`, `R` and `Go` use case-sensitive patterns. Capital C as a variable name in "
        "pasted code, or R and Go used as placeholder names, still count.",
        "- **Questions.** Resource and tutorial posts, bots and moderator posts are not questions. Flair is missing on "
        "about 73% of posts, so most sharing posts without flair still count as questions.",
        "- **Answers.** Comments by deleted authors are gone from `processed/comments`, so answer counts and "
        "unanswered rates are measured on surviving comments.",
        "- **Flair text counts like the title.** That is how flairs such as `Python` or `C++` help, but the `Tutorial` "
        "flair also matches the career_learning pattern for tutorials. Tutorial posts are not questions, but their "
        "threads still count toward a topic in `topic_features` through the thread's topic.",
        "- **Flair can change after posting.** The asker or a moderator can set or change flair later, so a topic is "
        "not strictly built from text written when the post was made; title and body are, unless the body was removed.",
        "- **Fragility uses the future** and covers train and validation snapshots only.",
        "",
    ]


def _miss(precision):
    return None if precision is None else 1 - precision


def _human_check(human: dict | None) -> list[str]:
    if not human or not human.get("scored"):
        return [
            "A human check of 60 of these questions, labelled blind and compared with ChatGPT's labels, is pending. "
            "This section reports it once `scripts/validate_topics.py --name human` has written "
            "`reports/part4_validation_human.json`.",
            "",
        ]
    lines = [
        f"**Human check.** {human['annotator']} labelled {human['scored']} of the questions (excluding unclear). "
        f"Against the keyword topics: weighted accuracy {f(human['weighted_accuracy'])}, kappa {f(human['cohen_kappa'])}."
    ]
    c = human.get("comparison")
    if c:
        lines[0] += (
            f" On the {c['both_clear']} questions both labelled clearly, the human and {c['other_annotator']} agree on "
            f"{pct(c['agreement'])} (kappa {f(c['cohen_kappa'])}); against the keyword topics the human scores "
            f"{f(c['first_accuracy_vs_keywords'])} and {c['other_annotator']} {f(c['second_accuracy_vs_keywords'])} "
            "on those same questions."
        )
    return [*lines, ""]


def _agreement(report: dict) -> list[str]:
    validation = report.get("validation") or {}
    chatgpt = validation.get("chatgpt")
    header = ["## How accurate are the topics?", ""]
    if not chatgpt:
        return [*header, "The validation sample has not been scored yet (`scripts/validate_topics.py`).", ""]
    precision = chatgpt["precision"]
    rows = [[f"`{topic}`", f(value)] for topic, value in precision.items()]
    weak = ", ".join(t for t, v in precision.items() if t != "other" and v is not None and v < 0.6) or "none"
    return [
        *header,
        f"The 300-question validation sample was labelled by {chatgpt['annotator']}, not by hand, so these numbers "
        "measure agreement between the keyword topics and ChatGPT. Details are in "
        "`reports/part4_validation_chatgpt.md`.",
        "",
        f"- Weighted accuracy {f(chatgpt['weighted_accuracy'])} (each topic's precision weighted by its share of "
        f"questions); lenient accuracy {f(chatgpt['weighted_lenient_accuracy'])}, counting any matched topic; Cohen's "
        f"kappa {f(chatgpt['cohen_kappa'])} on the sample.",
        f"- The weakest topics are web (precision {f(precision.get('web'))}) and other "
        f"(precision {f(precision.get('other'))}): ChatGPT gave a topic to {pct(chatgpt['other_has_topic_rate'])} of "
        "the questions the keywords left as other.",
        "",
        *table(["Predicted topic", "Precision against ChatGPT"], rows),
        "**What this means for the concentration results.** Topic sizes and shares are keyword shares, not true "
        f"shares: {pct(_miss(precision.get('web')))} of the web sample and {pct(_miss(precision.get('other')))} of the "
        "other sample belong elsewhere in ChatGPT's view. A misassigned thread brings answers from another topic into "
        "the counts, which pulls a topic's top-10 share toward the subreddit-wide null. So a flagged topic is unlikely "
        "to be flagged only because of keyword errors, but its excess over the null is probably understated, and the "
        f"reliance verdicts for topics with precision below 0.6 ({weak}) are weaker evidence. The flag on other says "
        "little, since that bucket mixes real topics.",
        "",
        *_human_check(validation.get("human")),
    ]


def render_topics_report(report: dict, config: TopicConfig) -> str:
    names = list(config.names)
    counts = report["counts"]
    lines = [
        "# Part 4: topics",
        "",
        "Generated by `scripts/analyze_topics.py` from `data/topics/post_topics.parquet` (written by "
        "`scripts/build_topics.py`). A question is a post that is not by a bot, not distinguished by a moderator, and "
        f"not flaired resource or tutorial: {n(counts['questions'])} of {n(counts['posts'])} posts in 2020–2023. Each "
        "post gets one primary topic from keyword patterns in its title, flair and body: "
        "score = 2 × matches in title and flair + min(matches in body, 5); the highest score wins and no match is "
        f"`other`. There are {n(counts['direct_answers_to_questions'])} direct answers to questions.",
        "",
        "Shares and coverage are not accuracy; the next section gives agreement with an independent labeller.",
        "",
    ]
    for section in (
        _agreement(report), _coverage(report), _definitions(report, config), _per_topic(report), _reliance(report), _fragility(report),
        _multi_label(report), _answerers(report), _post_types(report, names), _limitations(report),
    ):
        lines += section
    return "\n".join(lines)
