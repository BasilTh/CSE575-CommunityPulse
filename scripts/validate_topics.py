"""Score the predicted topics against a labelled validation sample, and optionally compare two annotators.

Run from the project root after labelling data/topics/validation_sample.csv:

    python scripts/validate_topics.py --labels LABELS.csv --annotator human --name human
    python scripts/validate_topics.py --labels data/topics/validation_labels_chatgpt.csv \\
        --annotator "ChatGPT (model, date)" --name chatgpt
    python scripts/validate_topics.py --labels data/topics/validation_labels_human_v2.csv --annotator human \\
        --name human --compare data/topics/validation_labels_chatgpt.csv --compare-annotator ChatGPT

A labels file needs post_id and human_topic; other columns, in any order, are ignored, and Excel's
"CSV UTF-8" byte-order mark is fine. Allowed labels are the topic names, other and unclear; whitespace
and case are ignored, and blank rows are skipped. Predictions are re-joined by post_id.

Writes reports/part4_validation_<name>.md and .json, and reports/part4_validation_labels_<name>.csv
with post_id, label and annotator only: no text, no usernames.
"""

import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd

from communitypulse.config import load_config
from communitypulse.topic_report import f, n, pct, table
from communitypulse.topic_validation import UNCLEAR, compare_annotators, parse_labels, read_labels, score_validation
from communitypulse.topics import load_topic_config

parser = argparse.ArgumentParser()
parser.add_argument("--labels", type=Path, default=Path("data/topics/validation_sample.csv"), help="labelled CSV")
parser.add_argument("--annotator", default="human", help='who labelled it, e.g. "ChatGPT (model, date)" (default: human)')
parser.add_argument("--name", default="main", help="short name used in the output file names (default: main)")
parser.add_argument("--compare", type=Path, help="a second labels CSV to measure agreement with")
parser.add_argument("--compare-annotator", default="second annotator", help="who labelled the --compare file")
args = parser.parse_args()

annotator = args.annotator.strip()
if not annotator:
    raise SystemExit("--annotator must not be empty")
if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
    raise SystemExit("--name may use only letters, digits, - and _")
by_hand = annotator.casefold() == "human"

config = load_config(Path("configs/pipeline.toml"))
topic_config = load_topic_config(config.root / "configs" / "topics.toml")
names = list(topic_config.names)
post_topics = pd.read_parquet(
    config.root / "data" / "topics" / "post_topics.parquet", columns=["post_id", "is_question", "primary_topic", "matched_topics"]
)
shares = post_topics.loc[post_topics["is_question"], "primary_topic"].value_counts(normalize=True).reindex(names, fill_value=0.0)

try:
    labeled = read_labels(args.labels)
    result = score_validation(labeled, post_topics, shares.to_dict())
    comparison = None
    if args.compare:
        comparison = compare_annotators(labeled, read_labels(args.compare), post_topics, names)
        comparison = {"annotator": annotator, "other_annotator": args.compare_annotator.strip(),
                      "other_labels": args.compare.name, **comparison}
except ValueError as error:
    raise SystemExit(str(error)) from error


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, float):
        return None if math.isnan(value) else round(value, 4)
    return value


report = clean({"annotator": annotator, "validated_by_hand": by_hand, **result, "comparison": comparison})
reports = config.root / "reports"
stem = f"part4_validation_{args.name}"
(reports / f"{stem}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
kept, _ = parse_labels(labeled, [*names, UNCLEAR])
kept.rename(columns={"human_topic": "label"}).assign(annotator=annotator).to_csv(
    reports / f"part4_validation_labels_{args.name}.csv", index=False, encoding="utf-8"
)


def headline() -> list[str]:
    who = f"**Labelled by: {annotator}.**"
    if not by_hand:
        who += f" This measures agreement between the keyword topics and {annotator}, not validation by hand."
    return [who, ""]


def precision_section() -> list[str]:
    rows = [
        [
            f"`{r['topic']}`", pct(r["population_share"]), str(r["labelled"]), str(r["unclear"]), str(r["scored"]),
            f(r["precision"]), f"{f(r['precision_ci95'][0])} to {f(r['precision_ci95'][1])}", f(r["lenient_precision"]),
        ]
        for r in report["per_topic"]
    ]
    return [
        "## Precision by predicted topic",
        "",
        "Precision is the share of questions predicted as a topic that the annotator gave the same topic, with a "
        "Wilson 95% interval. Lenient precision also accepts any other topic the question matched. Unclear rows "
        "are left out.",
        "",
        *table(["Predicted", "Share of questions", "Labelled", "Unclear", "Scored", "Precision", "95% interval",
                "Lenient precision"], rows),
    ]


def overall_section() -> list[str]:
    confusion = report["confusion"]
    columns = [*names, UNCLEAR]
    return [
        "## Overall",
        "",
        *table(
            ["Measure", "Value"],
            [
                ["Accuracy, weighted by each topic's share of all questions", f(report["weighted_accuracy"])],
                ["Lenient accuracy, weighted the same way", f(report["weighted_lenient_accuracy"])],
                ["Accuracy on the sample (unweighted, stratified)", f(report["sample_accuracy"])],
                ["Cohen's kappa on the sample", f(report["cohen_kappa"])],
                ["Predicted other, but the annotator chose a topic", pct(report["other_has_topic_rate"])],
            ],
        ),
        "The sample has the same number of questions per predicted topic, so the unweighted accuracy and kappa "
        "describe the sample, not the population. The weighted accuracy reweights each topic's precision by its "
        "share of all questions.",
        "",
        "## Confusion matrix",
        "",
        "Rows are predicted topics, columns are the annotator's labels.",
        "",
        *table(["Predicted \\ label", *columns], [[f"`{p}`", *[n(confusion[p][h]) for h in columns]] for p in names]),
    ]


def comparison_section(c: dict) -> list[str]:
    first, second = c["annotator"], c["other_annotator"]
    labels = list(c["confusion"])
    return [
        f"## Agreement between {first} and {second}",
        "",
        f"On the {c['both_labelled']} questions both labelled ({c['other_labels']} for {second}). Agreement and "
        f"kappa use the {c['both_clear']} questions where neither chose unclear; the accuracies against the keyword "
        "topics use the same questions, so they can be compared directly.",
        "",
        *table(
            ["Measure", "Value"],
            [
                ["Questions labelled by both", str(c["both_labelled"])],
                ["Questions where neither chose unclear", str(c["both_clear"])],
                ["Raw agreement", f(c["agreement"])],
                ["Raw agreement, counting unclear as a label", f(c["agreement_with_unclear"])],
                ["Cohen's kappa", f(c["cohen_kappa"])],
                [f"{first}: accuracy against the keyword topics", f(c["first_accuracy_vs_keywords"])],
                [f"{second}: accuracy against the keyword topics", f(c["second_accuracy_vs_keywords"])],
            ],
        ),
        f"Rows are {first}'s labels, columns are {second}'s. Only labels that either annotator used are shown.",
        "",
        *table([f"{first} \\ {second}", *labels], [[f"`{r}`", *[n(c["confusion"][r][col]) for col in labels]] for r in labels]),
    ]


lines = [
    *headline(),
    "# Part 4: topic validation",
    "",
    f"Generated by `scripts/validate_topics.py --name {args.name}`. The sample holds up to {topic_config.per_topic} "
    f"questions per predicted topic, drawn with seed {topic_config.seed} after the patterns were frozen, and shown "
    f"without the prediction. {report['rows']} rows: {report['scored']} scored, {report['unclear']} unclear, "
    f"{report['blank']} blank.",
    "",
    *precision_section(),
    *overall_section(),
    *(comparison_section(report["comparison"]) if report["comparison"] else []),
]
(reports / f"{stem}.md").write_text("\n".join(lines), encoding="utf-8")
print(f"Labelled by {annotator}: {report['scored']} scored rows, weighted accuracy {f(report['weighted_accuracy'])}, "
      f"kappa {f(report['cohen_kappa'])}")
if report["comparison"]:
    c = report["comparison"]
    print(f"Agreement with {c['other_annotator']} on {c['both_clear']} rows: {f(c['agreement'])}, kappa {f(c['cohen_kappa'])}")
print(f"Wrote reports/{stem}.md, reports/{stem}.json and reports/part4_validation_labels_{args.name}.csv")
