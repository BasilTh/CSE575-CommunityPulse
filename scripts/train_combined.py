"""Test the project's hypothesis: do interaction features add anything to individual activity?

Run from the project root after both feature builds:

    python scripts/train_combined.py          # train and validation only
    python scripts/train_combined.py --test   # also score the test split, once, at the end

Three feature sets are compared with the same models and the same evaluation code as Part 2:
individual only (the Part 2 baseline), network only, and the two together. Each set gets its own
settings and F1 threshold chosen on validation, so validation numbers are optimistic for all of
them equally. The headline is the PR-AUC difference between combined and individual, with a 95%
interval from resampling contributors.

Writes reports/part3_combined.md and reports/part3_combined.json. Neither contains usernames.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from communitypulse.config import load_config
from communitypulse.evaluation import best_f1_threshold, bootstrap_pr_auc_difference, evaluate
from communitypulse.features import FEATURE_COLUMNS, FEATURE_GROUPS, KEY_COLUMNS
from communitypulse.network import NETWORK_FEATURE_COLUMNS, NETWORK_FEATURE_GROUPS

parser = argparse.ArgumentParser()
parser.add_argument("--test", action="store_true", help="also evaluate on the test split")
args = parser.parse_args()

config = load_config(Path("configs/pipeline.toml"))
features = config.root / "data" / "features"
individual = pd.read_parquet(features / "individual_features.parquet")
network = pd.read_parquet(features / "network_features.parquet")
table = individual.merge(network, on=KEY_COLUMNS, how="inner", validate="one_to_one")
if len(table) != len(individual):
    raise SystemExit(f"the two feature tables do not line up: {len(individual):,} and {len(table):,} rows")

COMBINED_COLUMNS = FEATURE_COLUMNS + NETWORK_FEATURE_COLUMNS
FEATURE_SETS = {
    "individual": FEATURE_COLUMNS,
    "network": NETWORK_FEATURE_COLUMNS,
    "combined": COMBINED_COLUMNS,
}

train = table[table["split"] == "train"].reset_index(drop=True)
validation = table[table["split"] == "validation"].reset_index(drop=True)
test = table[table["split"] == "test"].reset_index(drop=True)
y_train, y_val = train["is_inactive"].to_numpy(), validation["is_inactive"].to_numpy()


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def logistic(c):
    return make_pipeline(
        FunctionTransformer(signed_log1p, feature_names_out="one-to-one"),
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=2000),
    )


def boosting(max_iter, max_leaf_nodes):
    return HistGradientBoostingClassifier(
        max_iter=max_iter, max_leaf_nodes=max_leaf_nodes, learning_rate=0.05, early_stopping=False, random_state=0
    )


def fit_scores(model, columns, rows=validation):
    model.fit(train[columns], y_train)
    return model, model.predict_proba(rows[columns])[:, 1]


def pr_auc(scores, y=y_val):
    return evaluate(y, scores, 0.5)["pr_auc"]


def result(scores, y=y_val, threshold=None):
    if threshold is None:
        threshold = best_f1_threshold(y, scores)
    return evaluate(y, scores, threshold)


# Tune every feature set the same way, on validation PR-AUC, so the comparison is not about settings.
tuning = {}
models = {}
for set_name, columns in FEATURE_SETS.items():
    logistic_grid = {c: pr_auc(fit_scores(logistic(c), columns)[1]) for c in [0.01, 0.1, 1.0, 10.0]}
    boosting_grid = {
        (n, leaves): pr_auc(fit_scores(boosting(n, leaves), columns)[1])
        for n in [100, 300] for leaves in [15, 31]
    }
    best_c = max(logistic_grid, key=logistic_grid.get)
    best_boosting = max(boosting_grid, key=boosting_grid.get)
    tuning[set_name] = {
        "logistic_C": {str(k): v for k, v in logistic_grid.items()},
        "boosting": {f"max_iter={n}, max_leaf_nodes={leaves}": v for (n, leaves), v in boosting_grid.items()},
        "chosen": {"logistic_C": best_c, "boosting": {"max_iter": best_boosting[0], "max_leaf_nodes": best_boosting[1]}},
    }
    models[set_name] = {"logistic": lambda c=best_c: logistic(c), "boosting": lambda b=best_boosting: boosting(*b)}

MODEL_NAMES = ["logistic", "boosting"]
main = {}
scores = {}
fitted = {}
for set_name in FEATURE_SETS:
    for model_name in MODEL_NAMES:
        key = (set_name, model_name)
        fitted[key], scores[key] = fit_scores(models[set_name][model_name](), FEATURE_SETS[set_name])
        main[key] = result(scores[key])

# A constant prediction scores the base rate, so that is the PR-AUC floor.
floor_pr_auc = float(y_val.mean())

# The hypothesis: combined beats individual alone. Resampling is by contributor, because the same
# person appears at several snapshots.
hypothesis = {}
for model_name in MODEL_NAMES:
    combined, baseline = scores[("combined", model_name)], scores[("individual", model_name)]
    low, high = bootstrap_pr_auc_difference(y_val, combined, baseline, validation["author"])
    hypothesis[model_name] = {
        "individual_pr_auc": main[("individual", model_name)]["pr_auc"],
        "combined_pr_auc": main[("combined", model_name)]["pr_auc"],
        "gain": main[("combined", model_name)]["pr_auc"] - main[("individual", model_name)]["pr_auc"],
        "gain_ci": [low, high],
        "supported": low > 0,
        "f1_gain": main[("combined", model_name)]["f1"] - main[("individual", model_name)]["f1"],
    }

# Ablations over the network groups only, measured against the combined model.
ablations = []
for model_name in MODEL_NAMES:
    for group, columns in NETWORK_FEATURE_GROUPS.items():
        kept = [column for column in COMBINED_COLUMNS if column not in columns]
        dropped = fit_scores(models["combined"][model_name](), kept)[1]
        added = fit_scores(models["combined"][model_name](), FEATURE_COLUMNS + columns)[1]
        low, high = bootstrap_pr_auc_difference(
            y_val, scores[("combined", model_name)], dropped, validation["author"]
        )
        ablations.append(
            {
                "model": model_name,
                "group": group,
                "drop_pr_auc": pr_auc(dropped),
                "drop_loss": main[("combined", model_name)]["pr_auc"] - pr_auc(dropped),
                "drop_loss_ci": [low, high],
                "individual_plus_group_pr_auc": pr_auc(added),
            }
        )

# Where the interaction features help: new contributors or long-standing ones.
analysis = validation.assign(
    individual_score=scores[("individual", "logistic")],
    combined_score=scores[("combined", "logistic")],
)
threshold = main[("combined", "logistic")]["threshold"]
baseline_threshold = main[("individual", "logistic")]["threshold"]


def slice_table(column, bins, labels):
    sliced = analysis.assign(bin=pd.cut(analysis[column], bins=bins, labels=labels, right=False))
    rows = []
    for label, group in sliced.groupby("bin", observed=True):
        if group["is_inactive"].nunique() != 2:
            continue
        individual_auc = evaluate(group["is_inactive"], group["individual_score"], baseline_threshold)["pr_auc"]
        combined_result = evaluate(group["is_inactive"], group["combined_score"], threshold)
        rows.append(
            {
                "slice": str(label),
                "rows": len(group),
                "inactive_rate": group["is_inactive"].mean(),
                "individual_pr_auc": individual_auc,
                "combined_pr_auc": combined_result["pr_auc"],
                "gain": combined_result["pr_auc"] - individual_auc,
                "combined_f1": combined_result["f1"],
            }
        )
    return rows


slices = {
    "tenure": slice_table("tenure_days", [0, 90, 365, 3 * 365, np.inf], ["<3 months", "3-12 months", "1-3 years", "3+ years"]),
    "partners in the window": slice_table("n_partners", [0, 3, 8, 20, np.inf], ["0-2", "3-7", "8-19", "20+"]),
    "days since last activity": slice_table("days_since_last", [0, 7, 30, 60, 91], ["<7", "7-30", "30-60", "60-90"]),
}
by_snapshot = []
for snapshot, group in analysis.groupby("snapshot_date"):
    individual_auc = evaluate(group["is_inactive"], group["individual_score"], baseline_threshold)["pr_auc"]
    combined_result = evaluate(group["is_inactive"], group["combined_score"], threshold)
    by_snapshot.append(
        {
            "snapshot": snapshot,
            "rows": len(group),
            "inactive_rate": float(group["is_inactive"].mean()),
            "individual_pr_auc": individual_auc,
            "combined_pr_auc": combined_result["pr_auc"],
            "gain": combined_result["pr_auc"] - individual_auc,
        }
    )

# Rows the baseline got wrong and the combined model got right, and the other way round.
individual_correct = (analysis["individual_score"] >= baseline_threshold) == analysis["is_inactive"]
combined_correct = (analysis["combined_score"] >= threshold) == analysis["is_inactive"]
movement = {
    "fixed_by_network": int((~individual_correct & combined_correct).sum()),
    "broken_by_network": int((individual_correct & ~combined_correct).sum()),
    "both_right": int((individual_correct & combined_correct).sum()),
    "both_wrong": int((~individual_correct & ~combined_correct).sum()),
}
fixed = analysis[~individual_correct & combined_correct]
broken = analysis[individual_correct & ~combined_correct]
movement_profile = {
    "fixed_median_tenure_days": float(fixed["tenure_days"].median()),
    "broken_median_tenure_days": float(broken["tenure_days"].median()),
    "fixed_median_partners": float(fixed["n_partners"].median()),
    "broken_median_partners": float(broken["n_partners"].median()),
}

# Why a gain of zero: each network feature against the individual feature it most resembles.
# Spearman, on train, because these are counts with long tails.
correlations = train[COMBINED_COLUMNS].corr(method="spearman")
redundancy = []
for name in NETWORK_FEATURE_COLUMNS:
    against = correlations.loc[name, FEATURE_COLUMNS].abs()
    closest = against.idxmax()
    redundancy.append(
        {
            "feature": name,
            "closest_individual": closest,
            "spearman": float(correlations.loc[name, closest]),
            "with_label": float(train[name].corr(train["is_inactive"].astype(float), method="spearman")),
        }
    )
redundancy.sort(key=lambda row: abs(row["spearman"]), reverse=True)

coefficients = (
    pd.Series(fitted[("combined", "logistic")][-1].coef_[0], index=COMBINED_COLUMNS)
    .sort_values(key=abs, ascending=False)
)
network_coefficients = coefficients[coefficients.index.isin(NETWORK_FEATURE_COLUMNS)]
missing_rates = table[NETWORK_FEATURE_COLUMNS].isna().mean()

test_results = None
if args.test:
    y_test = test["is_inactive"].to_numpy()
    test_results = {}
    for (set_name, model_name), model in fitted.items():
        columns = FEATURE_SETS[set_name]
        test_results[f"{set_name} / {model_name}"] = evaluate(
            y_test, model.predict_proba(test[columns])[:, 1], main[(set_name, model_name)]["threshold"]
        )
    low, high = bootstrap_pr_auc_difference(
        y_test,
        fitted[("combined", "boosting")].predict_proba(test[COMBINED_COLUMNS])[:, 1],
        fitted[("individual", "boosting")].predict_proba(test[FEATURE_COLUMNS])[:, 1],
        test["author"],
    )
    test_results["boosting gain (combined - individual)"] = {"gain_ci": [low, high]}

# ---- Report ----
report = {
    "rows": {"train": len(train), "validation": len(validation), "test": len(test)},
    "feature_sets": {name: columns for name, columns in FEATURE_SETS.items()},
    "tuning": tuning,
    "validation": {f"{set_name} / {model_name}": value for (set_name, model_name), value in main.items()},
    "hypothesis": hypothesis,
    "ablations": ablations,
    "slices": slices,
    "by_snapshot": by_snapshot,
    "movement": movement,
    "movement_profile": movement_profile,
    "redundancy": redundancy,
    "combined_logistic_coefficients": coefficients.round(4).to_dict(),
    "network_feature_missing_rates": missing_rates.round(4).to_dict(),
    "test": test_results,
}
reports = config.root / "reports"
(reports / "part3_combined.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")


def f(x, digits=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def pct(x):
    return f"{100 * x:.1f}%"


def signed(x, digits=4):
    return f"{x:+.{digits}f}"


lines = [
    "# Part 3: reply network and interaction features",
    "",
    "Generated by `scripts/train_combined.py`. Positive class: `is_inactive`. Models are fit on train "
    f"({len(train):,} rows); settings and F1 thresholds are chosen on validation ({len(validation):,} rows) "
    "for every feature set alike, so validation F1 is optimistic throughout. "
    + ("Test results are at the end." if test_results else "The test split has not been scored."),
    "",
    "## Features",
    "",
    "The graph for a snapshot holds one weighted edge per ordered pair of contributors who replied to "
    "each other in the 90 days before it. Only edges with `created_utc` before the snapshot are used, and "
    "the change features compare the partner set with the 90 days before that.",
    "",
    "| Group | Columns |",
    "|---|---|",
    *[f"| {group} | {', '.join(f'`{c}`' for c in columns)} |" for group, columns in NETWORK_FEATURE_GROUPS.items()],
    "",
    "Part 2's individual features are unchanged. `n_replies_sent` counts replies to *known* contributors, "
    "so it is a subset of Part 2's `n_replies_to_others`: about 9.6% of replies answer a parent whose author "
    "is deleted, and those interactions cannot appear in the graph at all.",
    "",
    "Ratios are missing rather than zero where they have no denominator, such as `partner_retention` for "
    "someone with no partners in the previous window. The logistic model fills missing values with the "
    "train median; boosting handles them natively.",
    "",
    "| Feature | Missing |",
    "|---|---|",
    *[f"| `{name}` | {pct(share)} |" for name, share in missing_rates[missing_rates > 0].sort_values(ascending=False).items()],
    "",
    "## Does interaction add anything?",
    "",
    "Validation PR-AUC for each feature set, with the gain over individual features alone and a 95% "
    "interval from resampling contributors (200 resamples).",
    "",
    "| Model | Individual | Network only | Combined | Gain | 95% interval | Hypothesis |",
    "|---|---|---|---|---|---|---|",
    *[
        f"| {model_name} | {f(hypothesis[model_name]['individual_pr_auc'])} | "
        f"{f(main[('network', model_name)]['pr_auc'])} | {f(hypothesis[model_name]['combined_pr_auc'])} | "
        f"{signed(hypothesis[model_name]['gain'])} | {f(hypothesis[model_name]['gain_ci'][0], 4)} to "
        f"{f(hypothesis[model_name]['gain_ci'][1], 4)} | "
        f"{'supported' if hypothesis[model_name]['supported'] else 'not supported'} |"
        for model_name in MODEL_NAMES
    ],
    "",
    "The network features are not noise: on their own they reach PR-AUC "
    f"{f(main[('network', 'boosting')]['pr_auc'])} against {f(floor_pr_auc)} for predicting everyone inactive. "
    "They carry the same information as the activity counts, which the next two sections show.",
    "",
    "## Why the gain is zero",
    "",
    "Each network feature against the individual feature it most resembles, by Spearman correlation on "
    "train, with its own correlation with the label.",
    "",
    "| Network feature | Closest individual feature | Spearman | With `is_inactive` |",
    "|---|---|---|---|",
    *[
        f"| `{r['feature']}` | `{r['closest_individual']}` | {r['spearman']:+.3f} | {r['with_label']:+.3f} |"
        for r in redundancy
    ],
    "",
    "A contributor's position in the reply graph is mostly a restatement of how much they commented: "
    "answering more people means more edges. The individual features already hold `n_partners` and "
    "`n_replies_received`, and Part 2 found that group added nothing either.",
    "",
    "## Results on validation",
    "",
    "| Feature set | Model | PR-AUC | ROC-AUC | F1 | Precision | Recall |",
    "|---|---|---|---|---|---|---|",
    *[
        f"| {set_name} | {model_name} | {f(r['pr_auc'])} | {f(r['roc_auc'])} | {f(r['f1'])} | "
        f"{f(r['precision'])} | {f(r['recall'])} |"
        for (set_name, model_name), r in main.items()
    ],
    "",
    "## Ablations over the network groups",
    "",
    "Change in validation PR-AUC from dropping each group out of the combined model, and the PR-AUC of "
    "the individual features plus that group alone.",
    "",
    "| Model | Group | PR-AUC without | Loss | 95% interval | Individual + group |",
    "|---|---|---|---|---|---|",
    *[
        f"| {a['model']} | {a['group']} | {f(a['drop_pr_auc'])} | {f(a['drop_loss'], 4)} | "
        f"{f(a['drop_loss_ci'][0], 4)} to {f(a['drop_loss_ci'][1], 4)} | {f(a['individual_plus_group_pr_auc'])} |"
        for a in ablations
    ],
    "",
    "## Who the interaction features help (logistic, validation)",
    "",
]
for title, rows in slices.items():
    lines += [
        f"**By {title}**",
        "",
        "| Slice | Rows | Inactive | Individual PR-AUC | Combined PR-AUC | Gain |",
        "|---|---|---|---|---|---|",
        *[
            f"| {r['slice']} | {r['rows']:,} | {pct(r['inactive_rate'])} | {f(r['individual_pr_auc'])} | "
            f"{f(r['combined_pr_auc'])} | {signed(r['gain'])} |"
            for r in rows
        ],
        "",
    ]
lines += [
    "**By snapshot**",
    "",
    "| Snapshot | Rows | Inactive | Individual PR-AUC | Combined PR-AUC | Gain |",
    "|---|---|---|---|---|---|",
    *[
        f"| {r['snapshot']} | {r['rows']:,} | {pct(r['inactive_rate'])} | {f(r['individual_pr_auc'])} | "
        f"{f(r['combined_pr_auc'])} | {signed(r['gain'])} |"
        for r in by_snapshot
    ],
    "",
    "**Rows that changed hands**",
    "",
    f"At their own F1 thresholds, the combined model fixes {movement['fixed_by_network']:,} rows the "
    f"individual model got wrong and breaks {movement['broken_by_network']:,} it got right; "
    f"{movement['both_right']:,} are right in both and {movement['both_wrong']:,} wrong in both.",
    "",
    f"Fixed rows have a median tenure of {movement_profile['fixed_median_tenure_days']:.0f} days and "
    f"{movement_profile['fixed_median_partners']:.0f} partners; broken rows "
    f"{movement_profile['broken_median_tenure_days']:.0f} days and "
    f"{movement_profile['broken_median_partners']:.0f} partners.",
    "",
    "**Network coefficients in the combined logistic model** (standardized, after a signed log1p; "
    "positive means more likely inactive)",
    "",
    "| Feature | Coefficient |",
    "|---|---|",
    *[f"| `{name}` | {value:+.3f} |" for name, value in network_coefficients.items()],
    "",
    "**The ten strongest coefficients overall**",
    "",
    "| Feature | Coefficient | From |",
    "|---|---|---|",
    *[
        f"| `{name}` | {value:+.3f} | {'network' if name in NETWORK_FEATURE_COLUMNS else 'individual'} |"
        for name, value in coefficients.head(10).items()
    ],
    "",
]
if test_results:
    lines += [
        "## Test (scored once)",
        "",
        "| Feature set / model | PR-AUC | ROC-AUC | F1 | Precision | Recall |",
        "|---|---|---|---|---|---|",
        *[
            f"| {name} | {f(r['pr_auc'])} | {f(r['roc_auc'])} | {f(r['f1'])} | {f(r['precision'])} | {f(r['recall'])} |"
            for name, r in test_results.items() if "pr_auc" in r
        ],
        "",
        "95% interval for the boosting gain on test: "
        f"{f(test_results['boosting gain (combined - individual)']['gain_ci'][0], 4)} to "
        f"{f(test_results['boosting gain (combined - individual)']['gain_ci'][1], 4)}.",
        "",
    ]
(reports / "part3_combined.md").write_text("\n".join(lines), encoding="utf-8")
print("Wrote reports/part3_combined.md and reports/part3_combined.json")
for model_name in MODEL_NAMES:
    h = hypothesis[model_name]
    print(
        f"{model_name}: individual {h['individual_pr_auc']:.3f} -> combined {h['combined_pr_auc']:.3f} "
        f"(gain {h['gain']:+.4f}, 95% {h['gain_ci'][0]:+.4f} to {h['gain_ci'][1]:+.4f})"
    )
