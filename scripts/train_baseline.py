"""Train the Part 2 baseline on individual activity features, then run ablations and error analysis.

Run from the project root after scripts/build_features.py:

    python scripts/train_baseline.py          # train and validation only
    python scripts/train_baseline.py --test   # also score the test split, once, at the end of the project

Models are fit on train. Hyperparameters and F1 thresholds are chosen on validation, so the
validation F1 is optimistic. Test stays untouched unless --test is passed.

Writes reports/part2_baseline.md and reports/part2_baseline.json. Neither contains usernames.
"""

import argparse
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from communitypulse.config import load_config, to_timestamp
from communitypulse.evaluation import best_f1_threshold, bootstrap_pr_auc_difference, evaluate
from communitypulse.features import DAY, FEATURE_COLUMNS, FEATURE_GROUPS

parser = argparse.ArgumentParser()
parser.add_argument("--test", action="store_true", help="also evaluate on the test split")
args = parser.parse_args()

config = load_config(Path("configs/pipeline.toml"))
table = pd.read_parquet(config.root / "data" / "features" / "individual_features.parquet")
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


def pr_auc(scores):
    return evaluate(y_val, scores, 0.5)["pr_auc"]


# Tune each model on validation PR-AUC.
logistic_grid = {c: pr_auc(fit_scores(logistic(c), FEATURE_COLUMNS)[1]) for c in [0.01, 0.1, 1.0, 10.0]}
best_c = max(logistic_grid, key=logistic_grid.get)
boosting_grid = {
    (n, leaves): pr_auc(fit_scores(boosting(n, leaves), FEATURE_COLUMNS)[1])
    for n in [100, 300] for leaves in [15, 31]
}
best_boosting = max(boosting_grid, key=boosting_grid.get)
MODELS = {"logistic": lambda: logistic(best_c), "boosting": lambda: boosting(*best_boosting)}


def result(scores, y=y_val, threshold=None):
    if threshold is None:
        threshold = best_f1_threshold(y, scores)
    return evaluate(y, scores, threshold)


# Floors that any model has to beat.
floors = {
    "everyone inactive": {**result(np.ones(len(y_val)), threshold=1.0)},
    "rule: days since last activity": result(validation["days_since_last"].to_numpy()),
    "rule: fewer replies to others": result(-validation["n_replies_to_others"].to_numpy()),
}
floors["everyone inactive"]["roc_auc"] = 0.5

main = {}
scores = {}
fitted = {}
for name, make in MODELS.items():
    fitted[name], scores[name] = fit_scores(make(), FEATURE_COLUMNS)
    main[name] = result(scores[name])

# Ablations: drop one group, or keep only one group, with the same settings as the full model.
ablations = []
for name, make in MODELS.items():
    for group, columns in FEATURE_GROUPS.items():
        kept = [column for column in FEATURE_COLUMNS if column not in columns]
        dropped = fit_scores(make(), kept)[1]
        only = fit_scores(make(), columns)[1]
        low, high = bootstrap_pr_auc_difference(y_val, scores[name], dropped, validation["author"])
        ablations.append(
            {
                "model": name,
                "group": group,
                "drop_pr_auc": pr_auc(dropped),
                "drop_loss": main[name]["pr_auc"] - pr_auc(dropped),
                "drop_loss_ci": [low, high],
                "only_pr_auc": pr_auc(only),
                "drop_f1": result(dropped)["f1"],
            }
        )

# Error analysis for the logistic baseline on validation.
threshold = main["logistic"]["threshold"]
analysis = validation.assign(score=scores["logistic"], predicted=scores["logistic"] >= threshold)
analysis["outcome"] = np.select(
    [analysis["predicted"] & analysis["is_inactive"], analysis["predicted"] & ~analysis["is_inactive"],
     ~analysis["predicted"] & analysis["is_inactive"]],
    ["true positive", "false positive", "false negative"],
    "true negative",
)

# For analysis only: how much each person did in the inactivity window. Never a feature.
comments = pd.read_parquet(config.processed_dir / "comments.parquet", columns=["author", "created_utc"])
posts = pd.read_parquet(config.processed_dir / "posts.parquet", columns=["author", "created_utc"])
events = pd.concat([comments, posts], ignore_index=True)
horizon_counts = []
for snapshot_utc, group in analysis.groupby("snapshot_utc"):
    end = snapshot_utc + config.horizon_days * DAY
    window = events[(events["created_utc"] >= snapshot_utc) & (events["created_utc"] < end)]
    horizon_counts.append(window["author"].value_counts().reindex(group["author"]).fillna(0).set_axis(group.index))
analysis["horizon_events"] = pd.concat(horizon_counts).astype("int64")


def slice_table(column, bins, labels):
    sliced = analysis.assign(bin=pd.cut(analysis[column], bins=bins, labels=labels, right=False))
    rows = []
    for label, group in sliced.groupby("bin", observed=True):
        rows.append(
            {
                "slice": str(label),
                "rows": len(group),
                "inactive_rate": group["is_inactive"].mean(),
                "predicted_inactive": group["predicted"].mean(),
                "error_rate": (group["predicted"] != group["is_inactive"]).mean(),
                "pr_auc": evaluate(group["is_inactive"], group["score"], threshold)["pr_auc"]
                if group["is_inactive"].nunique() == 2 else float("nan"),
            }
        )
    return rows


slices = {
    "days since last activity": slice_table("days_since_last", [0, 7, 30, 60, 91], ["<7", "7-30", "30-60", "60-90"]),
    "comments in the window": slice_table("n_comments", [5, 6, 10, 25, np.inf], ["5", "6-9", "10-24", "25+"]),
    "tenure": slice_table("tenure_days", [0, 90, 365, 3 * 365, np.inf], ["<3 months", "3-12 months", "1-3 years", "3+ years"]),
}
by_snapshot = [
    {"snapshot": snapshot, **{k: v for k, v in evaluate(g["is_inactive"], g["score"], threshold).items()
                              if k in ("rows", "inactive_rate", "pr_auc", "f1")}}
    for snapshot, g in analysis.groupby("snapshot_date")
]
false_positives = analysis[analysis["outcome"] == "false positive"]
fp_returns = false_positives["horizon_events"].value_counts().sort_index()
fp_return_bins = {
    "1 action": int(fp_returns.get(1, 0)),
    "2-3 actions": int(fp_returns.loc[2:3].sum()),
    "4-9 actions": int(fp_returns.loc[4:9].sum()),
    "10+ actions": int(fp_returns.loc[10:].sum()),
}
negatives_returns = analysis.loc[~analysis["is_inactive"], "horizon_events"]
profile = analysis.groupby("outcome")[FEATURE_COLUMNS].median().round(2)
calibration = (
    analysis.assign(decile=pd.qcut(analysis["score"], 10, labels=False, duplicates="drop"))
    .groupby("decile")
    .agg(mean_score=("score", "mean"), inactive_rate=("is_inactive", "mean"), rows=("score", "size"))
    .reset_index()
)
coefficients = pd.Series(fitted["logistic"][-1].coef_[0], index=FEATURE_COLUMNS).sort_values(key=abs, ascending=False)

test_results = None
if args.test:
    y_test = test["is_inactive"].to_numpy()
    test_results = {
        name: evaluate(y_test, fitted[name].predict_proba(test[FEATURE_COLUMNS])[:, 1], main[name]["threshold"])
        for name in MODELS
    }

# ---- Report ----
report = {
    "rows": {"train": len(train), "validation": len(validation), "test": len(test)},
    "tuning": {
        "logistic_C": {str(k): v for k, v in logistic_grid.items()},
        "boosting": {f"max_iter={n}, max_leaf_nodes={leaves}": v for (n, leaves), v in boosting_grid.items()},
        "chosen": {"logistic_C": best_c, "boosting": {"max_iter": best_boosting[0], "max_leaf_nodes": best_boosting[1]}},
    },
    "floors": floors,
    "validation": main,
    "ablations": ablations,
    "error_analysis": {
        "outcomes": analysis["outcome"].value_counts().to_dict(),
        "slices": slices,
        "by_snapshot": by_snapshot,
        "false_positive_actions_in_horizon": fp_return_bins,
        "median_actions_in_horizon_for_people_who_stayed": float(negatives_returns.median()),
        "median_features_by_outcome": profile.to_dict(orient="index"),
        "calibration": calibration.to_dict(orient="records"),
        "logistic_coefficients": coefficients.round(4).to_dict(),
    },
    "test": test_results,
}
reports = config.root / "reports"
(reports / "part2_baseline.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")


def f(x, digits=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def pct(x):
    return f"{100 * x:.1f}%"


lines = [
    "# Part 2 baseline: individual activity",
    "",
    "Generated by `scripts/train_baseline.py`. Positive class: `is_inactive`. Models are fit on train "
    f"({len(train):,} rows); settings and F1 thresholds are chosen on validation ({len(validation):,} rows), "
    "so validation F1 is optimistic. "
    + ("Test results are at the end." if test_results else "The test split has not been scored."),
    "",
    "## Features",
    "",
    "All use only activity before the snapshot: the 90-day observation window, the 90 days before it "
    "for `change_vs_previous`, and first-seen time for tenure.",
    "",
    "| Group | Columns |",
    "|---|---|",
    *[f"| {group} | {', '.join(f'`{c}`' for c in columns)} |" for group, columns in FEATURE_GROUPS.items()],
    "",
    "`change_vs_previous` is log(1 + actions now) − log(1 + actions in the previous 90 days). It is missing "
    "for the 2020-04-01 snapshot, whose previous window predates the data, and the logistic model fills it "
    "with the train median. Topic participation is left for Part 4.",
    "",
    "## Results on validation",
    "",
    "| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall |",
    "|---|---|---|---|---|---|",
    *[
        f"| {name} | {f(r['pr_auc'])} | {f(r['roc_auc'])} | {f(r['f1'])} | {f(r['precision'])} | {f(r['recall'])} |"
        for name, r in {**floors, **{f"**{k}**": v for k, v in main.items()}}.items()
    ],
    "",
    f"Logistic regression uses C = {best_c}. Gradient boosting uses {best_boosting[0]} trees with "
    f"{best_boosting[1]} leaves. About {pct(floors['everyone inactive']['inactive_rate'])} of validation rows are "
    f"inactive, so predicting everyone inactive already scores F1 {f(floors['everyone inactive']['f1'])}. PR-AUC is "
    "the more useful comparison.",
    "",
    "## Ablations",
    "",
    "Change in validation PR-AUC from dropping each group, with a 95% interval from resampling contributors "
    "(200 resamples), and PR-AUC with that group alone.",
    "",
    "| Model | Group | PR-AUC without | Loss | 95% interval | PR-AUC alone |",
    "|---|---|---|---|---|---|",
    *[
        f"| {a['model']} | {a['group']} | {f(a['drop_pr_auc'])} | {f(a['drop_loss'], 4)} | "
        f"{f(a['drop_loss_ci'][0], 4)} to {f(a['drop_loss_ci'][1], 4)} | {f(a['only_pr_auc'])} |"
        for a in ablations
    ],
    "",
    "## Error analysis (logistic, validation)",
    "",
    f"Threshold {f(threshold)}: " + ", ".join(f"{k} {v:,}" for k, v in analysis["outcome"].value_counts().items()) + ".",
    "",
]
for title, rows in slices.items():
    lines += [
        f"**By {title}**",
        "",
        "| Slice | Rows | Inactive | Predicted inactive | Error rate | PR-AUC |",
        "|---|---|---|---|---|---|",
        *[
            f"| {r['slice']} | {r['rows']:,} | {pct(r['inactive_rate'])} | {pct(r['predicted_inactive'])} | "
            f"{pct(r['error_rate'])} | {f(r['pr_auc'])} |"
            for r in rows
        ],
        "",
    ]
lines += [
    "**By snapshot**",
    "",
    "| Snapshot | Rows | Inactive | PR-AUC | F1 |",
    "|---|---|---|---|---|",
    *[f"| {r['snapshot']} | {r['rows']:,} | {pct(r['inactive_rate'])} | {f(r['pr_auc'])} | {f(r['f1'])} |" for r in by_snapshot],
    "",
    "**False positives: how much they did in the next 90 days**",
    "",
    "| Actions in the inactivity window | False positives |",
    "|---|---|",
    *[f"| {k} | {v:,} ({pct(v / max(len(false_positives), 1))}) |" for k, v in fp_return_bins.items()],
    "",
    f"For comparison, people who stayed made a median of {negatives_returns.median():.0f} comments or posts in that window.",
    "",
    "**Median features by outcome**",
    "",
    "| Outcome | " + " | ".join(f"`{c}`" for c in FEATURE_COLUMNS) + " |",
    "|---|" + "---|" * len(FEATURE_COLUMNS),
    *[f"| {outcome} | " + " | ".join(f"{v:g}" for v in row) + " |" for outcome, row in profile.iterrows()],
    "",
    "**Calibration by score decile**",
    "",
    "| Decile | Mean score | Inactive rate | Rows |",
    "|---|---|---|---|",
    *[f"| {int(r.decile) + 1} | {f(r.mean_score)} | {f(r.inactive_rate)} | {r.rows:,} |" for r in calibration.itertuples()],
    "",
    "**Logistic coefficients** (standardized, after a signed log1p; positive means more likely inactive)",
    "",
    "| Feature | Coefficient |",
    "|---|---|",
    *[f"| `{name}` | {value:+.3f} |" for name, value in coefficients.items()],
    "",
]
if test_results:
    lines += [
        "## Test (scored once)",
        "",
        "| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall |",
        "|---|---|---|---|---|---|",
        *[
            f"| {name} | {f(r['pr_auc'])} | {f(r['roc_auc'])} | {f(r['f1'])} | {f(r['precision'])} | {f(r['recall'])} |"
            for name, r in test_results.items()
        ],
        "",
    ]
(reports / "part2_baseline.md").write_text("\n".join(lines), encoding="utf-8")
print("Wrote reports/part2_baseline.md and reports/part2_baseline.json")
for name, r in main.items():
    print(f"{name}: validation PR-AUC {r['pr_auc']:.3f}, F1 {r['f1']:.3f}")
