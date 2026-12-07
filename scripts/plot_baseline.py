import json
from pathlib import Path

from communitypulse.figures import (
    ACCENT,
    BAR_HEIGHT,
    MUTED,
    OTHER_GREY,
    _bar_axes,
    _footnote,
    _header,
    _new_figure,
    _styled,
    _tip_labels,
    save_figure,
)

report = json.loads(Path("reports/part2_baseline.json").read_text(encoding="utf-8"))
floors, models = report["floors"], report["validation"]

rows = [
    ("Gradient boosting", models["boosting"]["pr_auc"], ACCENT),
    ("Logistic regression (baseline)", models["logistic"]["pr_auc"], ACCENT),
    ("Rule: days since last activity", floors["rule: days since last activity"]["pr_auc"], MUTED),
    ("Rule: fewer replies to others", floors["rule: fewer replies to others"]["pr_auc"], MUTED),
    ("Everyone inactive", floors["everyone inactive"]["pr_auc"], OTHER_GREY),
]
values = [value for _, value, _ in rows]

with _styled():
    fig = _new_figure()
    _header(
        fig,
        "Both models beat the simple rules at predicting who goes inactive",
        f"Validation PR-AUC, {report['rows']['validation']:,} contributor snapshots "
        f"({100 * floors['everyone inactive']['inactive_rate']:.1f}% inactive). Higher is better.",
    )
    ax = _bar_axes(fig, [label for label, _, _ in rows], top=0.80, bottom=0.12)
    ax.barh(range(len(rows)), values, height=BAR_HEIGHT, color=[colour for _, _, colour in rows])
    _tip_labels(ax, values, [f"{value:.3f}" for value in values], pad=0.008)
    ax.set_xlim(0, 1)
    _footnote(
        fig,
        "Models fit on train, settings chosen on validation. Everyone inactive scores the inactive rate.",
    )

for path in save_figure(fig, Path("reports/figures"), "part2_models_vs_rules"):
    print(path)
