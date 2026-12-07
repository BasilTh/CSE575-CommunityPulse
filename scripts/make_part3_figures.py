"""Draw the Part 3 figures from the committed report.

Run from the project root; it needs only reports/part3_combined.json, not data/:

    python scripts/make_part3_figures.py
    python scripts/make_part3_figures.py --out some/other/folder

Writes part3_*.png and part3_*.svg to reports/figures/, in the same style and with the same
deterministic saving as the Part 4 figures, so the two sets sit together in the report. Nothing is
recomputed here, so a figure cannot disagree with the report. The test panel appears only once the
report holds test results.
"""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from communitypulse.figures import (
    ACCENT,
    BAR_HEIGHT,
    DOT,
    GRID,
    HAIRLINE,
    INK,
    INK_2,
    LINE,
    MUTED,
    RING,
    STYLE,
    SURFACE,
    TITLE_X,
    save_figure,
)

# Part 4 reserves blue for "relies on few" and orange for the one thing a chart is about. Here the
# two hues carry the two models instead, which is the only identity either figure needs.
MODELS = ["logistic", "boosting"]
MODEL_COLORS = {"logistic": ACCENT, "boosting": "#eb6834"}
SET_LABELS = {"individual": "Individual", "network": "Network", "combined": "Combined"}

WIDE = (10.0, 5.625)  # 2000 x 1125 px, as Part 4
TALL = (10.0, 7.5)  # 2000 x 1500 px: seventeen rows need the height


def _header(fig, title, subtitle):
    fig.text(TITLE_X, 0.955, title, fontsize=15, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(TITLE_X, 0.887, subtitle, fontsize=10.5, color=INK_2, ha="left", va="top", linespacing=1.45)


def _grid_axes(ax, labels, invert=True):
    """Rows top to bottom, a hairline x grid, the baseline as the only spine."""
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(axis="y", labelcolor=INK)
    if invert:
        ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.spines["bottom"].set_visible(False)
    ax.xaxis.grid(True, color=GRID, linewidth=HAIRLINE)
    ax.set_axisbelow(True)


def _tip_label(ax, x, y, label, pad):
    """A value beside a bar, on a surface-coloured backing so a reference line breaks cleanly behind it."""
    ax.text(x + pad, y, label, va="center", ha="left", fontsize=8.5, color=INK, zorder=5,
            bbox=dict(boxstyle="square,pad=0.15", facecolor=SURFACE, edgecolor="none"))


def plot_comparison(report: dict) -> Figure:
    """The headline: individual only against individual plus the network, and the gain against zero."""
    splits = [("Validation", report["validation"])]
    if report.get("test"):
        splits.append(("Test", report["test"]))
    sets = list(SET_LABELS)

    with mpl.rc_context(STYLE):
        fig = Figure(figsize=WIDE, dpi=200, facecolor=SURFACE)
        _header(
            fig,
            "Interaction features do not improve on individual activity",
            "PR-AUC for the individual features, the reply-network features, and both together. Same models and\n"
            "evaluation code as Part 2; thresholds chosen on validation. Intervals are 95%, resampling contributors.\n"
            "The hairline marks the floor: predicting everyone inactive.",
        )
        fig.subplots_adjust(left=0.105, right=0.995, top=0.675, bottom=0.135, wspace=0.42)
        axes = fig.subplots(1, len(splits) + 1, width_ratios=[1.0] * len(splits) + [1.3])

        # Only three rows per panel, so the band is wide: hold the bars near 24px and leave the rest air.
        thickness, step = 0.13, 0.15
        for column, (split_name, results) in enumerate(splits):
            ax = axes[column]
            _grid_axes(ax, [SET_LABELS[s] for s in sets])
            for index, model in enumerate(MODELS):
                values = [results[f"{s} / {model}"]["pr_auc"] for s in sets]
                offset = (index - (len(MODELS) - 1) / 2) * step
                ax.barh([y + offset for y in range(len(sets))], values, height=thickness,
                        color=MODEL_COLORS[model], zorder=2)
                for y, value in enumerate(values):
                    _tip_label(ax, value, y + offset, f"{value:.3f}", pad=0.02)

            floor = results[f"individual / {MODELS[0]}"]["inactive_rate"]
            ax.axvline(floor, color=INK_2, linewidth=HAIRLINE, zorder=3)
            ax.set_xlim(0, 1.0)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
            rows = results[f"individual / {MODELS[0]}"]["rows"]
            ax.set_xlabel(f"PR-AUC · {split_name.lower()}, {rows:,} rows · floor {floor:.3f}",
                          fontsize=9.5, labelpad=7)

        # The gain needs its own scale: at the scale of the bars it is invisible, which is the finding.
        ax = axes[len(splits)]
        gains = [
            (model, report["hypothesis"][model]["gain"], report["hypothesis"][model]["gain_ci"], "validation")
            for model in MODELS
        ]
        if report.get("test"):
            interval = report["test"].get("boosting gain (combined - individual)", {}).get("gain_ci")
            if interval:
                gain = (report["test"]["combined / boosting"]["pr_auc"]
                        - report["test"]["individual / boosting"]["pr_auc"])
                gains.append(("boosting", gain, interval, "test"))

        _grid_axes(ax, [f"{model}\n{split}" for model, _, _, split in gains])
        span = max(max(abs(low), abs(high)) for _, _, (low, high), _ in gains) * 1.35
        for y, (model, gain, (low, high), _) in enumerate(gains):
            colour = MODEL_COLORS[model]
            ax.plot([low, high], [y, y], color=colour, linewidth=LINE, solid_capstyle="round", zorder=2)
            ax.plot([gain], [y], marker="o", markersize=DOT, color=colour, markeredgecolor=SURFACE,
                    markeredgewidth=RING, zorder=4)
            ax.text(0, y - 0.34, f"{gain:+.4f}   [{low:+.4f}, {high:+.4f}]", ha="center", va="bottom",
                    fontsize=8.5, color=INK, zorder=5,
                    bbox=dict(boxstyle="square,pad=0.15", facecolor=SURFACE, edgecolor="none"))
        ax.axvline(0, color=INK_2, linewidth=HAIRLINE, zorder=3)
        ax.set_xlim(-span, span)
        ax.set_xlabel("PR-AUC gain from adding the network\nfeatures · every interval crosses zero",
                      fontsize=9.5, labelpad=7)

        fig.legend(
            handles=[Line2D([], [], marker="s", linestyle="none", markersize=8,
                            color=MODEL_COLORS[m], label=m) for m in MODELS],
            loc="upper left", bbox_to_anchor=(TITLE_X - 0.007, 0.755), ncol=len(MODELS), frameon=False,
            fontsize=9, labelcolor=INK_2, handletextpad=0.5, columnspacing=1.6, borderaxespad=0,
        )
    return fig


def plot_redundancy(report: dict) -> Figure:
    """Why the gain is zero: the network features restate the individual ones."""
    rows = report["redundancy"]
    labels = [f"{r['feature']}  →  {r['closest_individual']}" for r in rows]
    overlaps = [abs(r["spearman"]) for r in rows]
    with_label = [abs(r["with_label"]) for r in rows]
    strong = sum(1 for value in overlaps if value > 0.85)

    with mpl.rc_context(STYLE):
        fig = Figure(figsize=TALL, dpi=200, facecolor=SURFACE)
        _header(
            fig,
            "Graph position mostly restates how much someone commented",
            f"Each network feature against the individual feature it most resembles, by Spearman correlation on "
            f"train. {strong} of the {len(rows)}\noverlap above 0.85, so the combined model has little left to "
            "learn. The panels carry different scales: these\nfeatures do hold signal, it is just not new signal.",
        )
        # The row labels are two feature names wide, so the left margin has to be generous.
        fig.subplots_adjust(left=0.305, right=0.985, top=0.775, bottom=0.075, wspace=0.05)
        axes = fig.subplots(1, 2, sharey=True, width_ratios=[1.6, 1.0])

        for ax, (values, colour, label, pad) in zip(
            axes,
            [(overlaps, ACCENT, "|Spearman| with the closest individual feature", 0.012),
             (with_label, MUTED, "|Spearman| with is_inactive", 0.004)],
        ):
            _grid_axes(ax, labels)
            ax.barh(range(len(rows)), values, height=BAR_HEIGHT, color=colour, zorder=2)
            ax.set_xlim(0, max(values) * 1.18)
            ax.set_xlabel(label, fontsize=9.5, labelpad=7)

        for y, row in enumerate(rows):
            _tip_label(axes[0], abs(row["spearman"]), y, f"{row['spearman']:+.3f}", pad=0.012)
            _tip_label(axes[1], abs(row["with_label"]), y, f"{row['with_label']:+.3f}", pad=0.004)

        axes[0].axvline(0.85, color=INK_2, linewidth=HAIRLINE, zorder=3)
        axes[0].text(0.85, -0.95, "0.85", ha="center", va="bottom", fontsize=8.5, color=INK_2)
        axes[0].tick_params(axis="y", labelsize=8)
        for tick in axes[0].get_yticklabels():
            tick.set_family("monospace")
    return fig


FIGURES = (("part3_individual_vs_network", plot_comparison), ("part3_redundancy", plot_redundancy))

parser = argparse.ArgumentParser()
parser.add_argument("--report", type=Path, default=Path("reports/part3_combined.json"))
parser.add_argument("--out", type=Path, default=Path("reports/figures"))
args = parser.parse_args()

report = json.loads(args.report.read_text(encoding="utf-8"))
for stem, plot in FIGURES:
    for path in save_figure(plot(report), args.out, stem):
        print(path)
