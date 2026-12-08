"""Draw the Part 1 figures from the committed reports.

Run from the project root; it needs only reports/pipeline_report.json and reports/activity_monthly.json,
not data/:

    python scripts/make_part1_figures.py
    python scripts/make_part1_figures.py --out some/other/folder

Writes part1_*.png and part1_*.svg to reports/figures/, in the same style and with the same deterministic
saving as the Part 3 and Part 4 figures. Nothing is recomputed from the data, so a figure cannot disagree
with the reports. The figures hold aggregate counts only, no usernames.
"""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from communitypulse.figures import (
    ACCENT,
    BAR_HEIGHT,
    DOT,
    GRID,
    HAIRLINE,
    HIGHLIGHT,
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

WIDE = (10.0, 5.625)  # 2000 x 1125 px, as Parts 3 and 4

STAGES = ["Whole subreddit archive", "Posted in 2020–2023", "Author not deleted", "Not a bot: kept"]


def _header(fig, title, subtitle):
    fig.text(TITLE_X, 0.955, title, fontsize=15, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(TITLE_X, 0.887, subtitle, fontsize=10.5, color=INK_2, ha="left", va="top", linespacing=1.45)


def _footnote(fig, note):
    fig.text(TITLE_X, 0.022, note, fontsize=8.5, color=INK_2, ha="left", va="bottom")


def _thousands(digits=0):
    return FuncFormatter(lambda v, _: f"{v / 1e6:.{digits}f}M" if v >= 1e6 else f"{v / 1e3:.0f}k" if v else "0")


def funnel_rows(pipeline: dict, kind: str) -> list[int]:
    """Rows left after each stage, for 'comments' or 'posts'. The last value is the kept table."""
    funnel = pipeline["funnel"][kind]
    read = pipeline["ingest"][kind]["rows_read"]
    in_window = funnel["rows"]
    named = in_window - funnel["deleted_author"]
    kept = named - funnel["bot"]
    if kept != funnel["contributor"] or kept != pipeline["tables"][kind]["rows"]:
        raise ValueError(f"{kind}: the funnel does not add up to the kept table ({kept:,} rows)")
    return [read, in_window, named, kept]


def overall_inactive_rate(pipeline: dict) -> tuple[int, float]:
    splits = pipeline["labels"]["by_split"]
    rows = sum(s["rows"] for s in splits)
    return rows, sum(s["rows"] * s["inactive_rate"] for s in splits) / rows


def plot_funnel(pipeline: dict) -> Figure:
    """How the raw archive becomes the cleaned tables, for comments and posts."""
    labelled, rate = overall_inactive_rate(pipeline)
    snapshots = len(pipeline["labels"]["by_snapshot"])
    with mpl.rc_context(STYLE):
        fig = Figure(figsize=WIDE, dpi=200, facecolor=SURFACE)
        _header(
            fig,
            "From the r/learnprogramming archive to the cleaned tables",
            f"Rows left after each cleaning step. The kept rows come from {pipeline['distinct_contributors']:,} "
            f"contributors; {labelled:,} contributor-\nsnapshots across {snapshots} quarterly snapshots are "
            f"labelled active or inactive, and {100 * rate:.1f}% of them go inactive.",
        )
        fig.subplots_adjust(left=0.205, right=0.975, top=0.72, bottom=0.14, wspace=0.12)
        axes = fig.subplots(1, 2, sharey=True)
        for ax, kind in zip(axes, ["comments", "posts"]):
            values = funnel_rows(pipeline, kind)
            colours = [MUTED] * (len(values) - 1) + [ACCENT]
            ax.barh(range(len(values)), values, height=BAR_HEIGHT, color=colours, zorder=2)
            for y, value in enumerate(values):
                ax.text(value + values[0] * 0.015, y, f"{value:,}", va="center", ha="left", fontsize=9, color=INK,
                        zorder=5, bbox=dict(boxstyle="square,pad=0.15", facecolor=SURFACE, edgecolor="none"))
            ax.set_yticks(range(len(STAGES)), STAGES)
            ax.tick_params(axis="y", labelcolor=INK)
            ax.set_ylim(len(STAGES) - 0.5, -0.5)
            ax.set_xlim(0, values[0] * 1.32)
            ax.xaxis.set_major_formatter(_thousands(1))
            ax.spines["bottom"].set_visible(False)
            ax.xaxis.grid(True, color=GRID, linewidth=HAIRLINE)
            ax.set_axisbelow(True)
            ax.set_title(kind.capitalize(), loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=8)
        _footnote(
            fig,
            "Comments and posts whose text was removed by moderators are kept: their author and timing still "
            "count as activity. Bots are listed in configs/pipeline.toml.",
        )
    return fig


def _month_position(month: str) -> float:
    year, number = month.split("-")
    return int(year) + (int(number) - 1) / 12


def _snapshot_position(date: str) -> float:
    year, month, _ = date.split("-")
    return int(year) + (int(month) - 1) / 12


def plot_activity(pipeline: dict, monthly: dict) -> Figure:
    """Monthly activity of the kept contributors, and the share labelled inactive at each snapshot."""
    months = monthly["months"]
    x = [_month_position(m["month"]) for m in months]
    series = [
        ("contributors", "Contributors", ACCENT),
        ("helpers", "Replied to someone", MUTED),
        ("new_contributors", "First time in the subreddit", HIGHLIGHT),
    ]
    snapshots = pipeline["labels"]["by_snapshot"]
    labelled, rate = overall_inactive_rate(pipeline)
    peak = max(months, key=lambda m: m["contributors"])
    sx = [_snapshot_position(s["snapshot_date"]) for s in snapshots]
    sy = [s["inactive_rate"] for s in snapshots]

    with mpl.rc_context(STYLE):
        fig = Figure(figsize=WIDE, dpi=200, facecolor=SURFACE)
        _header(
            fig,
            f"Activity peaked in {peak['month'][:4]}; the inactive share stays between {100 * min(sy):.0f}% "
            f"and {100 * max(sy):.0f}%",
            "Left: people active each month, after removing bots and deleted authors. Right: share of active "
            "contributors\nwho post nothing in the 90 days after each quarterly snapshot.",
        )
        fig.subplots_adjust(left=0.075, right=0.975, top=0.72, bottom=0.13, wspace=0.42)
        left, right = fig.subplots(1, 2, width_ratios=[1.55, 1.0])

        for key, label, colour in series:
            y = [m[key] for m in months]
            left.plot(x, y, color=colour, linewidth=LINE, zorder=3)
            left.plot(x[-1:], y[-1:], marker="o", markersize=DOT, color=colour, markeredgecolor=SURFACE,
                      markeredgewidth=RING, linestyle="none", zorder=4)
            left.text(x[-1] + 0.12, y[-1], label, va="center", ha="left", fontsize=8.5, color=colour)
        left.set_xlim(2019.95, 2025.3)
        left.set_xticks([2020, 2021, 2022, 2023], ["2020", "2021", "2022", "2023"])
        left.set_ylim(0, max(m["contributors"] for m in months) * 1.1)
        left.yaxis.set_major_formatter(_thousands())
        left.yaxis.grid(True, color=GRID, linewidth=HAIRLINE)
        left.set_axisbelow(True)
        left.spines["left"].set_visible(False)
        left.set_title("People per month", loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=8)

        right.axhline(rate, color=INK_2, linewidth=HAIRLINE, zorder=2)
        # Early 2022 is the one stretch where every snapshot sits below the average, so the label fits there.
        right.text(2021.62, rate + 0.03, f"average {100 * rate:.1f}%", fontsize=8.5, color=INK_2, ha="left",
                   va="bottom")
        right.plot(sx, sy, color=ACCENT, linewidth=LINE, zorder=3)
        right.plot(sx, sy, marker="o", markersize=DOT * 0.75, color=ACCENT, markeredgecolor=SURFACE,
                   markeredgewidth=RING, linestyle="none", zorder=4)
        right.set_xlim(2020.0, 2024.0)
        right.set_xticks([2020.25, 2021, 2022, 2023, 2023.75], ["Apr\n2020", "2021", "2022", "2023", "Oct\n2023"])
        right.set_ylim(0, 0.6)
        right.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
        right.yaxis.grid(True, color=GRID, linewidth=HAIRLINE)
        right.set_axisbelow(True)
        right.spines["left"].set_visible(False)
        right.set_title(f"Inactive share · {len(snapshots)} snapshots", loc="left", fontsize=10.5,
                        fontweight="bold", color=INK, pad=8)
        _footnote(
            fig,
            f"Active at a snapshot: at least 5 replies to others in the 90 days before it. {labelled:,} "
            "contributor-snapshots in total; see docs/decisions.md.",
        )
    return fig


FIGURES = [
    ("part1_funnel", lambda p, m: plot_funnel(p)),
    ("part1_activity", plot_activity),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--out", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()
    pipeline = json.loads((args.reports / "pipeline_report.json").read_text(encoding="utf-8"))
    monthly = json.loads((args.reports / "activity_monthly.json").read_text(encoding="utf-8"))
    for stem, plot in FIGURES:
        for path in save_figure(plot(pipeline, monthly), args.out, stem):
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
