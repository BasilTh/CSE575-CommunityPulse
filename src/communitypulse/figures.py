"""Part 4 figures for the slides and the report, drawn from the committed Part 4 reports.

Every figure is an object-oriented matplotlib Figure built inside rc_context(STYLE), with no pyplot, so
the output depends only on the reports and the installed matplotlib. Load the input with
load_report("reports"); scripts/plot_topics.py saves the figures. They show aggregates only: no usernames.
Text that quotes the data comes from communitypulse.figure_text.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import ScaledTranslation

from communitypulse import figure_text as text
from communitypulse.figure_data import (  # noqa: F401  (re-exported for callers and tests)
    ALL_ANSWERS,
    GROWTH_WINDOW,
    OTHER,
    ReliancePanel,
    answerer_series,
    axis_limit,
    check_takeaways,
    flagged_topics,
    fragility_rows,
    growth_groups,
    growth_ratio,
    growth_ratios,
    load_report,
    overall_unanswered,
    percent_range,
    planned_rule_count,
    precision_intervals,
    precision_rows,
    quarter_label,
    quarter_position,
    reliance_panels,
    size_rows,
    topic_labels,
    unanswered_rows,
    with_validation_counts,
)

# Palette. Blue always means "relies on few"; orange marks the one thing a chart is about (F4, F5).
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BAND = "#d9d8cf"  # the random-draw band: opaque, a clear step darker than the grid
ACCENT = "#2a78d6"
HIGHLIGHT = "#eb6834"
MUTED = "#898781"
OTHER_GREY = "#c3c2b7"

SIZE = (10.0, 5.625)  # inches: 2000 x 1125 px at DPI
DPI = 200
HAIRLINE = 0.75  # points: 1 CSS px
LINE = 1.5  # points: 2 CSS px
DOT = 7.5  # marker size in points: an 8 px dot plus its ring
RING = 1.5
BAR_HEIGHT = 0.62
TITLE_X = 0.03
LEGEND_Y = 0.84

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "text.color": INK,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.linewidth": HAIRLINE,
    "axes.labelcolor": INK_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.unicode_minus": True,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.pad": 6,
    "ytick.major.pad": 8,
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "svg.hashsalt": "communitypulse-part4",
    "svg.fonttype": "path",
    "path.simplify": False,
}


@contextmanager
def _styled():
    with mpl.rc_context(STYLE):
        yield


def _new_figure() -> Figure:
    return Figure(figsize=SIZE, dpi=DPI, facecolor=SURFACE)


def _header(fig: Figure, title: str, subtitle: str) -> None:
    fig.text(TITLE_X, 0.955, title, fontsize=15, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(TITLE_X, 0.888, subtitle, fontsize=10.5, color=INK_2, ha="left", va="top")


def _footnote(fig: Figure, note: str) -> None:
    fig.text(TITLE_X, 0.022, note, fontsize=8.5, color=INK_2, ha="left", va="bottom")


def _legend_row(fig: Figure, handles: list, ncol: int | None = None) -> None:
    """A one-row legend under the subtitle, left-aligned with the title."""
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(TITLE_X - 0.007, LEGEND_Y), ncol=ncol or len(handles),
        frameon=False, fontsize=9, labelcolor=INK_2, handlelength=1.6, handletextpad=0.5, columnspacing=1.6,
        borderaxespad=0,
    )


def _percent(digits: int = 0) -> FuncFormatter:
    return FuncFormatter(lambda v, _: f"{100 * v:.{digits}f}%")


def _three_way_colour(topic: str, flagged: tuple[str, ...]) -> str:
    if topic == OTHER:
        return OTHER_GREY
    return ACCENT if topic in flagged else MUTED


def _identity_colour(topic: str, flagged: tuple[str, ...]) -> str:
    """Line colour by identity. `other` keeps the plain grey: a lighter line would vanish into the band."""
    return ACCENT if topic in flagged else MUTED


def _bar_axes(fig: Figure, labels: list[str], top: float, bottom: float = 0.09, right: float = 0.95):
    """A ranked horizontal-bar axes: rows top to bottom, a hairline x grid, the baseline as the only spine."""
    fig.subplots_adjust(left=0.25, right=right, top=top, bottom=bottom)
    ax = fig.add_subplot()
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.spines["bottom"].set_visible(False)
    ax.xaxis.grid(True, color=GRID, linewidth=HAIRLINE)
    ax.set_axisbelow(True)
    return ax


def _tip_labels(ax, positions, texts, pad: float) -> None:
    """Values beside the bars, on a surface-coloured backing so a reference line behind them breaks cleanly."""
    backing = dict(boxstyle="square,pad=0.15", facecolor=SURFACE, edgecolor="none")
    for i, (x, label) in enumerate(zip(positions, texts)):
        ax.text(x + pad, i, label, va="center", ha="left", fontsize=9, color=INK, bbox=backing, zorder=5)


def _rule(ax, x: float, label: str) -> None:
    """A labelled vertical reference hairline."""
    ax.axvline(x, color=INK_2, linewidth=HAIRLINE, zorder=3)
    ax.text(x, -0.75, label, ha="center", va="bottom", fontsize=9, color=INK_2)


def plot_sizes(report: dict) -> Figure:
    """F1: share of questions per topic, ranked."""
    rows = size_rows(report)
    flagged = flagged_topics(report)
    shares = [row[2] for row in rows]
    with _styled():
        fig = _new_figure()
        _header(fig, text.title_sizes(report), text.subtitle_sizes(report))
        ax = _bar_axes(fig, [row[1] for row in rows], top=0.81)
        ax.barh(range(len(rows)), shares, height=BAR_HEIGHT, color=[_three_way_colour(r[0], flagged) for r in rows])
        _tip_labels(ax, shares, [f"{100 * s:.1f}%" for s in shares], pad=0.003)
        ax.set_xlim(0, axis_limit(shares))
        ax.xaxis.set_major_formatter(_percent())
    return fig


def _panel_grid(fig: Figure, top: float, sharey: bool, bottom: float = 0.065):
    """3 x 4 small multiples. A shared y axis keeps tick labels on the first column only."""
    left, wspace = (0.055, 0.07) if sharey else (0.065, 0.34)
    fig.subplots_adjust(left=left, right=0.985, top=top, bottom=bottom, wspace=wspace, hspace=0.90)
    return fig.subplots(3, 4, sharex=True, sharey=sharey, squeeze=True).ravel()


def _panel_label(label: str) -> str:
    """Topic labels shortened to fit a small-multiple panel."""
    return label.replace(" and ", " & ")


def _panel_title(ax, title: str, detail: str, indent: float = 0.0) -> None:
    """Two-line panel heading; a negative indent (inches) pulls it left over the panel's own tick labels."""
    at = ax.transAxes + ScaledTranslation(indent, 0, ax.figure.dpi_scale_trans)
    ax.text(0, 1.36, _panel_label(title), transform=at, fontsize=9, fontweight="bold", ha="left", va="bottom")
    ax.text(0, 1.12, detail, transform=at, fontsize=8.5, color=INK_2, ha="left", va="bottom")


def _year_axis(ax, right: float = 2023.65) -> None:
    ax.set_xlim(2019.85, right)
    ax.set_xticks([2020, 2021, 2022, 2023], ["2020", "2021", "2022", "2023"])
    ax.tick_params(labelsize=8.5)


def _line_with_end_dot(ax, x, y, colour: str) -> None:
    ax.plot(x, y, color=colour, linewidth=LINE, zorder=3)
    ax.plot(
        x[-1:], y[-1:], marker="o", markersize=DOT, color=colour, markeredgecolor=SURFACE,
        markeredgewidth=RING, linestyle="none", zorder=4,
    )


def _signed(value: float) -> str:
    return f"{value:+.1f}".replace("-", "−")


def _reliance_panel(ax, panel: ReliancePanel, flagged: tuple[str, ...], top: float) -> None:
    ax.fill_between(panel.x, panel.null_mean, panel.null_p95, color=BAND, linewidth=0, zorder=2)
    ax.plot(panel.x, panel.null_p95, color=AXIS, linewidth=HAIRLINE * 1.4, zorder=2.5)
    _line_with_end_dot(ax, panel.x, panel.observed, _identity_colour(panel.topic, flagged))
    ax.set_ylim(0, top)
    ax.set_yticks([t for t in (0, 0.1, 0.2, 0.3) if t < top])
    ax.yaxis.set_major_formatter(_percent())
    _year_axis(ax)
    quarters = f"{panel.quarters_flagged}/{panel.quarters_eligible} quarters above"
    _panel_title(ax, panel.label, f"{_signed(100 * panel.excess)} pts · {quarters}")
    if panel.topic == OTHER:
        ax.text(0.98, 0.06, "meets rule; mixed bucket", transform=ax.transAxes, fontsize=8, color=INK_2, ha="right")


def _reliance_legend(fig: Figure) -> None:
    _legend_row(fig, [
        Line2D([], [], color=ACCENT, linewidth=LINE * 1.4, label="observed (relies on few)"),
        Line2D([], [], color=MUTED, linewidth=LINE * 1.4, label="observed (other topics)"),
        Patch(facecolor=BAND, linewidth=0, label="random draw, mean to 95th pct"),
        Line2D([], [], color=AXIS, linewidth=HAIRLINE * 2, label="95th pct = threshold"),
    ])


def plot_reliance(report: dict) -> Figure:
    """F2 (headline): observed top-10 share per quarter against the random-draw null, one panel per topic."""
    panels = reliance_panels(report)
    flagged = flagged_topics(report)
    top = axis_limit([v for p in panels for v in (*p.observed, *p.null_p95)])
    with _styled():
        fig = _new_figure()
        _header(fig, text.title_reliance(report), text.subtitle_reliance(report))
        _reliance_legend(fig)
        for ax, panel in zip(_panel_grid(fig, top=0.705, sharey=True, bottom=0.115), panels):
            _reliance_panel(ax, panel, flagged, top)
        _footnote(fig, text.note_reliance(report))
    return fig


def _count_formatter(axis_max: float) -> FuncFormatter:
    if axis_max >= 10_000:
        return FuncFormatter(lambda v, _: f"{v / 1000:.0f}K" if v else "0")
    return FuncFormatter(lambda v, _: f"{v:,.0f}")


def _answerer_panel(ax, label: str, series, ratio: float, colour: str) -> None:
    x = [quarter_position(date) for date, _ in series]
    y = [count for _, count in series]
    _line_with_end_dot(ax, x, y, colour)
    top = axis_limit(y)
    ax.set_ylim(0, top)
    ticks = MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10], integer=True).tick_values(0, top)
    ax.set_yticks([t for t in ticks if 0 <= t <= top])
    ax.yaxis.set_major_formatter(_count_formatter(top))
    ax.yaxis.grid(True, color=GRID, linewidth=HAIRLINE)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=8.5)
    _year_axis(ax, right=2024.3)  # room for the end label beside the last dot
    ax.annotate(
        f"{y[-1]:,}", (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", ha="left", va="center",
        fontsize=8.5, color=INK,
    )
    _panel_title(ax, label, f"×{ratio:.2f}, last {GROWTH_WINDOW} vs first {GROWTH_WINDOW} quarters", indent=-0.34)


def plot_answerers(report: dict) -> Figure:
    """F3: distinct answerers per quarter, one panel per topic in the F2 order, each on its own scale."""
    series = answerer_series(report)
    ratios = growth_ratios(report)
    labels = topic_labels(report)
    flagged = flagged_topics(report)
    with _styled():
        fig = _new_figure()
        _header(fig, text.title_answerers(report), text.subtitle_answerers(report))
        _legend_row(fig, [
            Line2D([], [], color=ACCENT, linewidth=LINE * 1.4, label="relies on few answerers"),
            Line2D([], [], color=MUTED, linewidth=LINE * 1.4, label="other topics"),
        ])
        for ax, panel in zip(_panel_grid(fig, top=0.70, sharey=False), reliance_panels(report)):
            topic = panel.topic
            _answerer_panel(ax, labels[topic], series[topic], ratios[topic], _identity_colour(topic, flagged))
    return fig


def plot_unanswered(report: dict) -> Figure:
    """F4: share of questions with no direct answer per topic, with the rate for questions that kept their body."""
    rows = unanswered_rows(report)
    overall = overall_unanswered(report)
    rates = [row[2] for row in rows]
    dot = dict(marker="o", markersize=DOT, color=INK, markeredgecolor=SURFACE, markeredgewidth=RING, linestyle="none")
    with _styled():
        fig = _new_figure()
        _header(fig, text.title_unanswered(report), text.subtitle_unanswered(report))
        ax = _bar_axes(fig, [row[1] for row in rows], top=0.76)
        colours = [HIGHLIGHT if r[0] == "data_ml" else (OTHER_GREY if r[0] == OTHER else MUTED) for r in rows]
        ax.barh(range(len(rows)), rates, height=BAR_HEIGHT, color=colours, zorder=2)
        ax.plot([r[3] for r in rows], range(len(rows)), zorder=4, **dot)
        _tip_labels(ax, rates, [f"{100 * r:.1f}%" for r in rates], pad=0.004)
        _rule(ax, overall, f"all questions {100 * overall:.1f}%")
        ax.set_xlim(0, axis_limit(rates))
        ax.xaxis.set_major_formatter(_percent())
        handles = [Patch(facecolor=MUTED, label="every question in the topic"), Line2D([], [], label="body not removed", **dot)]
        ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=9, labelcolor=INK_2)
    return fig


def plot_fragility(report: dict) -> Figure:
    """F5: the top-10 inactive rate beside the share of answers written by people who then leave.

    Two dots per row and no connector: one is a rate of people, the other a share of answers, so the
    distance between them means nothing.
    """
    rows = fragility_rows(report)
    positions = [i if row[0] != ALL_ANSWERS else i + 0.7 for i, row in enumerate(rows)]
    dot = dict(marker="o", markersize=DOT, markeredgecolor=SURFACE, markeredgewidth=RING, linestyle="none")
    with _styled():
        fig = _new_figure()
        _header(fig, text.title_fragility(report), text.subtitle_fragility(report))
        _legend_row(fig, [
            Line2D([], [], color=MUTED, label=text.top10_range_label(report), **dot),
            Line2D([], [], color=HIGHLIGHT, label="answers written by people who left", **dot),
        ])
        fig.subplots_adjust(left=0.25, right=0.95, top=0.785, bottom=0.09)
        ax = fig.add_subplot()
        ax.set_yticks(positions, [row[1] for row in rows])
        ax.tick_params(axis="y", labelcolor=INK)
        ax.set_ylim(positions[-1] + 0.6, -0.6)
        for side in ("bottom", "left"):
            ax.spines[side].set_visible(False)
        ax.xaxis.grid(True, color=GRID, linewidth=HAIRLINE)
        ax.set_axisbelow(True)
        ax.plot([r[2] for r in rows], positions, color=MUTED, zorder=3, **dot)
        ax.plot([r[3] for r in rows], positions, color=HIGHLIGHT, zorder=3, **dot)
        for y, row in zip(positions, rows):
            ax.text(row[3] + 0.012, y, f"{100 * row[3]:.0f}%", va="center", ha="left", fontsize=9, color=INK)
        top = axis_limit([r[3] for r in rows])
        ax.set_xlim(-0.012, top)  # a little left of 0 so a 0% dot is not cut in half
        ax.set_xticks([t / 10 for t in range(int(top * 10) + 1)])
        ax.xaxis.set_major_formatter(_percent())
    return fig


def plot_validation(report: dict) -> Figure:
    """F6: precision of each keyword topic against the ChatGPT labels, with Wilson 95% intervals."""
    rows = precision_rows(report)
    flagged = flagged_topics(report)
    intervals = precision_intervals(report)
    values = [row[2] for row in rows]
    lows = [intervals[row[0]][0] for row in rows]
    highs = [intervals[row[0]][1] for row in rows]
    with _styled():
        fig = _new_figure()
        _header(fig, text.title_validation(report), text.subtitle_validation(report))
        ax = _bar_axes(fig, [row[1] for row in rows], top=0.76, bottom=0.115, right=0.93)
        y = range(len(rows))
        ax.barh(y, values, height=BAR_HEIGHT, color=[_three_way_colour(r[0], flagged) for r in rows], zorder=2)
        ax.errorbar(
            values, y, xerr=[[v - lo for v, lo in zip(values, lows)], [hi - v for v, hi in zip(values, highs)]],
            fmt="none", ecolor=INK, elinewidth=HAIRLINE * 1.4, capsize=3, capthick=HAIRLINE * 1.4, zorder=4,
        )
        _tip_labels(ax, highs, [f"{v:.2f}" for v in values], pad=0.012)
        _rule(ax, 0.6, "below 0.6: weaker evidence")
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
        _legend_row(fig, [
            Patch(facecolor=ACCENT, label="relies on few answerers"),
            Patch(facecolor=MUTED, label="other topics"),
            Line2D([], [], color=INK, linewidth=HAIRLINE * 1.4, label="95% Wilson interval"),
        ])
        _footnote(fig, text.note_validation(report))
    return fig


FIGURES = (
    ("part4_sizes", plot_sizes, text.title_sizes),
    ("part4_reliance", plot_reliance, text.title_reliance),
    ("part4_answerers", plot_answerers, text.title_answerers),
    ("part4_unanswered", plot_unanswered, text.title_unanswered),
    ("part4_fragility", plot_fragility, text.title_fragility),
    ("part4_validation", plot_validation, text.title_validation),
)


def save_figure(fig: Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    """Write <stem>.png and <stem>.svg with no timestamps or software tags, so reruns give identical bytes."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png, svg = out_dir / f"{stem}.png", out_dir / f"{stem}.svg"
    with _styled():
        fig.savefig(png, dpi=DPI, format="png", facecolor=SURFACE, metadata={"Software": None})
        fig.savefig(svg, format="svg", facecolor=SURFACE, metadata={"Date": None, "Creator": None})
    return png, svg


def figures_readme(report: dict) -> str:
    """Markdown index of the figures: title and caption for each, linked to the PNG and SVG."""
    captions = text.captions(report)
    lines = [
        "# Part 4 figures",
        "",
        "Written by `python scripts/plot_topics.py` from `reports/part4_topics.json` and "
        "`reports/part4_validation_chatgpt.json`; do not edit by hand. The figures hold aggregates only, "
        "no usernames. Each comes as PNG (2000×1125, for slides) and SVG.",
        "",
    ]
    for stem, _, title in FIGURES:
        lines.append(f"- **{title(report)}** [`{stem}.png`]({stem}.png) · [svg]({stem}.svg). {captions[stem]}")
    counts = report["counts"]
    lines += ["", f"Source: {counts['questions']:,} questions and {counts['direct_answers_to_questions']:,} direct answers.", ""]
    return "\n".join(lines)
