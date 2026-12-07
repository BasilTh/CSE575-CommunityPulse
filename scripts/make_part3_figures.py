"""Part 3 figures for the report, drawn from reports/part3_combined.json.

Run from the project root after scripts/train_combined.py:

    python scripts/make_part3_figures.py

Writes PNG (200 dpi) and SVG of each figure into reports/figures/:

    part3_individual_vs_network  the headline comparison, plus the gain and its 95% interval
    part3_redundancy             why the gain is zero: each network feature against its closest
                                 individual feature, and against the label

Nothing is recomputed here, so the figures always agree with the report. They read the test
section when it is present and fall back to validation alone when it is not.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch

from communitypulse.config import load_config

# Palette: the validated categorical slots 1 and 2 for the two models, and the chart chrome.
# Figure 2 uses the emphasis pattern instead: slot 1 for the point, the de-emphasis gray for context.
BLUE, ORANGE = "#2a78d6", "#eb6834"
GRAY = "#898781"
SURFACE = "#fcfcfb"
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"

MODELS = ["logistic", "boosting"]
MODEL_COLORS = {"logistic": BLUE, "boosting": ORANGE}
SET_LABELS = {"individual": "Individual only", "network": "Network only", "combined": "Individual + network"}

# Saved at 200 dpi, so 12 canvas pixels is the 24-pixel cap on how thick a bar may be.
BAR_CAP_PX, BAR_GAP_PX = 12, 2

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "svg.fonttype": "none",
    }
)


def style(ax, grid_axis="x"):
    """Hairline solid grid, recessive axes, no box."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.8)
        ax.spines[side].set_color(BASELINE)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=8)


def _px(ax, pixels, axis):
    """How many data units `pixels` covers on this axis, for mark specs given in px."""
    bbox = ax.get_window_extent()
    if axis == "x":
        low, high = ax.get_xlim()
        return pixels * (high - low) / bbox.width
    low, high = ax.get_ylim()
    return pixels * (high - low) / bbox.height


def rounded_bar(ax, start, centre, length, thickness, color, horizontal=True, radius_px=4):
    """A bar with a 4px rounded data-end, square at the baseline, as the mark spec asks.

    `start` is the baseline, `length` the signed extent, `centre` the middle of the band.
    """
    axis = "x" if horizontal else "y"
    radius = min(_px(ax, radius_px, axis), abs(length)) * (1 if length >= 0 else -1)
    lo, hi = centre - thickness / 2, centre + thickness / 2
    end = start + length
    corner = end - radius
    if horizontal:
        points = [(start, lo), (corner, lo), (end, lo), (end, centre), (end, hi), (corner, hi), (start, hi)]
    else:
        points = [(lo, start), (lo, corner), (lo, end), (centre, end), (hi, end), (hi, corner), (hi, start)]
    codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.CURVE3,
             MplPath.CURVE3, MplPath.LINETO]
    ax.add_patch(
        PathPatch(MplPath(points + [points[0]], codes + [MplPath.CLOSEPOLY]),
                  facecolor=color, edgecolor="none", zorder=2)
    )


def bar_thickness(ax, axis="y", per_band=1, band=1.0):
    """At or under the pixel cap, leaving a 2px surface gap between neighbours."""
    return min(band / per_band - _px(ax, BAR_GAP_PX, axis), _px(ax, BAR_CAP_PX, axis))


def figure_comparison(report, path):
    """Individual only vs. with the network: the bars, then the gain against zero."""
    splits = [("Validation", report["validation"])]
    if report.get("test"):
        splits.append(("Test", report["test"]))

    figure = plt.figure(figsize=(4.3 * len(splits) + 4.6, 3.5))
    axes = figure.subplots(1, len(splits) + 1, width_ratios=[1.0] * len(splits) + [1.25])
    figure.subplots_adjust(left=0.105, right=0.985, top=0.70, bottom=0.165, wspace=0.42)
    sets = list(SET_LABELS)

    for column, (split_name, results) in enumerate(splits):
        ax = axes[column]
        # Extra headroom above the top group, so the base-rate note never sits on a bar.
        ax.set_ylim(-0.62, len(sets) + 0.12)
        ax.set_xlim(0, 1.0)
        style(ax)
        figure.canvas.draw()

        thickness = bar_thickness(ax, per_band=len(MODELS))
        step = thickness + _px(ax, BAR_GAP_PX, "y")
        for index, model in enumerate(MODELS):
            for position, set_name in enumerate(sets):
                value = results[f"{set_name} / {model}"]["pr_auc"]
                # Top row is the first feature set, and the first model sits above the second.
                centre = (len(sets) - 1 - position) + ((len(MODELS) - 1) / 2 - index) * step
                rounded_bar(ax, 0, centre, value, thickness, MODEL_COLORS[model])
                ax.text(value + 0.022, centre, f"{value:.3f}", ha="left", va="center",
                        fontsize=7.5, color=INK_2)

        floor = results[f"individual / {MODELS[0]}"]["inactive_rate"]
        ax.axvline(floor, color=MUTED, linewidth=0.8, zorder=1)
        ax.text(floor - 0.025, len(sets) + 0.06, f"predict everyone inactive ({floor:.3f})",
                ha="right", va="top", fontsize=7, color=MUTED)

        ax.set_yticks(range(len(sets)))
        ax.set_yticklabels([SET_LABELS[s] for s in sets][::-1], fontsize=8.5, color=INK_2)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("PR-AUC")
        rows = results[f"individual / {MODELS[0]}"]["rows"]
        ax.set_title(f"{split_name}  ·  {rows:,} rows", fontsize=9.5, color=INK, pad=10)

    # The gain on its own scale, because at the scale of the bars it is invisible — which is the point.
    ax = axes[len(splits)]
    gains = [
        (f"{model}, validation", report["hypothesis"][model]["gain"],
         report["hypothesis"][model]["gain_ci"], model)
        for model in MODELS
    ]
    if report.get("test"):
        test = report["test"]
        interval = test.get("boosting gain (combined - individual)", {}).get("gain_ci")
        if interval:
            gain = test["combined / boosting"]["pr_auc"] - test["individual / boosting"]["pr_auc"]
            gains.append(("boosting, test", gain, interval, "boosting"))

    span = max(max(abs(low), abs(high)) for _, _, (low, high), _ in gains) * 1.3
    ax.set_xlim(-span, span)
    ax.set_ylim(-0.62, len(gains) - 0.38)
    style(ax)
    ax.axvline(0, color=INK_2, linewidth=1.0, zorder=1)

    for index, (label, gain, (low, high), model) in enumerate(gains):
        y = len(gains) - 1 - index
        colour = MODEL_COLORS[model]
        ax.plot([low, high], [y, y], color=colour, linewidth=2.0, solid_capstyle="round", zorder=2)
        ax.plot([gain], [y], marker="o", markersize=8, color=colour, markeredgecolor=SURFACE,
                markeredgewidth=2.0, zorder=3)
        ax.text(gain, y + 0.26, f"{gain:+.4f}   [{low:+.4f}, {high:+.4f}]", ha="center", va="bottom",
                fontsize=7.5, color=INK_2)

    ax.set_yticks(range(len(gains)))
    ax.set_yticklabels([label for label, *_ in gains][::-1], fontsize=8.5, color=INK_2)
    ax.set_xlabel("PR-AUC gain from adding the network features")
    ax.set_title("Gain over individual alone  ·  every interval crosses zero",
                 fontsize=9.5, color=INK, pad=10)

    figure.suptitle("Interaction features do not improve on individual activity",
                    fontsize=12.5, color=INK, x=0.105, ha="left", y=0.955)
    figure.text(0.105, 0.855, "Same models, same evaluation code, thresholds chosen on validation. "
                "Intervals are 95%, from resampling contributors.",
                ha="left", fontsize=8.5, color=INK_2)
    figure.legend(
        handles=[Line2D([], [], marker="s", linestyle="none", markersize=7.5,
                        color=MODEL_COLORS[m], label=m) for m in MODELS],
        loc="upper right", bbox_to_anchor=(0.985, 0.985), ncol=len(MODELS), frameon=False,
        fontsize=8.5, labelcolor=INK_2, handletextpad=0.5, columnspacing=1.4,
    )
    save(figure, path)


def figure_redundancy(report, path):
    """Why the gain is zero: the network features restate the individual ones."""
    rows = report["redundancy"]
    labels = [f"{r['feature']}  →  {r['closest_individual']}" for r in rows]
    panels = [
        ("Overlap with the closest individual feature", "spearman", BLUE, "|Spearman| on train"),
        ("Own correlation with is_inactive", "with_label", GRAY, "|Spearman| with the label"),
    ]

    figure, axes = plt.subplots(1, 2, figsize=(11.0, 6.6), sharey=True, width_ratios=[1.62, 1.0])
    figure.subplots_adjust(left=0.265, right=0.985, top=0.775, bottom=0.08, wspace=0.055)

    for ax, (title, key, colour, xlabel) in zip(axes, panels):
        values = [abs(r[key]) for r in rows]
        ax.set_ylim(-0.62, len(rows) - 0.38)
        ax.set_xlim(0, max(values) * 1.17)
        style(ax)
        figure.canvas.draw()

        thickness = bar_thickness(ax)
        for index, row in enumerate(rows):
            y = len(rows) - 1 - index
            rounded_bar(ax, 0, y, abs(row[key]), thickness, colour)
            ax.text(abs(row[key]) + max(values) * 0.022, y, f"{row[key]:+.3f}",
                    ha="left", va="center", fontsize=7.5, color=INK_2)

        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=9.5, color=INK, pad=10)

    # Behind the bars, so the threshold reads as chrome rather than as data.
    axes[0].axvline(0.8, color=MUTED, linewidth=0.8, zorder=1)
    axes[0].text(0.8, -0.58, " |ρ| = 0.8", ha="left", va="bottom", fontsize=7, color=MUTED)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels(labels[::-1], fontsize=7.5, color=INK_2, family="monospace")

    figure.suptitle("Graph position mostly restates how much someone commented",
                    fontsize=12.5, color=INK, x=0.015, ha="left", y=0.965)
    figure.text(0.015, 0.925,
                "Each network feature against the individual feature it most resembles. Eight of the "
                "seventeen overlap at |ρ| > 0.85, so the combined\nmodel has little left to learn. Note the "
                "two panels carry different scales: these features do hold signal, just not new signal.",
                ha="left", va="top", fontsize=8.5, color=INK_2, linespacing=1.5)
    save(figure, path)


def save(figure, path):
    for suffix in (".png", ".svg"):
        figure.savefig(path.with_suffix(suffix), dpi=200)
        print(f"Wrote {path.with_suffix(suffix).relative_to(Path.cwd())}")
    plt.close(figure)


config = load_config(Path("configs/pipeline.toml"))
report = json.loads((config.root / "reports" / "part3_combined.json").read_text(encoding="utf-8"))
figures = config.root / "reports" / "figures"
figures.mkdir(parents=True, exist_ok=True)

figure_comparison(report, figures / "part3_individual_vs_network")
figure_redundancy(report, figures / "part3_redundancy")
