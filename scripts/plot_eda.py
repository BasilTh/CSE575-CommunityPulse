import json
from pathlib import Path

import numpy as np
import pandas as pd

from communitypulse.config import load_config
from communitypulse.figures import (
    ACCENT,
    AXIS,
    BAR_HEIGHT,
    DOT,
    GRID,
    HAIRLINE,
    INK,
    INK_2,
    LINE,
    RING,
    SURFACE,
    _footnote,
    _header,
    _new_figure,
    _percent,
    _styled,
    save_figure,
)

config = load_config(Path("configs/pipeline.toml"))
OUT = Path("reports/figures")

features = pd.read_parquet(config.root / "data" / "features" / "individual_features.parquet")
train = features[features["split"] == "train"]
replies = pd.read_parquet(config.processed_dir / "comments.parquet", columns=["author", "is_reply_to_other"])
replies = replies[replies["is_reply_to_other"]]


def rate_table(column, bins, labels):
    binned = pd.cut(train[column], bins=bins, labels=labels, right=False)
    grouped = train.groupby(binned, observed=True)["is_inactive"].agg(["size", "mean"])
    return [{"bin": str(label), "rows": int(row["size"]), "inactive_rate": float(row["mean"])} for label, row in grouped.iterrows()]


recency_edges = list(range(0, 95, 5))
recency = rate_table("days_since_last", recency_edges, [f"{a}-{b}" for a, b in zip(recency_edges, recency_edges[1:])])
for row, start in zip(recency, recency_edges):
    row["from_day"] = start

per_author = replies["author"].value_counts().to_numpy()
cumulative = np.cumsum(per_author) / per_author.sum()
people_share = np.arange(1, len(per_author) + 1) / len(per_author)


def top_share(fraction):
    return float(cumulative[max(int(np.ceil(fraction * len(per_author))) - 1, 0)])


curve_points = np.unique(np.concatenate([np.geomspace(1, len(per_author), 300).astype(int), [len(per_author)]])) - 1
concentration = {
    "contributors": int(len(per_author)),
    "replies": int(per_author.sum()),
    "top_1pct_share": top_share(0.01),
    "top_10pct_share": top_share(0.10),
    "median_replies": float(np.median(per_author)),
    "curve": [[float(people_share[i]), float(cumulative[i])] for i in curve_points],
}

by_activity = rate_table("n_comments", [5, 6, 10, 25, 50, np.inf], ["5", "6–9", "10–24", "25–49", "50+"])
by_tenure = rate_table("tenure_days", [0, 90, 365, 3 * 365, np.inf], ["<3 months", "3–12 months", "1–3 years", "3+ years"])

eda = {
    "train_rows": int(len(train)),
    "train_inactive_rate": float(train["is_inactive"].mean()),
    "recency": recency,
    "concentration": concentration,
    "by_activity": by_activity,
    "by_tenure": by_tenure,
}
Path("reports/part2_eda.json").write_text(json.dumps(eda, indent=2) + "\n", encoding="utf-8")
print("reports/part2_eda.json")


def pct(x):
    return f"{100 * x:.0f}%"


def style_axes(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=HAIRLINE)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)


with _styled():
    fig = _new_figure()
    first, last = recency[0], recency[-1]
    _header(
        fig,
        f"The longer since someone's last post, the likelier they leave: {pct(first['inactive_rate'])} to {pct(last['inactive_rate'])}",
        f"Share who go inactive in the next 90 days, by days since last comment or post. "
        f"Train split, {len(train):,} contributor snapshots.",
    )
    fig.subplots_adjust(left=0.08, right=0.96, top=0.79, bottom=0.14)
    ax = fig.add_subplot()
    x = [row["from_day"] + 2.5 for row in recency]
    y = [row["inactive_rate"] for row in recency]
    ax.axhline(eda["train_inactive_rate"], color=AXIS, linewidth=HAIRLINE * 1.4, zorder=2)
    ax.text(91, eda["train_inactive_rate"], f"average {pct(eda['train_inactive_rate'])}", fontsize=9,
            color=INK_2, ha="right", va="bottom")
    ax.plot(x, y, color=ACCENT, linewidth=LINE * 1.4, zorder=3)
    ax.plot(x, y, marker="o", markersize=DOT, color=ACCENT, markeredgecolor=SURFACE, markeredgewidth=RING,
            linestyle="none", zorder=4)
    for i in (0, len(x) - 1):
        ax.text(x[i], y[i] + 0.035, pct(y[i]), ha="center", va="bottom", fontsize=9.5, color=INK, fontweight="bold")
    ax.set_xlim(0, 92)
    ax.set_xticks(range(0, 91, 15))
    ax.set_xlabel("Days since last comment or post, at the snapshot")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(_percent())
    style_axes(ax)
    _footnote(fig, "Each dot is a 5-day bin. The observation window is 90 days, so everyone in the labels was active within it.")
for path in save_figure(fig, OUT, "part2_recency_curve"):
    print(path)

with _styled():
    fig = _new_figure()
    _header(
        fig,
        f"The top 1% of contributors write {pct(concentration['top_1pct_share'])} of all replies",
        f"Cumulative share of replies to others, with contributors ranked from most to fewest replies, 2020–2023.",
    )
    fig.subplots_adjust(left=0.08, right=0.96, top=0.79, bottom=0.14)
    ax = fig.add_subplot()
    xs, ys = zip(*concentration["curve"])
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=HAIRLINE * 1.4, linestyle=(0, (4, 3)), zorder=2)
    ax.text(0.62, 0.55, "if everyone wrote the same amount", rotation=0, fontsize=9, color=INK_2, ha="left")
    ax.plot(xs, ys, color=ACCENT, linewidth=LINE * 1.4, zorder=3)
    for fraction, share in ((0.01, concentration["top_1pct_share"]), (0.10, concentration["top_10pct_share"])):
        ax.plot([fraction], [share], marker="o", markersize=DOT, color=ACCENT, markeredgecolor=SURFACE,
                markeredgewidth=RING, linestyle="none", zorder=4)
        ax.text(fraction + 0.015, share - 0.01, f"top {pct(fraction)} write {pct(share)}", fontsize=9.5,
                color=INK, fontweight="bold", ha="left", va="top")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_formatter(_percent())
    ax.yaxis.set_major_formatter(_percent())
    ax.set_xlabel("Share of contributors, most active first")
    ax.set_ylabel("Share of all replies")
    style_axes(ax)
    _footnote(fig, f"{concentration['contributors']:,} contributors wrote {concentration['replies']:,} replies; half wrote "
                   f"{concentration['median_replies']:.0f} or fewer. Bots and deleted authors are excluded.")
for path in save_figure(fig, OUT, "part2_reply_concentration"):
    print(path)

with _styled():
    fig = _new_figure()
    busiest, quietest = by_activity[-1], by_activity[0]
    newest, oldest = by_tenure[0], by_tenure[-1]
    _header(
        fig,
        "Busier and longer-standing helpers are less likely to go inactive",
        f"Share who go inactive in the next 90 days. Train split, {len(train):,} contributor snapshots.",
    )
    fig.subplots_adjust(left=0.08, right=0.96, top=0.72, bottom=0.21, wspace=0.25)
    panels = fig.subplots(1, 2, sharey=True)
    for ax, rows, title, xlabel in (
        (panels[0], by_activity, f"By activity: {pct(quietest['inactive_rate'])} at 5 comments, "
                                 f"{pct(busiest['inactive_rate'])} at 50+", "Comments in the 90 days before the snapshot"),
        (panels[1], by_tenure, f"By tenure: {pct(newest['inactive_rate'])} under 3 months, "
                               f"{pct(oldest['inactive_rate'])} at 3+ years", "Time since first seen on r/learnprogramming"),
    ):
        values = [row["inactive_rate"] for row in rows]
        ax.bar(range(len(rows)), values, width=BAR_HEIGHT, color=ACCENT)
        for i, row in enumerate(rows):
            ax.text(i, row["inactive_rate"] + 0.02, pct(row["inactive_rate"]), ha="center", va="bottom",
                    fontsize=9.5, color=INK)
            ax.text(i, -0.1, f"{row['rows']:,} rows", ha="center", va="top", fontsize=8, color=INK_2,
                    transform=ax.get_xaxis_transform())
        ax.set_xticks(range(len(rows)), [row["bin"] for row in rows])
        ax.tick_params(axis="x", labelcolor=INK)
        ax.set_xlabel(xlabel, labelpad=30)
        ax.text(0, 1.06, title, transform=ax.transAxes, fontsize=10.5, fontweight="bold", ha="left", va="bottom")
        ax.axhline(eda["train_inactive_rate"], color=AXIS, linewidth=HAIRLINE * 1.4, zorder=2)
        style_axes(ax)
    panels[0].set_ylim(0, 1)
    panels[0].yaxis.set_major_formatter(_percent())
    panels[1].text(len(by_tenure) - 0.5, eda["train_inactive_rate"] + 0.01, f"average {pct(eda['train_inactive_rate'])}",
                   fontsize=9, color=INK_2, ha="right", va="bottom")
    _footnote(fig, "Everyone in the labels made at least 5 replies in the 90 days before the snapshot.")
for path in save_figure(fig, OUT, "part2_activity_tenure"):
    print(path)
