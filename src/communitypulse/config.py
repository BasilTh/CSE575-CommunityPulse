"""Load and validate configs/pipeline.toml."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path


def to_timestamp(day: date) -> int:
    """Seconds since the epoch at midnight UTC on the given date."""
    return int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp())


@dataclass(frozen=True)
class PipelineConfig:
    root: Path
    subreddit: str
    start: date
    end: date
    raw_comments: Path
    raw_posts: Path
    comments_sha256: str
    posts_sha256: str
    interim_dir: Path
    processed_dir: Path
    report_path: Path
    bot_accounts: frozenset[str]
    observation_days: int
    horizon_days: int
    min_observation_replies: int
    snapshot_dates: tuple[date, ...]
    validation_start: date
    test_start: date

    def split_for(self, snapshot: date) -> str:
        if snapshot >= self.test_start:
            return "test"
        if snapshot >= self.validation_start:
            return "validation"
        return "train"

    def validate(self) -> None:
        """Reject time settings that would leak future information into a label or feature."""
        observation = timedelta(days=self.observation_days)
        horizon = timedelta(days=self.horizon_days)
        for snapshot in self.snapshot_dates:
            if snapshot - observation < self.start:
                raise ValueError(f"{snapshot}: observation window starts before the data does")
            if snapshot + horizon > self.end:
                raise ValueError(f"{snapshot}: inactivity window runs past the end of the data")
        for earlier, later in zip(self.snapshot_dates, self.snapshot_dates[1:]):
            if self.split_for(earlier) != self.split_for(later) and earlier + horizon > later:
                raise ValueError(
                    f"{earlier}: its inactivity window overlaps the next split, which starts {later}"
                )


def quarterly_dates(first: date, last: date) -> tuple[date, ...]:
    """The first day of every third month from first through last."""
    if first.day != 1:
        raise ValueError("snapshots must fall on the first of a month")
    dates = []
    year, month = first.year, first.month
    while date(year, month, 1) <= last:
        dates.append(date(year, month, 1))
        month += 3
        if month > 12:
            year, month = year + 1, month - 12
    return tuple(dates)


def load_config(path: Path) -> PipelineConfig:
    path = Path(path).resolve()
    settings = tomllib.loads(path.read_text(encoding="utf-8"))
    root = path.parent.parent
    data, labels, splits = settings["data"], settings["labels"], settings["splits"]
    config = PipelineConfig(
        root=root,
        subreddit=data["subreddit"],
        start=data["start"],
        end=data["end"],
        raw_comments=root / data["raw_comments"],
        raw_posts=root / data["raw_posts"],
        comments_sha256=data["comments_sha256"],
        posts_sha256=data["posts_sha256"],
        interim_dir=root / data["interim_dir"],
        processed_dir=root / data["processed_dir"],
        report_path=root / data["report_path"],
        bot_accounts=frozenset(name.casefold() for name in settings["bots"]["accounts"]),
        observation_days=labels["observation_days"],
        horizon_days=labels["horizon_days"],
        min_observation_replies=labels["min_observation_replies"],
        snapshot_dates=quarterly_dates(labels["first_snapshot"], labels["last_snapshot"]),
        validation_start=splits["validation_start"],
        test_start=splits["test_start"],
    )
    config.validate()
    return config
