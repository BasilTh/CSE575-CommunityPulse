import unittest
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from communitypulse.config import PipelineConfig, quarterly_dates, to_timestamp
from communitypulse.labels import build_labels

SNAPSHOT = date(2021, 4, 1)
SNAPSHOT_TS = to_timestamp(SNAPSHOT)
DAY = 86400


def comments_frame(rows):
    return pd.DataFrame(rows, columns=["author", "created_utc", "is_reply_to_other"])


def posts_frame(rows=()):
    return pd.DataFrame(list(rows), columns=["author", "created_utc"])


def replies(author, count, days_before=10):
    return [(author, SNAPSHOT_TS - days_before * DAY + i, True) for i in range(count)]


def labels_for(comments, posts=()):
    return build_labels(
        comments_frame(comments), posts_frame(posts), [SNAPSHOT], 90, 90, 3, lambda _: "train"
    ).set_index("author")


class ActiveDefinition(unittest.TestCase):
    def test_threshold_is_inclusive(self):
        labels = labels_for(replies("enough", 3) + replies("too_few", 2))
        self.assertEqual(labels.index.tolist(), ["enough"])
        self.assertEqual(labels.loc["enough", "n_observation_replies"], 3)

    def test_replies_to_yourself_do_not_count_towards_active(self):
        rows = [("solo", SNAPSHOT_TS - DAY + i, False) for i in range(5)]
        self.assertEqual(len(labels_for(rows)), 0)

    def test_observation_window_boundaries(self):
        first_included = SNAPSHOT_TS - 90 * DAY
        inside = [("edge", first_included + i, True) for i in range(3)]
        outside = [("early", first_included - 1 - i, True) for i in range(3)]
        self.assertEqual(labels_for(inside + outside).index.tolist(), ["edge"])

    def test_activity_at_the_snapshot_instant_is_not_observed(self):
        rows = replies("ann", 2) + [("ann", SNAPSHOT_TS, True)]
        self.assertEqual(len(labels_for(rows)), 0)


class InactivityLabel(unittest.TestCase):
    def test_silence_in_the_horizon_is_inactive(self):
        self.assertTrue(labels_for(replies("gone", 3)).loc["gone", "is_inactive"])

    def test_a_comment_in_the_horizon_is_not_inactive(self):
        rows = replies("stays", 3) + [("stays", SNAPSHOT_TS + 5 * DAY, False)]
        self.assertFalse(labels_for(rows).loc["stays", "is_inactive"])

    def test_a_post_alone_also_counts_as_returning(self):
        labels = labels_for(replies("asker", 3), [("asker", SNAPSHOT_TS + 5 * DAY)])
        self.assertFalse(labels.loc["asker", "is_inactive"])

    def test_activity_at_the_snapshot_instant_counts_as_returning(self):
        rows = replies("ann", 3) + [("ann", SNAPSHOT_TS, True)]
        self.assertFalse(labels_for(rows).loc["ann", "is_inactive"])

    def test_activity_after_the_horizon_does_not_rescue_the_label(self):
        horizon_end = SNAPSHOT_TS + 90 * DAY
        rows = replies("late", 3) + [("late", horizon_end, True)]
        self.assertTrue(labels_for(rows).loc["late", "is_inactive"])

    def test_last_second_of_the_horizon_counts(self):
        horizon_end = SNAPSHOT_TS + 90 * DAY
        rows = replies("just_in", 3) + [("just_in", horizon_end - 1, True)]
        self.assertFalse(labels_for(rows).loc["just_in", "is_inactive"])


def config_with(snapshots, horizon=90, validation=date(2021, 7, 1), test=date(2021, 10, 1), end=date(2024, 1, 1)):
    return PipelineConfig(
        root=None, subreddit="x", start=date(2020, 1, 1), end=end, raw_comments=None, raw_posts=None,
        comments_sha256="", posts_sha256="", interim_dir=None, processed_dir=None, report_path=None,
        bot_accounts=frozenset(), observation_days=90, horizon_days=horizon, min_observation_replies=5,
        snapshot_dates=tuple(snapshots), validation_start=validation, test_start=test,
    )


class LeakageGuards(unittest.TestCase):
    QUARTERS = quarterly_dates(date(2021, 4, 1), date(2021, 10, 1))

    def test_valid_settings_pass(self):
        config_with(self.QUARTERS).validate()

    def test_inactivity_window_may_not_cross_into_the_next_split(self):
        with self.assertRaisesRegex(ValueError, "overlaps"):
            config_with(self.QUARTERS, horizon=120).validate()

    def test_snapshot_needs_a_complete_inactivity_window(self):
        with self.assertRaisesRegex(ValueError, "past the end"):
            config_with([date(2023, 12, 1)], validation=date(2024, 1, 1), test=date(2024, 1, 1)).validate()

    def test_snapshot_needs_a_complete_observation_window(self):
        with self.assertRaisesRegex(ValueError, "before the data"):
            config_with([date(2020, 2, 1)]).validate()

    def test_quarterly_dates_cross_a_year(self):
        self.assertEqual(
            quarterly_dates(date(2020, 10, 1), date(2021, 4, 1)),
            (date(2020, 10, 1), date(2021, 1, 1), date(2021, 4, 1)),
        )


if __name__ == "__main__":
    unittest.main()
