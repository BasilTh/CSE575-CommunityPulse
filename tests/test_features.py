import unittest
from datetime import date

import numpy as np
import pandas as pd

from communitypulse.config import to_timestamp
from communitypulse.evaluation import best_f1_threshold, evaluate
from communitypulse.features import FEATURE_COLUMNS, KEY_COLUMNS, build_individual_features

SNAPSHOT_TS = to_timestamp(date(2021, 4, 1))
DATA_START = to_timestamp(date(2020, 1, 1))
DAY = 86400


def comment(author, days_before, post_id="p1", reply_to_other=True):
    return (author, SNAPSHOT_TS - int(days_before * DAY), post_id, reply_to_other)


def features_for(comments, posts=(), edges=(), first_seen=None, snapshot_ts=SNAPSHOT_TS):
    comments = pd.DataFrame(comments, columns=["author", "created_utc", "post_id", "is_reply_to_other"])
    posts = pd.DataFrame(list(posts), columns=["author", "created_utc"])
    edges = pd.DataFrame(list(edges), columns=["responder", "replied_to", "created_utc"])
    authors = sorted(set(comments["author"]))
    labels = pd.DataFrame(
        {"author": authors, "snapshot_date": "2021-04-01", "snapshot_utc": snapshot_ts,
         "split": "train", "is_inactive": False}
    )
    if first_seen is None:
        first_seen = {author: DATA_START for author in authors}
    first_seen = pd.DataFrame(list(first_seen.items()), columns=["author", "first_seen_utc"])
    table = build_individual_features(labels, comments, posts, edges, first_seen, 90, DATA_START)
    return table.set_index("author")


class NoLeakage(unittest.TestCase):
    def test_activity_at_or_after_the_snapshot_is_ignored(self):
        rows = [comment("ann", 10), comment("ann", 0), comment("ann", -5)]
        table = features_for(rows, posts=[("ann", SNAPSHOT_TS)])
        self.assertEqual(table.loc["ann", "n_comments"], 1)
        self.assertEqual(table.loc["ann", "n_posts"], 0)

    def test_observation_window_boundaries(self):
        rows = [comment("ann", 90), comment("ann", 90 + 1 / DAY), comment("ann", 1)]
        self.assertEqual(features_for(rows).loc["ann", "n_comments"], 2)

    def test_replies_received_after_the_snapshot_are_ignored(self):
        edges = [("bob", "ann", SNAPSHOT_TS - DAY), ("bob", "ann", SNAPSHOT_TS)]
        table = features_for([comment("ann", 5)], edges=edges)
        self.assertEqual(table.loc["ann", "n_replies_received"], 1)

    def test_output_has_every_label_row_and_column(self):
        table = features_for([comment("ann", 5), comment("bob", 6)])
        self.assertEqual(table.reset_index().columns.tolist(), KEY_COLUMNS + FEATURE_COLUMNS)
        self.assertEqual(len(table), 2)


class Frequency(unittest.TestCase):
    def test_counts(self):
        # 1.2 and 1.4 days before a midnight snapshot fall on the same UTC day.
        rows = [comment("ann", 1.2, "p1"), comment("ann", 1.4, "p1"), comment("ann", 20, "p2", reply_to_other=False)]
        table = features_for(rows, posts=[("ann", SNAPSHOT_TS - 40 * DAY)]).loc["ann"]
        self.assertEqual(table["n_comments"], 3)
        self.assertEqual(table["n_replies_to_others"], 2)
        self.assertEqual(table["n_threads"], 2)
        self.assertEqual(table["n_posts"], 1)
        self.assertEqual(table["n_active_days"], 3)


class RecencyAndChange(unittest.TestCase):
    def test_days_since_last_counts_posts_too(self):
        table = features_for([comment("ann", 30)], posts=[("ann", SNAPSHOT_TS - 2 * DAY)])
        self.assertAlmostEqual(table.loc["ann", "days_since_last"], 2)

    def test_max_gap_includes_the_silence_before_the_snapshot(self):
        table = features_for([comment("ann", 80), comment("ann", 70), comment("ann", 40)])
        self.assertAlmostEqual(table.loc["ann", "max_gap_days"], 40)
        table = features_for([comment("ann", 80), comment("ann", 20)])
        self.assertAlmostEqual(table.loc["ann", "max_gap_days"], 60)

    def test_recent_share(self):
        rows = [comment("ann", 5), comment("ann", 50), comment("ann", 60), comment("ann", 70)]
        self.assertAlmostEqual(features_for(rows).loc["ann", "recent_share"], 0.25)

    def test_change_compares_with_the_previous_window(self):
        rows = [comment("ann", 10), comment("ann", 100), comment("ann", 120), comment("ann", 150)]
        self.assertAlmostEqual(features_for(rows).loc["ann", "change_vs_previous"], np.log(2) - np.log(4))

    def test_change_is_missing_when_the_previous_window_predates_the_data(self):
        early = to_timestamp(date(2020, 4, 1))
        rows = [("ann", early - DAY, "p1", True)]
        table = features_for(rows, snapshot_ts=early)
        self.assertTrue(np.isnan(table.loc["ann", "change_vs_previous"]))


class RepliesReceived(unittest.TestCase):
    def test_partners_count_both_directions_once(self):
        edges = [
            ("ann", "bob", SNAPSHOT_TS - DAY),
            ("bob", "ann", SNAPSHOT_TS - DAY),
            ("cat", "ann", SNAPSHOT_TS - 2 * DAY),
            ("cat", "ann", SNAPSHOT_TS - 3 * DAY),
            ("ann", "dan", SNAPSHOT_TS - 4 * DAY),
        ]
        table = features_for([comment("ann", 1)], edges=edges).loc["ann"]
        self.assertEqual(table["n_replies_received"], 3)
        self.assertEqual(table["n_partners"], 3)

    def test_tenure(self):
        table = features_for([comment("ann", 1)], first_seen={"ann": SNAPSHOT_TS - 400 * DAY})
        self.assertAlmostEqual(table.loc["ann", "tenure_days"], 400)


class Evaluation(unittest.TestCase):
    def test_best_threshold_and_metrics(self):
        y = [False, False, True, True]
        scores = [0.1, 0.4, 0.35, 0.8]
        threshold = best_f1_threshold(y, scores)
        self.assertEqual(threshold, 0.35)
        result = evaluate(y, scores, threshold)
        self.assertAlmostEqual(result["recall"], 1.0)
        self.assertAlmostEqual(result["precision"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
