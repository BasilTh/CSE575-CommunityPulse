import unittest
from datetime import date

import numpy as np
import pandas as pd

from communitypulse.config import to_timestamp
from communitypulse.network import NETWORK_FEATURE_COLUMNS, build_network_features
from communitypulse.features import KEY_COLUMNS

SNAPSHOT_TS = to_timestamp(date(2021, 4, 1))
DATA_START = to_timestamp(date(2020, 1, 1))
DAY = 86400


def edge(responder, replied_to, days_before):
    return (responder, replied_to, SNAPSHOT_TS - int(days_before * DAY))


def features_for(edges, comments=(), posts=(), authors=None, snapshot_ts=SNAPSHOT_TS):
    edges = pd.DataFrame(list(edges), columns=["responder", "replied_to", "created_utc"])
    comments = pd.DataFrame(list(comments), columns=["author", "created_utc"])
    posts = pd.DataFrame(list(posts), columns=["author", "created_utc"])
    if authors is None:
        authors = sorted(set(edges["responder"]) | set(edges["replied_to"]))
    labels = pd.DataFrame(
        {"author": list(authors), "snapshot_date": "2021-04-01", "snapshot_utc": snapshot_ts,
         "split": "train", "is_inactive": False}
    )
    table = build_network_features(labels, edges, comments, posts, 90, DATA_START)
    return table.set_index("author")


class NoLeakage(unittest.TestCase):
    def test_edges_at_or_after_the_snapshot_are_ignored(self):
        rows = [edge("ann", "bob", 10), edge("ann", "cat", 0), edge("ann", "dan", -5)]
        table = features_for(rows, authors=["ann"])
        self.assertEqual(table.loc["ann", "out_degree"], 1)
        self.assertEqual(table.loc["ann", "two_hop_reach"], 1)

    def test_observation_window_boundaries(self):
        rows = [edge("ann", "bob", 90), edge("ann", "cat", 90 + 1 / DAY), edge("ann", "dan", 1)]
        self.assertEqual(features_for(rows, authors=["ann"]).loc["ann", "out_degree"], 2)

    def test_partner_activity_ignores_actions_from_the_snapshot_onward(self):
        rows = [edge("ann", "bob", 40)]
        recent = features_for(rows, comments=[("bob", SNAPSHOT_TS - 5 * DAY)], authors=["ann"])
        self.assertEqual(recent.loc["ann", "partner_active_share"], 1.0)
        later = features_for(rows, comments=[("bob", SNAPSHOT_TS)], authors=["ann"])
        self.assertEqual(later.loc["ann", "partner_active_share"], 0.0)

    def test_output_has_every_label_row_and_column(self):
        table = features_for([edge("ann", "bob", 5)])
        self.assertEqual(table.reset_index().columns.tolist(), KEY_COLUMNS + NETWORK_FEATURE_COLUMNS)
        self.assertEqual(len(table), 2)


class Interaction(unittest.TestCase):
    def test_degrees_and_replies_sent(self):
        rows = [
            edge("ann", "bob", 5), edge("ann", "bob", 6), edge("ann", "cat", 7),
            edge("dan", "ann", 8),
        ]
        table = features_for(rows, authors=["ann"]).loc["ann"]
        self.assertEqual(table["n_replies_sent"], 3)
        self.assertEqual(table["out_degree"], 2)
        self.assertEqual(table["in_degree"], 1)

    def test_reciprocity_counts_partners_who_replied_back(self):
        rows = [edge("ann", "bob", 5), edge("bob", "ann", 4), edge("ann", "cat", 3)]
        table = features_for(rows, authors=["ann"]).loc["ann"]
        self.assertEqual(table["reciprocal_partners"], 1)
        self.assertAlmostEqual(table["reciprocity"], 0.5)

    def test_repeat_and_top_partner_share_use_both_directions(self):
        # ann exchanges 3 replies with bob (2 out, 1 back) and 1 with cat.
        rows = [edge("ann", "bob", 5), edge("ann", "bob", 6), edge("bob", "ann", 4), edge("ann", "cat", 3)]
        table = features_for(rows, authors=["ann"]).loc["ann"]
        self.assertAlmostEqual(table["repeat_partner_share"], 0.5)
        self.assertAlmostEqual(table["top_partner_share"], 0.75)

    def test_a_contributor_with_no_edges_gets_zero_counts_and_missing_ratios(self):
        table = features_for([edge("bob", "cat", 5)], authors=["ann"]).loc["ann"]
        self.assertEqual(table["n_replies_sent"], 0)
        self.assertEqual(table["out_degree"], 0)
        self.assertEqual(table["two_hop_reach"], 0)
        self.assertEqual(table["pagerank"], 0.0)
        self.assertTrue(np.isnan(table["reciprocity"]))
        self.assertTrue(np.isnan(table["top_partner_share"]))


class Position(unittest.TestCase):
    def test_two_hop_reach_excludes_the_person(self):
        # ann - bob - cat, and bob - dan.
        rows = [edge("ann", "bob", 5), edge("bob", "cat", 5), edge("bob", "dan", 5)]
        table = features_for(rows, authors=["ann"]).loc["ann"]
        self.assertEqual(table["two_hop_reach"], 3)

    def test_clustering_is_one_for_a_closed_triangle(self):
        rows = [edge("ann", "bob", 5), edge("bob", "cat", 5), edge("cat", "ann", 5)]
        table = features_for(rows, authors=["ann", "bob"])
        self.assertAlmostEqual(table.loc["ann", "clustering"], 1.0)
        self.assertEqual(table.loc["ann", "core_number"], 2)

    def test_clustering_is_zero_for_a_star(self):
        rows = [edge("bob", "ann", 5), edge("cat", "ann", 5), edge("dan", "ann", 5)]
        table = features_for(rows, authors=["ann"]).loc["ann"]
        self.assertAlmostEqual(table["clustering"], 0.0)
        self.assertEqual(table["core_number"], 1)

    def test_pagerank_is_higher_for_the_person_everyone_answers(self):
        rows = [edge("bob", "ann", 5), edge("cat", "ann", 5), edge("dan", "ann", 5), edge("ann", "bob", 5)]
        table = features_for(rows)
        self.assertGreater(table.loc["ann", "pagerank"], table.loc["bob", "pagerank"])


class Partners(unittest.TestCase):
    def test_partner_degree_and_replies_average_over_partners(self):
        # ann talks to bob and cat. bob also talks to dan, so bob has 2 partners and 2 replies sent.
        rows = [edge("ann", "bob", 5), edge("ann", "cat", 5), edge("bob", "dan", 5), edge("bob", "ann", 6)]
        table = features_for(rows, authors=["ann"]).loc["ann"]
        self.assertAlmostEqual(table["partner_degree_mean"], 1.5)
        self.assertAlmostEqual(table["partner_replies_mean"], 1.0)

    def test_partner_active_share_uses_the_last_action_before_the_snapshot(self):
        rows = [edge("ann", "bob", 5), edge("ann", "cat", 5)]
        comments = [("bob", SNAPSHOT_TS - 10 * DAY), ("cat", SNAPSHOT_TS - 80 * DAY)]
        table = features_for(rows, comments=comments, authors=["ann"]).loc["ann"]
        self.assertAlmostEqual(table["partner_active_share"], 0.5)

    def test_posts_count_as_partner_activity(self):
        rows = [edge("ann", "bob", 5)]
        table = features_for(rows, posts=[("bob", SNAPSHOT_TS - 2 * DAY)], authors=["ann"]).loc["ann"]
        self.assertAlmostEqual(table["partner_active_share"], 1.0)


class NetworkChange(unittest.TestCase):
    def test_change_compares_partner_sets_with_the_previous_window(self):
        # Now: bob, cat. Before: bob, dan. So one kept, one new, one lost.
        rows = [
            edge("ann", "bob", 10), edge("ann", "cat", 20),
            edge("ann", "bob", 100), edge("ann", "dan", 120),
        ]
        table = features_for(rows, authors=["ann"]).loc["ann"]
        self.assertAlmostEqual(table["partner_change"], np.log1p(2) - np.log1p(2))
        self.assertAlmostEqual(table["new_partner_share"], 0.5)
        self.assertAlmostEqual(table["partner_retention"], 0.5)

    def test_growth_shows_in_partner_change(self):
        rows = [
            edge("ann", "bob", 10), edge("ann", "cat", 20), edge("ann", "dan", 30),
            edge("ann", "bob", 100),
        ]
        table = features_for(rows, authors=["ann"]).loc["ann"]
        self.assertAlmostEqual(table["partner_change"], np.log1p(3) - np.log1p(1))
        self.assertAlmostEqual(table["partner_retention"], 1.0)

    def test_retention_is_missing_when_there_were_no_partners_before(self):
        table = features_for([edge("ann", "bob", 10)], authors=["ann"]).loc["ann"]
        self.assertAlmostEqual(table["partner_change"], np.log1p(1))
        self.assertAlmostEqual(table["new_partner_share"], 1.0)
        self.assertTrue(np.isnan(table["partner_retention"]))

    def test_change_is_missing_when_the_previous_window_predates_the_data(self):
        early = to_timestamp(date(2020, 4, 1))
        rows = [("ann", "bob", early - DAY)]
        table = features_for(rows, authors=["ann"], snapshot_ts=early).loc["ann"]
        for column in ("partner_change", "new_partner_share", "partner_retention"):
            self.assertTrue(np.isnan(table[column]), column)


class MultipleSnapshots(unittest.TestCase):
    def test_each_snapshot_sees_only_its_own_window(self):
        later = SNAPSHOT_TS + 180 * DAY
        edges = pd.DataFrame(
            [edge("ann", "bob", 5), ("ann", "cat", later - 5 * DAY), ("ann", "dan", later - 6 * DAY)],
            columns=["responder", "replied_to", "created_utc"],
        )
        labels = pd.DataFrame(
            {"author": ["ann", "ann"], "snapshot_date": ["2021-04-01", "2021-09-28"],
             "snapshot_utc": [SNAPSHOT_TS, later], "split": "train", "is_inactive": False}
        )
        empty = pd.DataFrame(columns=["author", "created_utc"])
        table = build_network_features(labels, edges, empty, empty, 90, DATA_START).set_index("snapshot_utc")
        self.assertEqual(table.loc[SNAPSHOT_TS, "out_degree"], 1)
        self.assertEqual(table.loc[later, "out_degree"], 2)


if __name__ == "__main__":
    unittest.main()
