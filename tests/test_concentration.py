import unittest
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from communitypulse.concentration import (
    add_fragility,
    concentration,
    direct_answers,
    gini,
    hhi,
    multi_label_counts,
    n_for_share,
    null_top_k_shares,
    quarterly_topic_stats,
    relies_on_few,
    thread_comments,
    top_fraction_share,
    top_k_share,
)
from communitypulse.config import to_timestamp
from communitypulse.topics import load_topic_config

ROOT = Path(__file__).resolve().parent.parent
CONFIG = load_topic_config(ROOT / "configs" / "topics.toml")
DAY = 86400
T1 = to_timestamp(date(2021, 4, 1))
T2 = to_timestamp(date(2021, 7, 1))
START1 = T1 - 90 * DAY


class Measures(unittest.TestCase):
    def test_gini(self):
        self.assertAlmostEqual(gini([1, 1, 1, 1]), 0.0)
        self.assertAlmostEqual(gini([0, 0, 0, 10]), 0.75)
        self.assertTrue(np.isnan(gini([])))

    def test_hhi_on_equal_shares(self):
        self.assertAlmostEqual(hhi([3, 3, 3, 3, 3]), 1 / 5)
        self.assertAlmostEqual(hhi([7]), 1.0)

    def test_n_for_share(self):
        self.assertEqual(n_for_share([5, 3, 1, 1]), 1)
        self.assertEqual(n_for_share([2, 2, 2, 2]), 2)
        self.assertEqual(n_for_share([1, 1, 1, 1], 0.9), 4)

    def test_top_k_share(self):
        self.assertEqual(top_k_share([4, 3], 10), 1.0)
        self.assertAlmostEqual(top_k_share([5, 3, 1, 1], 2), 0.8)

    def test_top_fraction_share_uses_at_least_one_person(self):
        self.assertAlmostEqual(top_fraction_share([5, 3, 1, 1], 0.01), 0.5)
        self.assertAlmostEqual(top_fraction_share(list(range(1, 201)), 0.01), (200 + 199) / sum(range(1, 201)))

    def test_concentration_dict(self):
        stats = concentration([5, 3, 1, 1], top_k=1)
        self.assertEqual((stats["n_people"], stats["n_total"], stats["n_for_half"]), (4, 10, 1))
        self.assertAlmostEqual(stats["top10_share"], 0.5)


class Guards(unittest.TestCase):
    def test_k_below_one_raises(self):
        with self.assertRaises(ValueError):
            top_k_share([1, 2], 0)
        with self.assertRaises(ValueError):
            null_top_k_shares(np.array([0, 1]), 1, 0, 1, np.random.default_rng(0))

    def test_share_must_be_positive(self):
        for share in (0, -0.5, 1.5):
            with self.subTest(share=share), self.assertRaises(ValueError):
                n_for_share([1, 2], share)


class MultiLabel(unittest.TestCase):
    def test_each_question_counts_for_every_matched_topic(self):
        questions = pd.DataFrame({"post_id": ["q1", "q2", "q3"], "matched_topics": ["web|python", "python", ""]})
        answers = pd.DataFrame({"author": ["a", "b", "a", "c"], "post_id": ["q1", "q1", "q2", "q3"]})
        table = multi_label_counts(questions, answers, ["web", "python", "dsa", "other"], top_k=1).set_index("topic")
        self.assertEqual(table["questions"].to_dict(), {"web": 1, "python": 2, "dsa": 0, "other": 1})
        self.assertEqual(table["answerers"].to_dict(), {"web": 2, "python": 2, "dsa": 0, "other": 1})
        self.assertAlmostEqual(table.loc["python", "top10_share"], 2 / 3)  # a wrote 2 of python's 3 answers
        self.assertAlmostEqual(table.loc["web", "top10_share"], 1 / 2)
        self.assertTrue(np.isnan(table.loc["dsa", "top10_share"]))


class NullModel(unittest.TestCase):
    def test_single_author_pool_gives_share_one(self):
        shares = null_top_k_shares(np.zeros(50, dtype=int), 20, 10, 30, np.random.default_rng(0))
        self.assertTrue(np.allclose(shares, 1.0))

    def test_same_seed_same_draws(self):
        pool = np.arange(1000) % 137
        first = null_top_k_shares(pool, 100, 10, 50, np.random.default_rng(5))
        second = null_top_k_shares(pool, 100, 10, 50, np.random.default_rng(5))
        np.testing.assert_array_equal(first, second)
        self.assertTrue(((first > 0) & (first <= 1)).all())

    def test_whole_pool_is_deterministic(self):
        pool = np.array([0, 0, 1, 2])
        self.assertTrue(np.allclose(null_top_k_shares(pool, 4, 1, 5, np.random.default_rng(1)), 0.5))

    def test_too_many_draws_raise(self):
        with self.assertRaises(ValueError):
            null_top_k_shares(np.array([0, 1]), 3, 1, 1, np.random.default_rng(1))


def post_topics():
    return pd.DataFrame(
        {
            "post_id": ["q1", "q2", "q3", "res"],
            "created_utc": [START1 + DAY, START1 + 2 * DAY, START1 + 3 * DAY, START1 + 4 * DAY],
            "is_question": [True, True, True, False],
            "primary_topic": ["web", "web", "python", "web"],
        }
    )


def posts():
    return pd.DataFrame({"id": ["q1", "q2", "q3", "res"], "author": ["asker", "asker2", "asker3", "sharer"]})


def comments():
    rows = [
        ("helper", START1, "q1", "post", True),  # window start: included
        ("asker", START1 + 10, "q1", "post", False),  # OP answering their own question
        ("asker", START1 + 11, "q1", "comment", True),  # OP replying to a helper
        ("helper2", T1, "q1", "post", True),  # at the snapshot: out of window 1
        ("helper2", T1 + DAY, "q2", "post", True),  # q2's only answer comes later
        ("helper", START1 + 20, "q3", "post", True),
        ("helper3", START1 + 21, "q3", "comment", True),
        ("helper", START1 + 22, "res", "post", True),  # not a question
    ]
    return pd.DataFrame(rows, columns=["author", "created_utc", "post_id", "parent_kind", "is_reply_to_other"])


SNAPSHOTS = pd.DataFrame(
    {"snapshot_date": ["2021-04-01", "2021-07-01"], "snapshot_utc": [T1, T2], "split": ["train", "test"]}
)


def quarterly():
    answers = direct_answers(comments(), post_topics())
    threads = thread_comments(comments(), post_topics(), posts())
    table = quarterly_topic_stats(post_topics(), answers, threads, SNAPSHOTS, 90, CONFIG, np.random.default_rng(0))
    return table.set_index(["snapshot_utc", "topic"]), answers


class WindowsAndAnswers(unittest.TestCase):
    def test_direct_answers_exclude_self_answers_and_non_questions(self):
        answers = direct_answers(comments(), post_topics())
        self.assertNotIn("asker", set(answers["author"]))
        self.assertNotIn("res", set(answers["post_id"]))
        self.assertEqual(len(answers), 4)

    def test_op_is_not_a_thread_contributor(self):
        threads = thread_comments(comments(), post_topics(), posts())
        self.assertNotIn("asker", set(threads.loc[threads["post_id"] == "q1", "author"]))
        self.assertIn("helper3", set(threads["author"]))

    def test_window_boundaries(self):
        table, _ = quarterly()
        web = table.loc[(T1, "web")]
        self.assertEqual(web["n_direct_answers"], 1)  # START1 in, T1 out
        # T2 - 90 days is one day after T1, so only the answer at T1 + 1 day falls in window 2
        self.assertEqual(table.loc[(T2, "web"), "n_direct_answers"], 1)

    def test_a_later_answer_means_answered(self):
        table, _ = quarterly()
        web = table.loc[(T1, "web")]
        self.assertEqual(web["n_questions"], 2)
        self.assertEqual(web["n_unanswered"], 0)

    def test_shape_and_thread_contributors(self):
        table, _ = quarterly()
        self.assertEqual(len(table), 2 * len(CONFIG.names))
        self.assertEqual(table.loc[(T1, "python"), "n_thread_contributors"], 2)
        self.assertEqual(table.loc[(T1, "dsa"), "n_direct_answers"], 0)
        self.assertFalse(table.loc[(T1, "dsa"), "flagged"])


def reliance_rows(flags_by_topic):
    """Four quarters per topic; python's first quarter has too few answers to be eligible."""
    rows = []
    for topic in CONFIG.names:
        for i, flagged in enumerate(flags_by_topic.get(topic, [False] * 4)):
            n = 10 if (topic == "python" and i == 0) else 100
            rows.append({"topic": topic, "n_direct_answers": n, "flagged": flagged})
    return pd.DataFrame(rows)


class Reliance(unittest.TestCase):
    def test_relies_on_few_needs_half_of_eligible_quarters(self):
        half = replace(CONFIG, min_flagged_share=0.5)
        rows = reliance_rows({"web": [True, True, False, False], "python": [True, True, False, False]})
        result = relies_on_few(rows, half).set_index("topic")
        self.assertTrue(result.loc["web", "relies_on_few"])  # 2 of 4
        self.assertFalse(result.loc["python", "relies_on_few"])  # 1 of 3 eligible
        self.assertEqual(result.loc["python", "quarters_eligible"], 3)
        self.assertFalse(result.loc["dsa", "relies_on_few"])

    def test_every_quarter_threshold_ignores_ineligible_quarters(self):
        every = replace(CONFIG, min_flagged_share=1.0)
        rows = reliance_rows({"web": [True, True, True, False], "python": [False, True, True, True]})
        result = relies_on_few(rows, every).set_index("topic")
        self.assertFalse(result.loc["web", "relies_on_few"])  # 3 of 4
        self.assertTrue(result.loc["python", "relies_on_few"])  # 3 of 3 eligible


class Fragility(unittest.TestCase):
    def test_rates_come_from_labels_at_the_same_snapshot_and_test_is_nan(self):
        table, answers = quarterly()
        labels = pd.DataFrame(
            {
                "author": ["helper", "helper", "helper3"],
                "snapshot_utc": [T1, T2, T1],
                "is_inactive": [True, False, False],
            }
        )
        activity = pd.DataFrame({"author": ["helper3"], "created_utc": [T1 + DAY]})
        no_posts = pd.DataFrame({"author": pd.Series(dtype="str"), "created_utc": pd.Series(dtype="int64")})
        out = add_fragility(table.reset_index(), answers, labels, activity, no_posts, 90, 10).set_index(["snapshot_utc", "topic"])
        web = out.loc[(T1, "web")]
        self.assertEqual(web["top10_inactive_rate"], 1.0)  # helper is inactive at T1, not at T2
        self.assertEqual(web["answer_share_from_leavers"], 1.0)
        self.assertTrue(out.xs(T2, level="snapshot_utc")[["top10_inactive_rate", "answer_share_from_leavers"]].isna().all().all())
        self.assertTrue(np.isnan(out.loc[(T1, "dsa"), "top10_inactive_rate"]))


    def test_a_post_alone_counts_as_returning(self):
        table, answers = quarterly()
        labels = pd.DataFrame({"author": ["helper"], "snapshot_utc": [T1], "is_inactive": [False]})
        no_comments = pd.DataFrame({"author": pd.Series(dtype="str"), "created_utc": pd.Series(dtype="int64")})
        a_post = pd.DataFrame({"author": ["helper"], "created_utc": [T1 + 5 * DAY]})
        out = add_fragility(table.reset_index(), answers, labels, no_comments, a_post, 90, 10).set_index(["snapshot_utc", "topic"])
        self.assertEqual(out.loc[(T1, "web"), "answer_share_from_leavers"], 0.0)
        self.assertEqual(out.loc[(T1, "web"), "top10_inactive_rate"], 0.0)

if __name__ == "__main__":
    unittest.main()
