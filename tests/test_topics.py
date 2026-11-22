import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from communitypulse.config import to_timestamp
from communitypulse.topic_validation import cohen_kappa, compare_annotators, read_labels, score_validation, wilson_interval
from communitypulse.topics import (
    OTHER,
    UNKNOWN,
    assign_topics,
    build_topic_features,
    clean_body,
    load_topic_config,
    normalize_flair,
    topic_feature_columns,
    topic_scores,
    validation_sample,
)

ROOT = Path(__file__).resolve().parent.parent
CONFIG = load_topic_config(ROOT / "configs" / "topics.toml")
DAY = 86400


def classify(title, body="", flair=None):
    posts = pd.DataFrame(
        {
            "id": ["p"], "author": ["someone"], "created_utc": [0], "title": [title], "selftext": [body],
            "link_flair_text": [flair], "distinguished": [None],
        }
    )
    return assign_topics(posts, CONFIG, frozenset()).iloc[0]


def matched(title, body=""):
    return classify(title, body)["matched_topics"].split("|")


class ConfigLoading(unittest.TestCase):
    def test_real_config_loads(self):
        self.assertEqual(len(CONFIG.topics), 11)
        self.assertEqual(len(set(CONFIG.topic_names)), 11)
        self.assertEqual(CONFIG.names[-1], OTHER)
        self.assertTrue(CONFIG.patterns_frozen)

    def test_every_example_classifies_to_its_own_topic(self):
        for topic in CONFIG.topics:
            for example in topic.examples:
                with self.subTest(topic=topic.name, example=example):
                    self.assertEqual(classify(example)["primary_topic"], topic.name)

    def write(self, text):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "topics.toml"
        base = (ROOT / "configs" / "topics.toml").read_text(encoding="utf-8")
        path.write_text(base + text, encoding="utf-8")
        return path

    def test_invalid_regex_raises(self):
        path = self.write('\n[[topics]]\nname = "broken"\nlabel = "x"\npatterns = [\'(unclosed\']\n')
        with self.assertRaisesRegex(ValueError, "broken"):
            load_topic_config(path)

    def test_duplicate_name_raises(self):
        path = self.write('\n[[topics]]\nname = "web"\nlabel = "x"\npatterns = [\'\\bx\\b\']\n')
        with self.assertRaisesRegex(ValueError, "unique"):
            load_topic_config(path)

    def test_other_is_reserved(self):
        path = self.write('\n[[topics]]\nname = "other"\nlabel = "x"\npatterns = [\'\\bx\\b\']\n')
        with self.assertRaisesRegex(ValueError, "reserved"):
            load_topic_config(path)


class AmbiguousTokens(unittest.TestCase):
    def test_javascript_is_web_not_java(self):
        row = classify("JavaScript closures")
        self.assertEqual(row["primary_topic"], "web")
        self.assertNotIn("java_jvm", row["matched_topics"])

    def test_languages(self):
        self.assertEqual(classify("Java streams")["primary_topic"], "java_jvm")
        self.assertEqual(classify("C# delegates")["primary_topic"], "csharp_dotnet")
        self.assertEqual(classify("C++ templates")["primary_topic"], "c_systems")
        self.assertEqual(classify("pointers in C")["primary_topic"], "c_systems")
        self.assertEqual(classify("golang")["primary_topic"], "c_systems")
        self.assertEqual(classify("regression in R")["primary_topic"], "data_ml")

    def test_go_after_a_word_matches_c_systems(self):
        self.assertIn("c_systems", matched("Python or Go?"))

    def test_no_c_systems_for_paths_letters_or_a_leading_go(self):
        for title in ["Error at C:\\Users\\x", "options a, b or c", "Go back to step 1"]:
            with self.subTest(title=title):
                self.assertNotIn("c_systems", classify(title)["matched_topics"])

    def test_capital_c_rule_alone(self):
        # Only the case-sensitive capital-C pattern can match these, so removing it must fail the test.
        for title, flair in [("Why is my C code slow", None), ("how do loops work", "C")]:
            with self.subTest(title=title, flair=flair):
                row = classify(title, flair=flair)
                self.assertEqual(row["primary_topic"], "c_systems")
                self.assertEqual(row["matched_topics"], "c_systems")

    def test_dev_pass_exclusions(self):
        self.assertNotIn("dsa", classify("MERN stack or full-stack?")["matched_topics"])
        self.assertIn("dsa", matched("stack and queue"))
        self.assertNotIn("mobile_game", classify("that is fair game")["matched_topics"])
        self.assertNotIn("mobile_game", classify("a mobile-friendly site")["matched_topics"])


class Scoring(unittest.TestCase):
    def test_title_match_beats_one_body_match(self):
        self.assertEqual(classify("Question about java", "I also use sql")["primary_topic"], "java_jvm")

    def test_tie_goes_to_the_earlier_topic(self):
        self.assertEqual(classify("python javascript")["primary_topic"], "web")

    def test_body_matches_are_capped(self):
        row = classify("help", "java " * 20)
        self.assertEqual(row["score_java_jvm"], CONFIG.body_match_cap)

    def test_no_match_is_other(self):
        row = classify("help me please", "it doesn't work")
        self.assertEqual(row["primary_topic"], OTHER)
        self.assertEqual(row["matched_topics"], "")
        self.assertEqual(row["n_matched_topics"], 0)

    def test_removed_body_counts_for_nothing(self):
        self.assertTrue(classify("help", "[removed]")["body_removed"])
        self.assertEqual(clean_body(pd.Series(["[removed]", "[deleted]", None])).tolist(), ["", "", ""])

    def test_urls_in_the_body_do_not_count(self):
        row = classify("help", "see https://github.com/x for my code")
        self.assertEqual(row["score_tools"], 0)

    def test_flair_counts_like_the_title(self):
        self.assertEqual(classify("how do loops work", flair="Python")["primary_topic"], "python")

    def test_scores_are_int64_in_config_order(self):
        scores = topic_scores(pd.Series(["java"]), pd.Series([""]), CONFIG)
        self.assertEqual(list(scores.columns), list(CONFIG.topic_names))
        self.assertTrue(all(dtype == "int64" for dtype in scores.dtypes))


class FlairAndQuestions(unittest.TestCase):
    def test_normalize_flair(self):
        flair = pd.Series([" Question ", "QUESTION", "question", None, "Something New", "Code  Review"])
        self.assertEqual(
            normalize_flair(flair, CONFIG.flair_types).tolist(),
            ["question", "question", "question", "none", "other_flair", "code_review"],
        )

    def test_is_question_excludes_sharing_bots_and_moderators(self):
        posts = pd.DataFrame(
            {
                "id": list("abcdef"),
                "author": ["x", "x", "AutoModerator", "mod", "[deleted]", "x"],
                "created_utc": [0] * 6,
                "title": ["t"] * 6,
                "selftext": [""] * 6,
                "link_flair_text": ["Resource", "Tutorial", None, None, None, "Debugging"],
                "distinguished": [None, None, None, "moderator", None, None],
            }
        )
        table = assign_topics(posts, CONFIG, frozenset({"automoderator"}))
        self.assertEqual(table["is_question"].tolist(), [False, False, False, False, True, True])
        self.assertNotIn("author", table.columns)


def sample_inputs(n_per_topic=40):
    names = list(CONFIG.names)
    rows = [(f"{name}_{i}", name) for name in names for i in range(n_per_topic)]
    post_topics = pd.DataFrame(
        {"post_id": [r[0] for r in rows], "primary_topic": [r[1] for r in rows], "is_question": True}
    )
    posts = pd.DataFrame(
        {
            "id": post_topics["post_id"],
            "author": "secret_author",
            "created_utc": to_timestamp(date(2021, 3, 5)),
            "title": "thanks /u/helpful_person",
            "selftext": ["word  " * 400 + " ask u/someone"] * (len(rows) - 1) + ["[removed]"],
            "link_flair_text": None,
        }
    )
    return post_topics, posts


class ValidationSample(unittest.TestCase):
    def test_sample_is_deterministic_stratified_and_blind(self):
        post_topics, posts = sample_inputs()
        first = validation_sample(post_topics, posts, CONFIG, seed=575)
        assert_frame_equal(first, validation_sample(post_topics, posts, CONFIG, seed=575))
        self.assertEqual(len(first), CONFIG.per_topic * len(CONFIG.names))
        strata = first["post_id"].str.rsplit("_", n=1).str[0].value_counts()
        self.assertTrue((strata <= CONFIG.per_topic).all())
        self.assertEqual(list(first.columns), ["post_id", "month", "title", "flair", "body_excerpt", "human_topic", "notes"])
        self.assertEqual(first["month"].iloc[0], "2021-03")

    def test_excerpt_is_short_and_masked(self):
        post_topics, posts = sample_inputs(n_per_topic=2)
        sample = validation_sample(post_topics, posts, CONFIG, seed=1)
        self.assertTrue((sample["body_excerpt"].str.len() <= CONFIG.excerpt_chars).all())
        self.assertFalse(sample["title"].str.contains("helpful_person").any())
        self.assertTrue(sample["title"].str.contains("u/[user]", regex=False).all())
        removed = sample[sample["post_id"] == posts["id"].iloc[-1]]
        self.assertEqual(removed["body_excerpt"].tolist(), ["(body removed)"])
        everything = sample.to_csv(index=False)
        self.assertNotIn("secret_author", everything)
        self.assertNotIn("primary_topic", everything)

    def test_mentions_in_the_body_are_masked(self):
        post_topics, posts = sample_inputs(n_per_topic=1)
        posts = posts.assign(selftext="thanks u/someone and /u/another-one for the help")
        sample = validation_sample(post_topics, posts, CONFIG, seed=1)
        self.assertFalse(sample["body_excerpt"].str.contains("someone|another-one").any())
        self.assertTrue(sample["body_excerpt"].str.startswith("thanks u/[user] and u/[user]").all())

    def test_small_strata_keep_every_row(self):
        post_topics, posts = sample_inputs(n_per_topic=3)
        self.assertEqual(len(validation_sample(post_topics, posts, CONFIG, seed=1)), 3 * len(CONFIG.names))


SHARES = {"web": 0.5, "python": 0.3, OTHER: 0.2}


def predictions():
    return pd.DataFrame(
        {
            "post_id": ["a", "b", "c", "d", "e", "f"],
            "primary_topic": ["web", "web", "web", "python", "python", OTHER],
            "matched_topics": ["web|python", "web", "web", "python", "python", ""],
        }
    )


class ScoreValidation(unittest.TestCase):
    def labels(self, values):
        return pd.DataFrame({"post_id": list("abcdef")[: len(values)], "human_topic": values})

    def test_precision_lenient_and_weighted_accuracy(self):
        result = score_validation(self.labels(["python", "web", " Web ", "python", "web", "web"]), predictions(), SHARES)
        by_topic = {row["topic"]: row for row in result["per_topic"]}
        self.assertAlmostEqual(by_topic["web"]["precision"], 2 / 3)
        self.assertAlmostEqual(by_topic["web"]["lenient_precision"], 1.0)
        self.assertAlmostEqual(by_topic["python"]["precision"], 0.5)
        self.assertAlmostEqual(by_topic[OTHER]["precision"], 0.0)
        self.assertAlmostEqual(result["weighted_accuracy"], 0.5 * 2 / 3 + 0.3 * 0.5 + 0.2 * 0.0)
        self.assertEqual(result["other_has_topic_rate"], 1.0)
        for row in result["per_topic"]:
            self.assertGreaterEqual(row["lenient_precision"], row["precision"])
        self.assertEqual(result["confusion"]["web"]["python"], 1)

    def test_wilson_interval(self):
        low, high = wilson_interval(8, 10)
        self.assertAlmostEqual(low, 0.4902, places=3)
        self.assertAlmostEqual(high, 0.9433, places=3)
        self.assertTrue(np.isnan(wilson_interval(0, 0)[0]))

    def test_kappa_matches_a_hand_computation(self):
        # po = 4/6; pe = (3/6)(3/6) + (2/6)(2/6) + (1/6)(1/6) = 14/36
        first = ["web", "web", "web", "python", "python", OTHER]
        second = ["web", "web", "python", "python", "web", OTHER]
        self.assertAlmostEqual(cohen_kappa(first, second), (4 / 6 - 14 / 36) / (1 - 14 / 36))
        self.assertEqual(cohen_kappa(first, first), 1.0)

    def test_blank_and_unclear_rows(self):
        result = score_validation(self.labels(["web", "", "unclear", "python", None, "other"]), predictions(), SHARES)
        self.assertEqual((result["blank"], result["unclear"], result["scored"]), (2, 1, 3))
        self.assertEqual(result["sample_accuracy"], 1.0)

    def test_unknown_label_names_the_row(self):
        with self.assertRaisesRegex(ValueError, "row 3 .*post_id b.*'javascript'"):
            score_validation(self.labels(["web", "javascript"]), predictions(), SHARES)

    def test_labels_file_may_hold_only_post_id_and_label(self):
        labels = pd.DataFrame({"post_id": ["a", "d"], "human_topic": ["WEB", "python "]})
        self.assertEqual(score_validation(labels, predictions(), SHARES)["sample_accuracy"], 1.0)


class LabelFiles(unittest.TestCase):
    def test_excel_bom_and_extra_columns_in_any_order(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "labels.csv"
        path.write_bytes("notes,human_topic,month,post_id\r\n,web,2021-01,a\r\n".encode("utf-8-sig"))
        labels = read_labels(path)
        self.assertEqual(labels["post_id"].tolist(), ["a"])
        self.assertEqual(score_validation(labels, predictions(), SHARES)["sample_accuracy"], 1.0)

    def test_missing_column_raises(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "labels.csv"
        path.write_text("post_id,topic\na,web\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "human_topic"):
            read_labels(path)


class CompareAnnotators(unittest.TestCase):
    def frame(self, values):
        return pd.DataFrame({"post_id": list("abcdef")[: len(values)], "human_topic": values})

    def test_agreement_kappa_and_accuracy_on_shared_rows(self):
        # predictions: a,b,c web; d,e python; f other
        first = self.frame(["web", "web", "python", "python", "unclear", "web"])
        second = self.frame(["web", "python", "python", "python", "web", ""])
        result = compare_annotators(first, second, predictions(), list(SHARES))
        self.assertEqual(result["both_labelled"], 5)  # f is blank for the second annotator
        self.assertEqual(result["both_clear"], 4)  # e is unclear for the first
        self.assertAlmostEqual(result["agreement"], 3 / 4)
        self.assertAlmostEqual(result["agreement_with_unclear"], 3 / 5)
        # rows a-d: first = web, web, python, python; second = web, python, python, python
        # po = 3/4; pe = (2/4)(1/4) + (2/4)(3/4) = 1/2
        self.assertAlmostEqual(result["cohen_kappa"], (3 / 4 - 1 / 2) / (1 - 1 / 2))
        # keywords on a-d: web, web, web, python
        self.assertAlmostEqual(result["first_accuracy_vs_keywords"], 3 / 4)
        self.assertAlmostEqual(result["second_accuracy_vs_keywords"], 2 / 4)
        self.assertEqual(result["confusion"]["web"]["python"], 1)
        self.assertEqual(result["confusion"]["unclear"]["web"], 1)

    def test_identical_labels_agree_fully(self):
        labels = self.frame(["web", "python", "other"])
        result = compare_annotators(labels, labels, predictions(), list(SHARES))
        self.assertEqual((result["agreement"], result["cohen_kappa"]), (1.0, 1.0))

    def test_unknown_label_raises(self):
        with self.assertRaises(ValueError):
            compare_annotators(self.frame(["web"]), self.frame(["rust"]), predictions(), list(SHARES))


SNAPSHOT_TS = to_timestamp(date(2021, 4, 1))
START = SNAPSHOT_TS - 90 * DAY
NAMES = ["web", "python"]


def feature_inputs():
    labels = pd.DataFrame(
        {
            "author": ["ann", "bob", "cat"],
            "snapshot_date": "2021-04-01",
            "snapshot_utc": SNAPSHOT_TS,
            "split": "train",
            "n_observation_replies": [4, 2, 0],
            "is_inactive": [False, True, True],
        }
    )
    comments = pd.DataFrame(
        [
            ("ann", START, "w1", True),
            ("ann", SNAPSHOT_TS - 1, "p1", True),
            ("ann", START - 1, "w1", True),  # before the window
            ("ann", SNAPSHOT_TS, "w1", True),  # at the snapshot: excluded
            ("ann", START + 5, "o1", True),
            ("ann", START + 6, "missing", True),  # thread not in post_topics
            ("ann", START + 7, "w1", False),  # self-reply
            ("bob", START + 8, "w1", True),
            ("bob", START + 9, "p1", True),
            ("zed", START + 10, "w1", True),  # not labelled, still a peer
        ],
        columns=["author", "created_utc", "post_id", "is_reply_to_other"],
    )
    post_topics = pd.DataFrame({"post_id": ["w1", "p1", "o1"], "primary_topic": ["web", "python", OTHER]})
    return labels, comments, post_topics


def features(labels=None, comments=None, post_topics=None):
    default = feature_inputs()
    return build_topic_features(
        default[0] if labels is None else labels,
        default[1] if comments is None else comments,
        default[2] if post_topics is None else post_topics,
        90,
        NAMES,
    )


class TopicFeatures(unittest.TestCase):
    def test_window_boundaries_unknown_and_self_replies(self):
        ann = features().iloc[0]
        self.assertEqual(ann["topic_replies_web"], 1)  # START included, START-1 and SNAPSHOT_TS excluded
        self.assertEqual(ann["topic_replies_python"], 1)  # SNAPSHOT_TS - 1 included
        self.assertEqual(ann["topic_replies_other"], 1)
        self.assertEqual(ann["topic_replies_unknown"], 1)
        self.assertEqual(ann["topic_n_topics"], 2)

    def test_sum_equals_replies_to_others(self):
        out = features()
        replies = out[[f"topic_replies_{t}" for t in [*NAMES, OTHER, UNKNOWN]]].sum(axis=1)
        self.assertEqual(replies.tolist(), feature_inputs()[0]["n_observation_replies"].tolist())

    def test_future_rows_do_not_change_the_output(self):
        labels, comments, post_topics = feature_inputs()
        future = pd.DataFrame(
            [("ann", SNAPSHOT_TS + 10, "p1", True), ("bob", SNAPSHOT_TS, "w1", True), ("new", SNAPSHOT_TS + 1, "p1", True)],
            columns=comments.columns,
        )
        assert_frame_equal(features(), features(comments=pd.concat([comments, future], ignore_index=True)))

    def test_entropy_top_share_and_zeros(self):
        out = features().set_index("author")
        self.assertAlmostEqual(out.loc["bob", "topic_entropy"], np.log(2))
        self.assertAlmostEqual(out.loc["bob", "topic_top_share"], 0.5)
        self.assertEqual(out.loc["cat", "topic_entropy"], 0.0)
        self.assertEqual(out.loc["cat", "topic_log_peers"], 0.0)
        self.assertEqual(out.loc["cat", "topic_top_share"], 0.0)
        # web had 3 distinct repliers (ann, bob, zed), python 2 (ann, bob)
        self.assertAlmostEqual(out.loc["bob", "topic_log_peers"], (np.log1p(3) + np.log1p(2)) / 2)

    def test_one_topic_has_zero_entropy(self):
        labels, comments, post_topics = feature_inputs()
        only_web = comments[comments["post_id"] == "w1"]
        self.assertEqual(features(comments=only_web).set_index("author").loc["bob", "topic_entropy"], 0.0)

    def test_rows_order_and_keys_match_labels_and_no_label_leaks(self):
        labels = feature_inputs()[0].iloc[[2, 0, 1]]
        out = features(labels=labels)
        self.assertEqual(out["author"].tolist(), ["cat", "ann", "bob"])
        self.assertEqual(list(out.columns), ["author", "snapshot_date", "snapshot_utc", "split", *topic_feature_columns(NAMES)])
        for column in ["is_inactive", "score", "num_comments", "retrieved_utc"]:
            self.assertNotIn(column, out.columns)

    def test_labels_without_label_column_work(self):
        labels = feature_inputs()[0].drop(columns=["is_inactive", "n_observation_replies"])
        self.assertEqual(len(features(labels=labels)), 3)


if __name__ == "__main__":
    unittest.main()
