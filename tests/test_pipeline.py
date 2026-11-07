"""Run the whole pipeline on a tiny dump, with awkward values taken from the real data."""

import hashlib
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

import pandas as pd
import zstandard

from communitypulse.config import load_config, to_timestamp
from communitypulse.pipeline import check_tables, format_check_results, run_pipeline

JAN_2021 = to_timestamp(date(2021, 1, 15))
MAY_2021 = to_timestamp(date(2021, 5, 15))


def write_zst(path, records):
    payload = "".join(json.dumps(record) + "\n" for record in records).encode("utf-8")
    path.write_bytes(zstandard.ZstdCompressor().compress(payload))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        (root / "configs").mkdir()
        (root / "raw").mkdir()

        posts = [
            {"id": "p1", "author": "asker", "created_utc": JAN_2021 - 100, "title": "Q", "selftext": "q",
             "retrieved_on": JAN_2021},
            {"id": "old", "author": "veteran", "created_utc": str(to_timestamp(date(2015, 1, 1))), "title": "Old",
             "selftext": "x", "retrieved_on": JAN_2021},
        ]
        comments = [
            {"id": "c1", "author": "stays", "created_utc": str(JAN_2021), "link_id": "t3_p1", "parent_id": "t3_p1",
             "body": "a", "retrieved_on": JAN_2021},
            {"id": "c1", "author": "stays", "created_utc": JAN_2021, "link_id": "t3_p1", "parent_id": "t3_p1",
             "body": "a", "retrieved_on": JAN_2021 + 5},
            {"id": "c2", "author": "stays", "created_utc": float(JAN_2021 + 1), "link_id": "t3_p1",
             "parent_id": "t3_p1", "body": "b", "retrieved_on": JAN_2021},
            {"id": "c3", "author": "gone", "created_utc": JAN_2021 + 2, "link_id": "t3_p1", "parent_id": "t3_p1",
             "body": "c", "retrieved_utc": JAN_2021},
            {"id": "c4", "author": "gone", "created_utc": JAN_2021 + 3, "link_id": "t3_p1", "parent_id": "t3_p1",
             "body": "d", "retrieved_on": JAN_2021},
            {"id": "c5", "author": "AutoModerator", "created_utc": JAN_2021 + 4, "link_id": "t3_p1",
             "parent_id": "t3_p1", "body": "bot", "retrieved_on": JAN_2021},
            {"id": "c6", "author": "[deleted]", "created_utc": JAN_2021 + 5, "link_id": "t3_p1",
             "parent_id": "t3_p1", "body": "[removed]", "retrieved_on": JAN_2021},
            {"id": "10", "author": "asker", "created_utc": JAN_2021 + 6, "link_id": "t3_p1", "parent_id": "t3_p1",
             "body": "e", "retrieved_on": JAN_2021},
            {"id": "c8", "author": "stays", "created_utc": JAN_2021 + 7, "link_id": "t3_p1", "parent_id": 36,
             "body": "numeric parent", "retrieved_on": JAN_2021},
            {"id": "c9", "author": "stays", "created_utc": MAY_2021, "link_id": "t3_p1", "parent_id": "t1_c1",
             "body": "still here", "retrieved_on": MAY_2021},
            {"id": "past", "author": "veteran", "created_utc": to_timestamp(date(2015, 2, 1)), "link_id": "t3_old",
             "parent_id": "t3_old", "body": "before window", "retrieved_on": JAN_2021},
        ]
        comments_sha = write_zst(root / "raw" / "comments.zst", comments)
        posts_sha = write_zst(root / "raw" / "posts.zst", posts)

        config_text = f"""
[data]
subreddit = "testing"
start = 2020-01-01
end = 2024-01-01
raw_comments = "raw/comments.zst"
raw_posts = "raw/posts.zst"
comments_sha256 = "{comments_sha}"
posts_sha256 = "{posts_sha}"
interim_dir = "interim"
processed_dir = "processed"
report_path = "report.json"

[bots]
accounts = ["AutoModerator"]

[labels]
observation_days = 90
horizon_days = 90
min_observation_replies = 2
first_snapshot = 2021-04-01
last_snapshot = 2021-04-01

[splits]
validation_start = 2022-01-01
test_start = 2023-01-01
"""
        self.config_path = root / "configs" / "pipeline.toml"
        self.config_path.write_text(config_text, encoding="utf-8")
        self.root = root

    def table(self, name):
        return pd.read_parquet(self.root / "processed" / f"{name}.parquet")

    def test_full_run_produces_correct_tables(self):
        report = run_pipeline(load_config(self.config_path))

        comments = self.table("comments")
        self.assertEqual(report["ingest"]["comments"], {"rows_read": 11, "rows_in_window": 10})
        self.assertEqual(report["duplicates_removed"]["comments"], 1)
        self.assertEqual(set(comments["author"]), {"stays", "gone", "asker"})

        numeric = comments.set_index("id").loc["c8"]
        self.assertEqual(numeric["parent_author"], "asker")

        edges = self.table("reply_edges")
        self.assertIn(("c8", "stays", "asker"), set(zip(edges["comment_id"], edges["responder"], edges["replied_to"])))
        self.assertTrue(edges["responder"].ne(edges["replied_to"]).all())

        labels = self.table("contributor_labels").set_index("author")
        self.assertEqual(sorted(labels.index), ["gone", "stays"])
        self.assertTrue(labels.loc["gone", "is_inactive"])
        self.assertFalse(labels.loc["stays", "is_inactive"])
        self.assertTrue((labels["split"] == "train").all())

        activity = self.table("user_activity_monthly").set_index(["author", "month"])
        self.assertEqual(activity.loc[("stays", "2021-01"), "n_comments"], 3)
        self.assertEqual(activity.loc[("stays", "2021-01"), "n_partners"], 1)
        self.assertEqual(activity.loc[("asker", "2021-01"), "n_posts"], 1)
        self.assertEqual(activity.loc[("asker", "2021-01"), "n_replies_received"], 5)

        first_seen = pd.read_parquet(self.root / "interim" / "author_first_seen.parquet").set_index("author")
        self.assertEqual(first_seen.loc["veteran", "first_seen_utc"], to_timestamp(date(2015, 1, 1)))
        self.assertNotIn("[deleted]", first_seen.index)

    def test_second_run_writes_an_identical_report(self):
        config = load_config(self.config_path)
        run_pipeline(config)
        first = (self.root / "report.json").read_bytes()
        self.assertNotIn(b"\r\n", first)
        run_pipeline(config)
        self.assertEqual((self.root / "report.json").read_bytes(), first)

    def test_check_accepts_saved_tables_and_rejects_changed_or_missing_ones(self):
        config = load_config(self.config_path)
        run_pipeline(config)

        def statuses():
            return {result["file"]: result["status"] for result in check_tables(config)}

        self.assertEqual(len(statuses()), 7)
        self.assertEqual(set(statuses().values()), {"OK"})
        self.assertIn("All 7 files match", format_check_results(check_tables(config)))

        # Same row count, different values: only the hash can catch this.
        labels_path = self.root / "processed" / "contributor_labels.parquet"
        labels = pd.read_parquet(labels_path)
        labels["is_inactive"] = ~labels["is_inactive"]
        labels.to_parquet(labels_path, index=False)
        self.assertEqual(statuses()["processed/contributor_labels.parquet"], "DIFFERENT")

        labels_path.unlink()
        (self.root / "interim" / "author_first_seen.parquet").unlink()
        self.assertEqual(statuses()["processed/contributor_labels.parquet"], "MISSING")
        self.assertEqual(statuses()["interim/author_first_seen.parquet"], "MISSING")
        self.assertEqual(statuses()["processed/posts.parquet"], "OK")

        printed = format_check_results(check_tables(config))
        self.assertIn("2 of 7 files do not match", printed)
        self.assertRegex(printed, r"processed/contributor_labels\.parquet\s+\d+\s+-\s+MISSING")

    def test_changed_input_is_rejected(self):
        with open(self.root / "raw" / "posts.zst", "ab") as stream:
            stream.write(b"tampered")
        with self.assertRaisesRegex(ValueError, "sha256"):
            run_pipeline(load_config(self.config_path))

    def test_missing_input_explains_where_to_get_it(self):
        (self.root / "raw" / "posts.zst").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "README"):
            run_pipeline(load_config(self.config_path))


if __name__ == "__main__":
    unittest.main()
