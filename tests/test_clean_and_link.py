import unittest

import pandas as pd

from communitypulse.clean import add_author_flags, deduplicate
from communitypulse.link_replies import add_parent_authors, build_reply_edges

BOTS = frozenset({"automoderator"})


def comment(row_id, author, parent_id, post_id="p1", created=100, body="text", retrieved=500):
    return {
        "id": row_id,
        "author": author,
        "parent_id": parent_id,
        "post_id": post_id,
        "created_utc": created,
        "body": body,
        "retrieved_utc": retrieved,
    }


def post(row_id, author, selftext="question"):
    return {"id": row_id, "author": author, "created_utc": 50, "selftext": selftext, "retrieved_utc": 500}


class Deduplicate(unittest.TestCase):
    def test_keeps_the_newest_retrieved_copy(self):
        frame = pd.DataFrame(
            [
                comment("a", "old_name", "t3_p1", retrieved=100),
                comment("a", "new_name", "t3_p1", retrieved=900),
                comment("b", "ann", "t3_p1", created=50),
            ]
        )
        result = deduplicate(frame)
        self.assertEqual(result["id"].tolist(), ["b", "a"])
        self.assertEqual(result.loc[result["id"] == "a", "author"].item(), "new_name")

    def test_a_copy_with_no_retrieval_time_loses(self):
        frame = pd.DataFrame(
            [comment("a", "known", "t3_p1", retrieved=100), comment("a", "unknown", "t3_p1", retrieved=None)]
        )
        self.assertEqual(deduplicate(frame)["author"].item(), "known")


class AuthorFlags(unittest.TestCase):
    def flags(self, author, body="text"):
        frame = pd.DataFrame([comment("a", author, "t3_p1", body=body)])
        return add_author_flags(frame, "body", BOTS).iloc[0]

    def test_named_human_is_a_contributor(self):
        self.assertTrue(self.flags("busy_helper")["is_contributor"])

    def test_deleted_and_missing_authors_are_excluded(self):
        self.assertFalse(self.flags("[deleted]")["is_contributor"])
        self.assertTrue(self.flags("[deleted]")["is_deleted_author"])
        self.assertFalse(self.flags(None)["is_contributor"])

    def test_bot_match_ignores_case(self):
        result = self.flags("AutoModerator")
        self.assertTrue(result["is_bot"])
        self.assertFalse(result["is_contributor"])

    def test_removed_text_does_not_remove_a_named_author(self):
        result = self.flags("ann", body="[removed]")
        self.assertTrue(result["is_removed_text"])
        self.assertTrue(result["is_contributor"])


class LinkReplies(unittest.TestCase):
    def setUp(self):
        posts = pd.DataFrame(
            [post("p1", "asker"), post("p2", "[deleted]"), post("p3", "AutoModerator")]
        )
        comments = pd.DataFrame(
            [
                comment("c1", "ann", "t3_p1"),
                comment("c2", "bob", "t1_c1"),
                comment("c3", "ann", "t1_c1"),
                comment("c4", "ann", "t3_p2", post_id="p2"),
                comment("c5", "ann", "t3_p3", post_id="p3"),
                comment("c6", "ann", "t1_missing"),
                comment("c7", "[deleted]", "t3_p1"),
                comment("c8", "bob", "t1_c7"),
            ]
        )
        linked = add_parent_authors(
            add_author_flags(comments, "body", BOTS), add_author_flags(posts, "selftext", BOTS)
        )
        self.linked = linked.set_index("id")
        self.edges = build_reply_edges(linked)

    def test_reply_to_a_post_and_to_a_comment_resolve_to_the_right_people(self):
        self.assertEqual(self.linked.loc["c1", "parent_author"], "asker")
        self.assertEqual(self.linked.loc["c1", "parent_kind"], "post")
        self.assertEqual(self.linked.loc["c2", "parent_author"], "ann")
        self.assertEqual(self.linked.loc["c2", "parent_kind"], "comment")

    def test_each_kind_of_unusable_parent_gets_its_own_status(self):
        self.assertEqual(self.linked.loc["c4", "parent_status"], "author_deleted")
        self.assertEqual(self.linked.loc["c5", "parent_status"], "bot")
        self.assertEqual(self.linked.loc["c6", "parent_status"], "outside_window")
        self.assertEqual(self.linked.loc["c8", "parent_status"], "author_deleted")

    def test_replying_to_yourself_is_not_a_reply_to_someone_else(self):
        self.assertFalse(self.linked.loc["c3", "is_reply_to_other"])

    def test_unknown_parent_author_still_counts_as_answering_someone_else(self):
        self.assertTrue(self.linked.loc["c6", "is_reply_to_other"])

    def test_edges_only_connect_two_different_known_contributors(self):
        pairs = list(zip(self.edges["comment_id"], self.edges["responder"], self.edges["replied_to"]))
        self.assertEqual(pairs, [("c1", "ann", "asker"), ("c2", "bob", "ann")])

    def test_a_post_and_comment_with_the_same_id_do_not_get_confused(self):
        posts = pd.DataFrame([post("same", "post_author")])
        comments = pd.DataFrame(
            [comment("same", "comment_author", "t3_x"), comment("c9", "ann", "t1_same"), comment("c10", "ann", "t3_same")]
        )
        linked = add_parent_authors(
            add_author_flags(comments, "body", BOTS), add_author_flags(posts, "selftext", BOTS)
        ).set_index("id")
        self.assertEqual(linked.loc["c9", "parent_author"], "comment_author")
        self.assertEqual(linked.loc["c10", "parent_author"], "post_author")


if __name__ == "__main__":
    unittest.main()
