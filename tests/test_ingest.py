import unittest

from communitypulse.ingest import normalize_comment, normalize_parent_id, parse_int, to_base36


class ParseInt(unittest.TestCase):
    def test_accepts_every_timestamp_type_found_in_the_dump(self):
        self.assertEqual(parse_int(1253767158), 1253767158)
        self.assertEqual(parse_int("1253767158"), 1253767158)
        self.assertEqual(parse_int(1253767158.0), 1253767158)

    def test_blank_values_become_none(self):
        self.assertIsNone(parse_int(None))
        self.assertIsNone(parse_int(""))


class ParentIds(unittest.TestCase):
    def test_base36_conversion(self):
        self.assertEqual(to_base36(0), "0")
        self.assertEqual(to_base36(35), "z")
        self.assertEqual(to_base36(36), "10")

    def test_integer_parent_becomes_a_comment_reference(self):
        self.assertEqual(normalize_parent_id(36), "t1_10")

    def test_string_parents_are_kept(self):
        self.assertEqual(normalize_parent_id("t3_abc"), "t3_abc")

    def test_missing_parent_is_none(self):
        self.assertIsNone(normalize_parent_id(None))

    def test_unknown_format_fails_loudly(self):
        with self.assertRaises(ValueError):
            normalize_parent_id("t5_abc")


class NormalizeComment(unittest.TestCase):
    def test_falls_back_to_retrieved_utc_and_strips_link_prefix(self):
        row = normalize_comment(
            {
                "id": "c1",
                "author": "ann",
                "created_utc": "100",
                "link_id": "t3_p1",
                "parent_id": "t3_p1",
                "body": "hello",
                "score": 2,
                "retrieved_utc": 200,
            }
        )
        self.assertEqual(row["created_utc"], 100)
        self.assertEqual(row["post_id"], "p1")
        self.assertEqual(row["retrieved_utc"], 200)
        self.assertIsNone(row["distinguished"])


if __name__ == "__main__":
    unittest.main()
