import unittest

from communitypulse.topic_report import _agreement, _ranges_note, _threshold_note

CHATGPT = {
    "annotator": "ChatGPT (model, date)",
    "scored": 292,
    "weighted_accuracy": 0.5531,
    "weighted_lenient_accuracy": 0.7147,
    "cohen_kappa": 0.5734,
    "other_has_topic_rate": 0.7778,
    "comparison": None,
    "precision": {"web": 0.52, "python": 0.56, "career_learning": 0.88, "other": 0.2222},
}


def render(validation):
    return "\n".join(_agreement({"validation": validation}))


class AgreementSection(unittest.TestCase):
    def test_not_scored_yet(self):
        self.assertIn("has not been scored", render({"chatgpt": None, "human": None}))

    def test_chatgpt_headline_and_pending_human_check(self):
        text = render({"chatgpt": CHATGPT, "human": None})
        self.assertIn("labelled by ChatGPT (model, date), not by hand", text)
        for value in ["0.553", "0.715", "0.573", "precision 0.520", "precision 0.222", "77.8%"]:
            self.assertIn(value, text)
        self.assertIn("(web, python)", text)  # topics with precision below 0.6, other excluded
        self.assertIn("is pending", text)

    def test_human_check_with_comparison(self):
        human = {
            "annotator": "human", "scored": 58, "weighted_accuracy": 0.6, "cohen_kappa": 0.62, "comparison": {
                "other_annotator": "ChatGPT", "both_clear": 55, "agreement": 0.8, "cohen_kappa": 0.77,
                "first_accuracy_vs_keywords": 0.6, "second_accuracy_vs_keywords": 0.58,
            },
        }
        text = render({"chatgpt": CHATGPT, "human": human})
        self.assertNotIn("is pending", text)
        self.assertIn("agree on 80.0% (kappa 0.770)", text)


class RangesNote(unittest.TestCase):
    def test_names_the_lowest_topic_quarter(self):
        quarterly = [
            {"topic": "web", "snapshot_date": "2021-01-01", "top10_share": 0.12, "null_top10_mean": 0.11},
            {"topic": "career_learning", "snapshot_date": "2021-10-01", "top10_share": 0.054, "null_top10_mean": 0.081},
        ]
        note = _ranges_note(quarterly)
        self.assertIn("0.054 (`career_learning`, 2021-10-01)", note)
        self.assertIn("null mean from 0.081 to 0.110", note)


class ThresholdNote(unittest.TestCase):
    def report(self, planned):
        reliance = [
            {"topic": "web", "quarters_eligible": 15, "flagged_share": 0.6},
            {"topic": "java_jvm", "quarters_eligible": 15, "flagged_share": 1.0},
            {"topic": "tools", "quarters_eligible": 15, "flagged_share": 0.4},
        ]
        return {"reliance_rule": {"min_flagged_share": 1.0, "planned_min_flagged_share": planned}, "reliance": reliance}

    def test_unchanged_threshold_says_it_was_not_tuned(self):
        self.assertIn("not tuned", _threshold_note(self.report(None)))
        self.assertIn("not tuned", _threshold_note(self.report(1.0)))

    def test_changed_threshold_is_disclosed_with_what_the_plan_flagged(self):
        note = _threshold_note(self.report(0.5))
        self.assertNotIn("not tuned", note)
        self.assertIn("after looking at the results", note)
        self.assertIn("2 of 3 topics (web, java_jvm)", note)


if __name__ == "__main__":
    unittest.main()
