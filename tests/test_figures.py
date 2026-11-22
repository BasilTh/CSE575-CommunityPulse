import copy
import json
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from communitypulse import figure_text as text
from communitypulse.figure_data import growth_category, quarter_span
from communitypulse.figures import (
    DPI,
    FIGURES,
    SIZE,
    answerer_series,
    check_takeaways,
    figures_readme,
    flagged_topics,
    fragility_rows,
    growth_groups,
    growth_ratio,
    growth_ratios,
    load_report,
    percent_range,
    planned_rule_count,
    plot_fragility,
    plot_reliance,
    plot_sizes,
    plot_unanswered,
    precision_intervals,
    precision_rows,
    quarter_label,
    quarter_position,
    reliance_panels,
    save_figure,
    size_rows,
    topic_labels,
    unanswered_rows,
    with_validation_counts,
)

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
REPORT = load_report(REPORTS)
VALIDATION = json.loads((REPORTS / "part4_validation_chatgpt.json").read_text(encoding="utf-8"))


def changed(change) -> dict:
    report = copy.deepcopy(REPORT)
    change(report)
    return report


def row(rows: list[dict], topic: str) -> dict:
    return next(r for r in rows if r["topic"] == topic)


def set_last_quarters(report: dict, topic: str, value: int) -> None:
    counts = report["answerers_by_snapshot"][topic]
    for date in sorted(counts)[-4:]:
        counts[date] = value


def png_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    chunks, at = [], 8
    while at < len(data):
        (length,) = struct.unpack(">I", data[at:at + 4])
        chunks.append((data[at + 4:at + 8], data[at + 8:at + 8 + length]))
        at += 12 + length
    return chunks


class Quarters(unittest.TestCase):
    def test_label_names_the_window_before_the_snapshot(self):
        self.assertEqual(quarter_label("2020-04-01"), "2020 Q1")
        self.assertEqual(quarter_label("2021-01-01"), "2020 Q4")
        self.assertEqual(quarter_label("2023-10-01"), "2023 Q3")

    def test_position_is_a_year_fraction(self):
        self.assertEqual(quarter_position("2020-04-01"), 2020.0)
        self.assertEqual(quarter_position("2021-01-01"), 2020.75)

    def test_rejects_dates_that_are_not_quarter_starts(self):
        for date in ["2020-05-01", "2020-04-02", "April 2020"]:
            with self.subTest(date=date), self.assertRaises(ValueError):
                quarter_label(date)

    def test_span(self):
        self.assertEqual(quarter_span(["2021-01-01", "2020-04-01"]), "2020 Q1–2020 Q4")


class DataPrep(unittest.TestCase):
    def test_labels_include_other(self):
        labels = topic_labels(REPORT)
        self.assertEqual(labels["other"], "Other (no keyword match)")
        self.assertEqual(labels["data_ml"], "Data science and ML")

    def test_flagged_topics_leave_out_other(self):
        self.assertEqual(flagged_topics(REPORT), ("databases", "java_jvm", "csharp_dotnet", "c_systems"))

    def test_reliance_panels_sorted_by_excess(self):
        panels = reliance_panels(REPORT)
        self.assertEqual(len(panels), 12)
        self.assertEqual(panels[0].topic, "csharp_dotnet")
        self.assertEqual(panels[-1].topic, "career_learning")
        self.assertAlmostEqual(panels[0].excess, 0.090, places=3)
        excess = [p.excess for p in panels]
        self.assertEqual(excess, sorted(excess, reverse=True))
        for panel in panels:
            with self.subTest(topic=panel.topic):
                self.assertEqual(len(panel.observed), 15)
                self.assertEqual(len(panel.x), 15)
                self.assertTrue(all(m <= p for m, p in zip(panel.null_mean, panel.null_p95)))

    def test_other_meets_rule_but_is_not_flagged(self):
        other = next(p for p in reliance_panels(REPORT) if p.topic == "other")
        self.assertTrue(other.meets_rule)
        self.assertFalse(other.flagged)

    def test_planned_rule_count_comes_from_flagged_share(self):
        self.assertEqual(planned_rule_count(REPORT), (9, 12))
        stricter = changed(lambda r: r["reliance_rule"].update(planned_min_flagged_share=0.9))
        self.assertEqual(planned_rule_count(stricter), (5, 12))

    def test_growth_ratio(self):
        self.assertEqual(growth_ratio([1, 1, 1, 1, 2, 2, 2, 2]), 2.0)
        self.assertAlmostEqual(growth_ratios(REPORT)["data_ml"], 1.94, places=2)
        with self.assertRaises(ValueError):
            growth_ratio([1, 2, 3])
        with self.assertRaises(ValueError):
            growth_ratio([0, 0, 0, 0, 1])

    def test_growth_categories(self):
        self.assertEqual(growth_category(0.99), "flat")
        self.assertEqual(growth_category(1.02), "flat")
        self.assertEqual(growth_category(0.92), "fell")
        self.assertEqual(growth_category(1.10), "grew")
        groups = growth_groups(REPORT)
        self.assertEqual(groups["fell"], ("python",))
        self.assertEqual(groups["flat"], ("csharp_dotnet",))
        self.assertEqual(len(groups["grew"]), 9)

    def test_answerer_series_in_date_order(self):
        series = answerer_series(REPORT)["data_ml"]
        self.assertEqual(len(series), 15)
        self.assertEqual(series[0], ("2020-04-01", 326))
        self.assertEqual([d for d, _ in series], sorted(d for d, _ in series))

    def test_rows_sort_descending(self):
        for rows in [size_rows(REPORT), unanswered_rows(REPORT), precision_rows(REPORT)]:
            values = [r[2] for r in rows]
            self.assertEqual(values, sorted(values, reverse=True))
            self.assertEqual(len(rows), 12)
            self.assertNotIn("all questions", [r[0] for r in rows])

    def test_fragility_rows_end_with_all(self):
        rows = fragility_rows(REPORT)
        self.assertEqual(len(rows), 13)
        self.assertEqual(rows[-1][:2], ("all", "All answers"))
        leavers = [r[3] for r in rows[:-1]]
        self.assertEqual(leavers, sorted(leavers, reverse=True))

    def test_percent_range_on_report_values(self):
        leavers = [f["mean_answer_share_from_leavers"] for f in REPORT["fragility"] if f["topic"] != "all"]
        self.assertEqual(percent_range(leavers), (25, 43))
        top10 = [f["mean_top10_inactive_rate"] for f in REPORT["fragility"] if f["topic"] != "all"]
        self.assertEqual(percent_range(top10), (0, 7))


class ValidationCounts(unittest.TestCase):
    def test_wilson_intervals_match_the_validation_report(self):
        intervals = precision_intervals(REPORT)
        for entry in VALIDATION["per_topic"]:
            with self.subTest(topic=entry["topic"]):
                low, high, n = intervals[entry["topic"]]
                self.assertEqual(n, entry["scored"])
                self.assertAlmostEqual(low, entry["precision_ci95"][0], places=3)
                self.assertAlmostEqual(high, entry["precision_ci95"][1], places=3)

    def test_disagreeing_reports_raise(self):
        validation = copy.deepcopy(VALIDATION)
        row(validation["per_topic"], "web")["correct"] = 20
        with self.assertRaisesRegex(ValueError, "disagree on web"):
            with_validation_counts(REPORT, validation)


class Takeaways(unittest.TestCase):
    def test_current_report_passes(self):
        check_takeaways(REPORT)

    def assert_breaks(self, change, message: str):
        with self.assertRaisesRegex(ValueError, message):
            check_takeaways(changed(change))

    def test_flag_change(self):
        self.assert_breaks(lambda r: row(r["reliance"], "databases").update(relies_on_few=False), "flagged topics")

    def test_data_ml_no_longer_most_unanswered(self):
        self.assert_breaks(lambda r: row(r["per_topic"], "web").update(unanswered_rate=0.9), "highest unanswered")

    def test_other_share_outside_almost_a_quarter(self):
        for share in (0.26, 0.19):
            with self.subTest(share=share):
                self.assert_breaks(lambda r: row(r["per_topic"], "other").update(share=share), "almost a quarter")

    def test_career_learning_beats_the_null(self):
        self.assert_breaks(lambda r: row(r["reliance"], "career_learning").update(mean_top10_share=0.5), "career")

    def test_python_gains_answerers(self):
        self.assert_breaks(lambda r: set_last_quarters(r, "python", 5000), "lost answerers")

    def test_csharp_falls(self):
        self.assert_breaks(lambda r: set_last_quarters(r, "csharp_dotnet", 100), "lost answerers")

    def test_data_ml_no_longer_grows_most(self):
        self.assert_breaks(lambda r: set_last_quarters(r, "tools", 50_000), "largest growth ratio")

    def test_top10_leave_often(self):
        self.assert_breaks(lambda r: row(r["fragility"], "web").update(mean_top10_inactive_rate=0.2), "10%")

    def test_missing_validation_counts(self):
        self.assert_breaks(lambda r: r.pop("validation_counts"), "validation counts")


class DynamicText(unittest.TestCase):
    def test_titles(self):
        self.assertEqual(text.title_reliance(REPORT), "Four topics rely on their top 10 answerers more than chance predicts")
        self.assertEqual(text.title_answerers(REPORT), "Most topics gained answerers; Python fell 8%, C# stayed flat")
        self.assertEqual(
            text.title_fragility(REPORT), "Top answerers rarely leave, yet 25–43% of answers come from people who do"
        )
        self.assertEqual(
            text.title_validation(REPORT), "The 11 keyword topics agree with ChatGPT on 52–88% of sampled questions"
        )

    def test_answerers_title_follows_the_data(self):
        report = changed(lambda r: set_last_quarters(r, "csharp_dotnet", 100))
        self.assertEqual(text.title_answerers(report), "Most topics gained answerers; Python fell 8%, C# fell 74%")

    def test_reliance_note_states_the_post_hoc_rule(self):
        self.assertEqual(
            text.note_reliance(REPORT),
            "Blue = above the band in every quarter (rule set after seeing the data; "
            "with the planned ≥50% rule, 9 of 12 qualify)",
        )
        report = changed(lambda r: r["reliance_rule"].update(planned_min_flagged_share=0.9))
        self.assertIn("≥90% rule, 5 of 12 qualify", text.note_reliance(report))

    def test_validation_text(self):
        self.assertEqual(
            text.subtitle_validation(REPORT),
            "Precision against ChatGPT labels on n = 24–25 questions per topic (18 for other), unclear labels dropped",
        )
        self.assertEqual(
            text.note_validation(REPORT),
            "Human check (53 questions): accuracy 0.62, κ 0.65 vs keywords; agrees with ChatGPT on 62%",
        )

    def test_periods(self):
        self.assertIn("2020 Q1–2023 Q4", text.subtitle_sizes(REPORT))
        self.assertIn("2020 Q1–2023 Q4", text.subtitle_unanswered(REPORT))
        self.assertIn("2020 Q1–2023 Q3", text.subtitle_reliance(REPORT))
        self.assertIn("2020 Q1–2023 Q3", text.subtitle_answerers(REPORT))
        self.assertIn("12 train/validation snapshots, 2020 Q1–2022 Q4", text.subtitle_fragility(REPORT))

    def test_top10_legend_label(self):
        self.assertEqual(text.top10_range_label(REPORT), "top-10 answerers who left (0–7%)")


class AxisLimits(unittest.TestCase):
    """Limits come from the data, so a larger value never runs off the axis."""

    def test_bar_and_dot_charts(self):
        cases = [
            (plot_sizes, lambda r: row(r["per_topic"], "dsa").update(share=0.6), 0.6, "x"),
            (plot_unanswered, lambda r: row(r["per_topic"], "dsa").update(unanswered_rate=0.7), 0.7, "x"),
            (plot_fragility, lambda r: row(r["fragility"], "dsa").update(mean_answer_share_from_leavers=0.8), 0.8, "x"),
        ]
        for plot, change, value, _ in cases:
            with self.subTest(plot=plot.__name__):
                ax = plot(changed(change)).axes[0]
                self.assertGreater(ax.get_xlim()[1], value)

    def test_reliance_panels(self):
        def change(report):
            next(q for q in report["quarterly"] if q["topic"] == "web")["top10_share"] = 0.45

        for ax in plot_reliance(changed(change)).axes:
            self.assertGreater(ax.get_ylim()[1], 0.45)


class Rendering(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def test_every_figure_renders_identically_twice(self):
        for stem, plot, _ in FIGURES:
            first = save_figure(plot(REPORT), self.out / "a", stem)
            second = save_figure(plot(REPORT), self.out / "b", stem)
            for a, b in zip(first, second):
                with self.subTest(file=a.name):
                    self.assertGreater(a.stat().st_size, 0)
                    self.assertEqual(a.read_bytes(), b.read_bytes())
        self.assertEqual(len(list((self.out / "a").iterdir())), 12)

    def test_png_size_and_no_software_tag(self):
        png, _ = save_figure(plot_sizes(REPORT), self.out, "f")
        chunks = png_chunks(png.read_bytes())
        self.assertEqual(chunks[0][0], b"IHDR")
        width, height = struct.unpack(">II", chunks[0][1][:8])
        self.assertEqual((width, height), (round(SIZE[0] * DPI), round(SIZE[1] * DPI)))
        self.assertEqual((width, height), (2000, 1125))
        text_chunks = [body for kind, body in chunks if kind in (b"tEXt", b"iTXt", b"zTXt")]
        self.assertFalse(any(body.startswith(b"Software") for body in text_chunks))

    def test_svg_parses_and_has_no_date(self):
        _, svg = save_figure(plot_sizes(REPORT), self.out, "f")
        content = svg.read_text(encoding="utf-8")
        self.assertNotIn("<dc:date>", content)
        ET.fromstring(content)

    def test_readme_links_every_figure_with_its_title(self):
        readme = figures_readme(REPORT)
        for stem, _, title in FIGURES:
            self.assertIn(f"({stem}.png)", readme)
            self.assertIn(f"({stem}.svg)", readme)
            self.assertIn(title(REPORT), readme)
        self.assertNotIn("{", readme)
        self.assertIn("9 of 12 qualify", readme)

    def test_committed_readme_is_current(self):
        committed = (REPORTS / "figures" / "README.md").read_text(encoding="utf-8")
        self.assertEqual(committed, figures_readme(REPORT))


if __name__ == "__main__":
    unittest.main()
