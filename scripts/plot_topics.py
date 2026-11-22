"""Draw the Part 4 figures from the committed reports.

Run from the project root; it needs only reports/part4_topics.json and reports/part4_validation_chatgpt.json,
not data/:

    python scripts/plot_topics.py
    python scripts/plot_topics.py --out some/other/folder

Writes part4_*.png (2000x1125, for slides) and part4_*.svg, plus a README.md with a title and caption per
figure, to reports/figures/. The files hold no timestamps, so a rerun in the same environment gives identical
bytes. It stops with an error if a claim made in a figure title no longer matches the reports.
"""

import argparse
from pathlib import Path

from communitypulse.figures import FIGURES, check_takeaways, figures_readme, load_report, save_figure

parser = argparse.ArgumentParser()
parser.add_argument("--reports", type=Path, default=Path("reports"), help="folder holding the Part 4 JSON reports")
parser.add_argument("--out", type=Path, default=Path("reports/figures"), help="output folder (default: reports/figures)")
args = parser.parse_args()

report = load_report(args.reports)
check_takeaways(report)

for stem, plot, _ in FIGURES:
    for path in save_figure(plot(report), args.out, stem):
        print(path)

readme = args.out / "README.md"
readme.write_text(figures_readme(report), encoding="utf-8", newline="\n")
print(readme)
