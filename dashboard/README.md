# Part 5: dashboard

An interactive view of the team's results: aggregate activity (Part 1), the inactivity models (Parts 2 and 3) and topic participation (Part 4). It reads only the summary files in `reports/`, which hold counts and scores, never usernames or Reddit text.

## Run it

From the project folder, with the project's environment active:

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

It opens at http://localhost:8501. No data download is needed: every file it reads is committed.

## Tabs

| Tab | Shows | Reads | Owner of the results |
|---|---|---|---|
| Overview | Key numbers, definitions, the time split, and the proposal's promises with their status | all files | everyone |
| Data and activity | Monthly posts, comments and contributors; the cleaning funnel; inactivity rate per snapshot | `activity_monthly.json`, `pipeline_report.json` | Basil |
| Model results | Models against simple rules; the reply-network comparison; ablations; error analysis by tenure and recency; calibration | `part2_baseline.json`, `part3_combined.json` | Rithik, Akshit |
| Topics | Topic sizes; reliance on the top 10 answerers against a random draw; answerers over time; unanswered rate; who leaves; label accuracy | `part4_topics.json` | Soham |

The sidebar filters snapshots, months and topics, and shows each part's status.

## Files it reads

- `reports/pipeline_report.json`: Part 1.
- `reports/activity_monthly.json`: monthly totals, written by `python dashboard/build_activity_summary.py`. That script needs the data tables in `data/` (see the main README). It checks its totals against `pipeline_report.json` and stops if they differ.
- `reports/part2_baseline.json`: Part 2 (merged in PR #1).
- `reports/part3_combined.json`: Part 3 (merged in PR #4). The Model results tab shows the individual / network-only / combined comparison, the gain with its 95% interval, why the gain is zero (redundancy), network-group ablations and gains by group of helpers. If the file is missing, the tab says Part 3 is in progress.
- `reports/part4_topics.json`: Part 4.

A missing file shows a short "in progress" note naming its owner instead of an error.

## Tests

```bash
python -m unittest dashboard/test_app.py
```

Runs the whole app headless four times: with every file, with Part 2's file missing, with Part 3's file present, and with it missing. Each run fails on any exception.

## Screenshots

`dashboard/screenshots/` holds one 1600×900 image per tab, for the slides.
