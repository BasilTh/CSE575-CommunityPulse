# CommunityPulse

Predicting contributor inactivity and analyzing topic participation in programming subreddits. Group project for ASU CSE 575. The plan is in [docs/project_proposal.pdf](docs/project_proposal.pdf).

**Central question:** do individual activity and interaction features together predict who goes inactive better than individual activity alone?

**Status:** Part 1 has produced the shared tables for r/learnprogramming, 2020–2023. Parts 2–5 can start from them.

## Read these first

- [docs/data_contract.md](docs/data_contract.md): every table and column, and the rules that prevent data leakage.
- [docs/decisions.md](docs/decisions.md): how "active" and "inactive" are defined, and why.

## Setup on your PC

You need Git, Python 3.11 or newer and about 1.5 GB of free disk space.

### 1. Get the code

```bash
git clone https://github.com/BasilTh/CSE575-CommunityPulse.git
cd CSE575-CommunityPulse
```

### 2. Create the environment

On Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Run `python -m unittest discover -s tests` to confirm the install. These tests don't need the Reddit data.

If `pip` says it can't find `pandas==3.1.1`, your Python is older than 3.11. Check with `python --version`.

### 3. Get the data

The tables are too large for Git, so they're shared as a zip.

1. Download `communitypulse_tables_v1.zip` from the team's shared data link and move it into the project folder.
2. With the environment active, unzip it and check it:
   ```bash
   python -m zipfile -e communitypulse_tables_v1.zip .
   python -m communitypulse.pipeline --check
   ```
3. Compare the printed table with the one below. When every line says `OK` and the last line says `All 7 files match the team's report.`, you're ready and can delete the zip.

Use that unzip command rather than double-clicking the file, because file managers often add an extra folder, which puts the tables in the wrong place.

| File in `data/` | Expected rows | What it's for |
|---|---:|---|
| `processed/comments.parquet` | 1,507,632 | Cleaned comments, each linked to who it replied to |
| `processed/posts.parquet` | 188,805 | Cleaned posts |
| `processed/reply_edges.parquet` | 1,347,672 | Who replied to whom, the graph for Part 3 |
| `processed/user_activity_monthly.parquet` | 532,020 | Each contributor's activity by month |
| `processed/contributor_labels.parquet` | 52,154 | Who went inactive, the target for Parts 2 and 3 |
| `interim/posts.parquet` | 238,644 | Every post, including those by deleted authors, for Part 4 |
| `interim/author_first_seen.parquet` | 492,357 | When each person first appeared, back to 2009 |

`OK` means more than a matching row count: the check also compares a hash of every value, so a file with the right size but changed data still fails.

- **`MISSING`:** run the unzip command again from the project folder.
- **`DIFFERENT`:** download the zip again and repeat, or run `git pull` in case the report changed. If it persists, tell the Part 1 owner.

## Use the tables

```python
import pandas as pd

labels = pd.read_parquet("data/processed/contributor_labels.parquet")
comments = pd.read_parquet("data/processed/comments.parquet")
```

## Part 2 baseline

Build the individual activity features, then train the baseline and run the ablations and error analysis:

```
python scripts/build_features.py
python scripts/train_baseline.py
```

The first writes `data/features/individual_features.parquet`, one row per row of `contributor_labels.parquet`. The second writes [reports/part2_baseline.md](reports/part2_baseline.md). It uses train and validation only; add `--test` to score the test split once, at the end. Part 3 can compare against the same numbers with `communitypulse.evaluation`.

## Part 3 reply network

Part 3 adds `networkx`, so run `pip install -e .` again after pulling. Then build the interaction and
network features and train the combined model against the Part 2 baseline:

```
python scripts/build_network_features.py
python scripts/train_combined.py
```

The first writes `data/features/network_features.parquet`, one row per row of
`contributor_labels.parquet`, and takes about 15 seconds. The second writes
[reports/part3_combined.md](reports/part3_combined.md), which compares individual features, network
features and both together using the same models and the same `communitypulse.evaluation` code as
Part 2. It uses train and validation only; `--test` scores the test split once, at the end.

**The test split has now been scored**, with the final models and no tuning afterwards, so
`--test` should not be run again.

**What it found:** the network features carry real signal on their own, at PR-AUC 0.702 against 0.445
for predicting everyone inactive, but they add nothing on top of individual activity: combined 0.783
against 0.783, a gain of +0.0002 with a 95% interval of −0.0011 to +0.0013. **The project's central
assumption is not supported on this subreddit and window.** Test agrees: 0.793 against 0.793, with a
95% interval of −0.0010 to +0.0014, so this is not an artefact of choosing on validation. The report
shows why: graph position is largely a restatement of how much someone commented. Part 5 should
report this as the answer to the research question rather than as a missing result.

### Figures

```
python scripts/make_part3_figures.py
```

Writes PNG and SVG into `reports/figures/`, reading `reports/part3_combined.json` rather than
recomputing anything, so a figure cannot drift from the report:

| Figure | Shows |
|---|---|
| `part3_individual_vs_network` | PR-AUC for individual, network and both, on validation and test, with the gain and its 95% interval |
| `part3_redundancy` | Each network feature against the individual feature it most resembles, and against the label |

It reuses the Part 4 style and `save_figure` from `communitypulse.figures`, so the two sets match in
the report and a rerun gives identical bytes. Note `reports/figures/README.md` is written by
`scripts/plot_topics.py` and lists the Part 4 figures only; the Part 3 figures are indexed here
instead, so that file can stay generated.

## Part 4 topics

Each post gets one topic from keyword patterns in its title, flair and body. The 11 topics and their patterns are in `configs/topics.toml`, and the design is in [docs/part4_plan.md](docs/part4_plan.md). Run these from the project folder, in this order:

```bash
python scripts/build_topics.py            # topic per post, plus the blind validation sample
python scripts/analyze_topics.py          # participation, concentration and reliance by topic
python scripts/build_topic_features.py    # topic features per contributor and snapshot
```

The first takes about two minutes. They write `data/topics/post_topics.parquet`, `data/topics/topic_quarterly.parquet`, `data/topics/validation_sample.csv` and `data/features/topic_features.parquet`, which stay out of Git, and the reports [reports/part4_topics.md](reports/part4_topics.md) and `.json`. The tables are described in [docs/data_contract.md](docs/data_contract.md).

`python scripts/plot_topics.py` writes the figures to `reports/figures/` (see its [README](reports/figures/README.md)) and needs only the committed `reports/part4_topics.json` and `reports/part4_validation_chatgpt.json`.

The patterns are frozen. They were tuned once on a separate dev sample (`build_topics.py --dev`), and the changes are listed in the report. Don't tune them against the validation sample, because that would overstate precision. `build_topics.py` keeps an existing validation sample. `--resample` draws a new one, and the old labels then no longer match.

### Labelling the validation sample

`data/topics/validation_sample.csv` holds 300 questions, 25 per predicted topic, shuffled. It shows the title, flair and the start of the body, but not the predicted topic. It contains Reddit text, so never commit it. Fill in `human_topic` for each row with one of the topic names, `other` or `unclear`. `notes` is optional. Case and spaces don't matter, and blank rows are skipped.

- Pick the subject the asker needs help with.
- Frameworks go to their domain: Django and Flask to `web`, pandas to `data_ml`, Unity to `mobile_game`.
- Study and career questions that don't depend on a language go to `career_learning`.
- Use `unclear` if the title and excerpt can't decide.
- Use `other` if no topic fits.

The sample was labelled by ChatGPT, using the prompt in [docs/part4_labelling_prompt.md](docs/part4_labelling_prompt.md), and a person labels 60 of the same questions blind as a check. Score each run under its own name, so the runs don't overwrite each other:

```bash
python scripts/validate_topics.py --labels data/topics/validation_labels_chatgpt.csv --annotator "ChatGPT (GPT astra 6.2, labelled 2026-11-21)" --name chatgpt
python scripts/validate_topics.py --labels data/topics/validation_labels_human_v2.csv --annotator human --name human --compare data/topics/validation_labels_chatgpt.csv --compare-annotator ChatGPT
```

A labels file needs `post_id` and `human_topic`. Other columns, in any order, are ignored, and a file saved from Excel as "CSV UTF-8" works. When the annotator isn't `human`, the report says it measures agreement with that annotator, not validation by hand. `--compare` adds a section on agreement between the two annotators on the questions both labelled: raw agreement, Cohen's kappa, a confusion table, and each annotator's accuracy against the keyword topics on those same questions. The sample holds Reddit post text, so check that the team is fine with sending it to an outside service before using one.

Each run writes `reports/part4_validation_<name>.md`, `.json` and `reports/part4_validation_labels_<name>.csv`, which holds only `post_id`, `label` and `annotator`. Commit those files, then rerun `python scripts/analyze_topics.py` so `reports/part4_topics.md` quotes the latest agreement numbers.

## Working together

1. Run `git pull` on `main`, then create a branch named for your part: `git switch -c part-2-baseline`.
2. Commit your work and push it: `git push -u origin part-2-baseline`.
3. Open a pull request into `main`.

- **Never commit data.** `data/` and zip files are ignored for this reason.
- **Keep the data out of Git.** The tables hold Reddit usernames and comment text.
- **New packages:** add them to `dependencies` in `pyproject.toml` with an exact version, then run `pip install -e .`.
- **Settings:** changing `configs/pipeline.toml` changes everyone's data, so agree with the team first. Whoever changes it rebuilds the tables and publishes a new release. `--check` then fails for everyone until they download the new zip.

## Rebuild from the raw data

Most people never need this. It's for changing pipeline settings and for the final reproducibility run. It needs about 2 GB of free disk space and about 4 GB of free memory, so close heavy apps on an 8 GB PC.

1. Install a torrent client such as [qBittorrent](https://www.qbittorrent.org/download), then add this magnet link using **File → Add Torrent Link**:
   ```
   magnet:?xt=urn:btih:56aa49f9653ba545f48df2e33679f014d2829c10&tr=https%3A%2F%2Facademictorrents.com%2Fannounce.php&tr=udp%3A%2F%2Ftracker.opentrackr.org%3A1337%2Fannounce
   ```
2. Wait for the file list. **The full torrent is 2.4 TiB, so click Select None first.**
3. Filter for `learnprogramming` and tick only the two files. The selected size should be about 854 MiB.
4. When the download finishes, create a `data/raw` folder in the project and move the two files into it, compressed:
   ```
   data/raw/learnprogramming_comments.zst
   data/raw/learnprogramming_submissions.zst
   ```
5. Build and verify the tables, which takes a few minutes:
   ```bash
   python -m communitypulse.pipeline
   python scripts/verify_pipeline_outputs.py
   git status --short reports
   ```

If the torrent stalls, try a home connection, or copy the two files from a teammate. The pipeline checks their SHA-256 hashes, so a good copy is as valid as a download.

No output from the last command means your tables match the team's exactly. `reports/pipeline_report.json` records row counts and content hashes, so if it shows as modified, your data or code differs.

To reuse `data/interim` after a settings change, run `python -m communitypulse.pipeline --skip-ingest`. To package new tables for a release, run `python scripts/build_data_release.py v2`.

## Team plan

| Part | Scope |
|---|---|
| 1. Data pipeline | Download, cleaning, reply linking, bot and deleted-author removal, activity labels, final reproducibility run |
| 2. Baseline model and evaluation | Individual features, baseline, shared evaluation script, ablations, error analysis |
| 3. Reply network and interaction features | Reply graph, network and interaction features, combined model, baseline comparison |
| 4. Topic analysis | Topic categories from keywords and flair, hand validation, contributors per topic, topics that rely on few people |
| 5. Dashboard and delivery | Dashboard, slide and report templates, figures, final documents, third-party code statement |

**Class deadlines:** presentations run Nov 23–Dec 2. The final report is due **Dec 7, with no late submissions**.
