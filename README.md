# CommunityPulse

Predicting contributor inactivity and analyzing topic participation in programming subreddits. Group project for **ASU CSE 575, Fall 2026**, on r/learnprogramming, 2020–2023.

**Central question:** do individual activity and interaction features together predict who goes inactive better than individual activity alone?

**Answer:** no, not on this subreddit and window. Reply-network features carry real signal on their own, but they add nothing on top of individual activity, because a contributor's position in the reply graph largely restates how much they comment. Details are in [Results](#results).

## Team and contributions

| Part | Scope | Contributor |
|---|---|---|
| 1. Data pipeline | Download, cleaning, reply linking, bot and deleted-author removal, activity labels, reproducibility checks | Basil Thomas ([@BasilTh](https://github.com/BasilTh)) |
| 2. Baseline model and evaluation | Individual activity features, baseline models, shared evaluation code, ablations, error analysis, Part 2 figures | [@rithikg1](https://github.com/rithikg1) |
| 3. Reply network and interaction features | Reply graph, network and interaction features, combined model, comparison with the baseline, Part 3 figures | Akshit Jain |
| 4. Topic analysis | Keyword topics, validation of the topic labels, participation and concentration by topic, Part 4 figures | [@Soham-1827](https://github.com/Soham-1827) |
| 5. Dashboard | Interactive Streamlit dashboard of all results | [@mpalliam](https://github.com/mpalliam) |

The commit history shows each person's work under their own name.

## Results

All numbers come from the committed reports in [`reports/`](reports). The data is split by time into train, validation and test. Models were tuned on validation only, and the test split was scored once at the end.

### Part 2: individual activity baseline

Full report: [reports/part2_baseline.md](reports/part2_baseline.md)

| Model (test) | PR-AUC | ROC-AUC | F1 |
|---|---|---|---|
| Logistic regression | 0.786 | 0.815 | 0.717 |
| Gradient boosting | 0.793 | 0.823 | 0.729 |

For reference, predicting that everyone goes inactive scores PR-AUC 0.445. Recency and activity frequency are the most useful feature groups.

### Part 3: does the reply network help?

Full report: [reports/part3_combined.md](reports/part3_combined.md)

| Feature set (boosting, test) | PR-AUC |
|---|---|
| Individual activity only | 0.793 |
| Network only | 0.722 |
| Individual + network | 0.793 |

The gain from adding network features is +0.0002 on validation, with a 95% interval of −0.0011 to +0.0013, and the test split agrees. **The hypothesis is not supported.**

![Individual vs network features](reports/figures/part3_individual_vs_network.png)

### Part 4: topics

Full report: [reports/part4_topics.md](reports/part4_topics.md)

- Each of 221,796 questions gets one of 11 keyword topics, or `other`.
- The topic labels were checked against a 300-question sample. That sample was labelled by ChatGPT, and a team member labelled 53 of the questions by hand as a check. Agreement with the human labels: weighted accuracy 0.617, Cohen's kappa 0.648.
- **Databases, Java, C#/.NET and C/systems** rely on a small group of answerers in every quarter, well beyond what a random draw of answers would give. General career and learning questions are the most spread out.

![Reliance on top answerers by topic](reports/figures/part4_reliance.png)

Every figure, for all parts, is in [`reports/figures/`](reports/figures) as PNG and SVG. The Part 4 figures are described in [reports/figures/README.md](reports/figures/README.md).

### Part 5: dashboard

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

It needs no data download, because it reads only the committed summary files in `reports/`. See [dashboard/README.md](dashboard/README.md) for details and screenshots.

## Repository layout

| Folder | Contents |
|---|---|
| `src/communitypulse/` | The Python package: ingest, cleaning, labels, features, network, topics, evaluation, figures |
| `scripts/` | Entry points for each part, listed in [Reproduce the results](#reproduce-the-results) |
| `configs/` | Pipeline and topic settings |
| `tests/` | Unit tests, which run without the Reddit data |
| `reports/` | Generated results (Markdown and JSON) and figures |
| `dashboard/` | Part 5 Streamlit app |
| `docs/` | [Data contract](docs/data_contract.md), [design decisions](docs/decisions.md) and the [topic labelling prompt](docs/part4_labelling_prompt.md) |

## Setup

You need Git, Python 3.11 or newer and about 1.5 GB of free disk space.

```bash
git clone https://github.com/BasilTh/CSE575-CommunityPulse.git
cd CSE575-CommunityPulse
```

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

## Get the data

The cleaned tables are too large for Git, and they hold Reddit usernames and comment text, so they aren't published here. They're shared privately with the course staff on Google Drive. Access is restricted, so sign in with the account the file was shared with, or request access from the link.

1. Download [`communitypulse_tables_v1.zip`](https://drive.google.com/file/d/1EBZpWwbodusw2H0rd24WSYPZY2hGHDma/view?usp=drive_link) (about 400 MB) and move it into the project folder.
2. With the environment active, unzip it and check it:
   ```bash
   python -m zipfile -e communitypulse_tables_v1.zip .
   python -m communitypulse.pipeline --check
   ```
3. When every line says `OK` and the last line says `All 7 files match the team's report.`, the data is ready and you can delete the zip.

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

## Reproduce the results

Run these from the project folder with the data in place.

**Part 2: baseline**

```bash
python scripts/build_features.py
python scripts/train_baseline.py
python scripts/plot_baseline.py
python scripts/plot_eda.py
```

**Part 3: reply network** (about 15 seconds for the features)

```bash
python scripts/build_network_features.py
python scripts/train_combined.py
python scripts/make_part3_figures.py
```

The test split has already been scored once with the final models. `train_baseline.py` and `train_combined.py` use train and validation only, unless you add `--test`.

**Part 4: topics** (the first step takes about two minutes)

```bash
python scripts/build_topics.py            # topic per post, plus the validation sample
python scripts/analyze_topics.py          # participation, concentration and reliance by topic
python scripts/build_topic_features.py    # topic features per contributor and snapshot
python scripts/plot_topics.py             # figures
```

The keyword patterns in `configs/topics.toml` are frozen. They were tuned once on a separate dev sample (`build_topics.py --dev`), never on the validation sample. To score a labelled validation sample:

```bash
python scripts/validate_topics.py --labels data/topics/validation_labels_chatgpt.csv --annotator "ChatGPT (GPT astra 6.2, labelled 2026-11-21)" --name chatgpt
python scripts/validate_topics.py --labels data/topics/validation_labels_human_v2.csv --annotator human --name human --compare data/topics/validation_labels_chatgpt.csv --compare-annotator ChatGPT
```

The prompt used for the ChatGPT labels is in [docs/part4_labelling_prompt.md](docs/part4_labelling_prompt.md). The committed label files hold only post IDs and labels, never Reddit text.

### Rebuild the tables from the raw data

This is optional, and only needed without the shared zip. It needs about 2 GB of free disk space and about 4 GB of free memory.

1. Using a torrent client such as [qBittorrent](https://www.qbittorrent.org/download), add this magnet link:
   ```
   magnet:?xt=urn:btih:56aa49f9653ba545f48df2e33679f014d2829c10&tr=https%3A%2F%2Facademictorrents.com%2Fannounce.php&tr=udp%3A%2F%2Ftracker.opentrackr.org%3A1337%2Fannounce
   ```
2. **The full torrent is 2.4 TiB, so click Select None first.** Then filter for `learnprogramming` and tick only its two files, about 854 MiB in total.
3. Move them, still compressed, to `data/raw/learnprogramming_comments.zst` and `data/raw/learnprogramming_submissions.zst`.
4. Build and verify:
   ```bash
   python -m communitypulse.pipeline
   python scripts/verify_pipeline_outputs.py
   git status --short reports
   ```

No output from the last command means your tables match the team's exactly, because `reports/pipeline_report.json` records row counts and content hashes. The pipeline also checks the SHA-256 hashes of the two raw files.

## Acknowledgements

Developed with assistance from Claude Code.
