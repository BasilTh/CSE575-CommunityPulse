# CommunityPulse

Predicting contributor inactivity and analyzing topic participation in programming subreddits. Group project for ASU CSE 575. The plan is in [docs/project_proposal.pdf](docs/project_proposal.pdf).

**Central question:** do individual activity and interaction features together predict who goes inactive better than individual activity alone?

**Status:** Part 1 has produced the shared tables for r/learnprogramming, 2020–2023. Parts 2–5 can start from them.

## Read these first

- [docs/data_contract.md](docs/data_contract.md): every table and column, and the rules that prevent data leakage.
- [docs/decisions.md](docs/decisions.md): how "active" and "inactive" are defined, and why.

## Setup on your PC

You need Git, Python 3.11 or newer, about 2 GB of free disk space and about 4 GB of free memory. On an 8 GB PC, close heavy apps during the full run.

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

The Reddit data is about 900 MB and is not in Git. Download it with a torrent client such as [qBittorrent](https://www.qbittorrent.org/download):

1. Add this magnet link, using **File → Add Torrent Link** in qBittorrent:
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

If the torrent stalls, try a home connection, or copy the two files from a teammate. The pipeline checks their SHA-256 hashes, so a good copy is as valid as a download.

### 4. Build the tables

Run this from the project folder with the environment active. It takes 1–2 minutes:

```bash
python -m communitypulse.pipeline
```

Then confirm you have the same data as everyone else:

```bash
git status --short reports
```

No output means your tables match the team's exactly. `reports/pipeline_report.json` records row counts and content hashes, so if it shows as modified, your data or code differs.

## Use the tables

```python
import pandas as pd

labels = pd.read_parquet("data/processed/contributor_labels.parquet")
comments = pd.read_parquet("data/processed/comments.parquet")
```

## Other commands

```bash
python -m communitypulse.pipeline --skip-ingest   # rebuild after a settings change, reusing data/interim
python scripts/verify_pipeline_outputs.py         # recompute the results separately from the raw files
```

## Working together

1. Run `git pull` on `main`, then create a branch named for your part: `git switch -c part-2-baseline`.
2. Commit your work and push it: `git push -u origin part-2-baseline`.
3. Open a pull request into `main`.

- **Never commit data.** `data/` is ignored for this reason.
- **New packages:** add them to `dependencies` in `pyproject.toml` with an exact version, then run `pip install -e .`.
- **Settings:** changing `configs/pipeline.toml` changes everyone's data, so agree with the team first. After pulling a change to it, rerun the pipeline.

## Project layout

```
configs/pipeline.toml     every setting: window, bot list, label definitions, splits
data/                     not in Git
  raw/                    the downloaded .zst files
  interim/                every record in the window, typed and uncleaned
  processed/              the shared tables described in the data contract
docs/                     proposal, data contract, decisions
reports/                  the pipeline report
scripts/                  standalone checks
src/communitypulse/       pipeline code
  ingest.py               .zst to typed Parquet
  clean.py                duplicates, deleted authors, bots
  link_replies.py         who replied to whom
  activity.py             monthly user history
  labels.py               active contributors and inactivity labels
  pipeline.py             runs the stages
tests/                    unit and end-to-end tests
```

## Naming conventions

- **Files and folders:** lowercase `snake_case`. Conventional names such as `README.md` and `pyproject.toml` are the exception.
- **Branches:** `part-<number>-<topic>`.
- **Tests:** `tests/test_<topic>.py`.
- **Tables:** `<what_one_row_is>.parquet`, such as `reply_edges.parquet`.
- **Columns:** `snake_case`, with `n_` for counts, `is_` for true/false values and `_utc` for timestamps.
- **New work:** put code in `src/communitypulse/`, settings in `configs/`, and generated results in `reports/`.

## Team plan

| Part | Scope | Busiest |
|---|---|---|
| 1. Data pipeline | Download, cleaning, reply linking, bot and deleted-author removal, activity labels, final reproducibility run | Nov 6–11, around Dec 4 |
| 2. Baseline model and evaluation | Individual features, baseline, shared evaluation script, ablations, error analysis | Nov 9–15, Nov 24–29 |
| 3. Reply network and interaction features | Reply graph, network and interaction features, combined model, baseline comparison | Nov 11–18, Nov 24–29 |
| 4. Topic analysis | Topic categories from keywords and flair, hand validation, contributors per topic, topics that rely on few people | Nov 11–19, Nov 24–29 |
| 5. Dashboard and delivery | Dashboard, slide and report templates, figures, final documents, third-party code statement | Nov 19–Dec 6 |

**Class deadlines:** presentations run Nov 23–Dec 2. The final report is due **Dec 7, with no late submissions**.
