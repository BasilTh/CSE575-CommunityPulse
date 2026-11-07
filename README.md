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
3. When you see `Tables match the team's report.`, you're ready and can delete the zip.

Use that unzip command rather than double-clicking the file, because file managers often add an extra folder, which puts the tables in the wrong place.

## Use the tables

```python
import pandas as pd

labels = pd.read_parquet("data/processed/contributor_labels.parquet")
comments = pd.read_parquet("data/processed/comments.parquet")
```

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
