# Data Contract

These are the tables Part 1 hands to Parts 2–5. If you need a column changed or added, ask the Part 1 owner so everyone stays on the same data.

All files are in `data/processed/` unless noted, and are not in Git. Get them from the shared data zip, as the README explains. Timestamps are integer seconds since the epoch, UTC.

## Rules that protect the results

1. **A feature for snapshot `t` may use only rows with `created_utc < snapshot_utc`.** Anything from `t` onward decides the label.
2. **Never use `score`, `num_comments` or `retrieved_utc` as features.** They reflect what happened after the record was created, and depend on when it was collected.
3. **Treat `is_removed_text` with care.** A moderator may have removed the text later than the snapshot.
4. **Fit on `train`, tune on `validation`, and report on `test` once.** Do not shuffle across splits.

## `contributor_labels.parquet`

One row per active contributor per snapshot. This is the table to predict on.

| Column | Meaning |
|---|---|
| `author` | Reddit username |
| `snapshot_date` | Prediction date, as `YYYY-MM-DD` |
| `snapshot_utc` | The same moment as a timestamp |
| `split` | `train`, `validation` or `test` |
| `n_observation_replies` | Comments replying to someone else in the 90 days before the snapshot |
| `is_inactive` | **The label.** True if the person made no comments or posts in the next 90 days |

The same person can appear at several snapshots: 52,154 rows cover 32,672 people.

| Split | Snapshots | Rows | Inactive |
|---|---|---:|---:|
| `train` | 2020-04-01 to 2022-04-01 | 29,347 | 44.3% |
| `validation` | 2022-07-01 to 2023-01-01 | 12,797 | 44.5% |
| `test` | 2023-04-01 to 2023-10-01 | 10,010 | 45.5% |

## `comments.parquet`

One row per comment by a contributor (1,507,632 rows).

| Column | Meaning |
|---|---|
| `id` | Comment id, without a prefix |
| `author`, `created_utc` | Who wrote it and when |
| `post_id` | The thread's post id, without a prefix |
| `parent_id` | `t1_<comment id>` or `t3_<post id>` |
| `body` | Comment text |
| `score`, `retrieved_utc`, `distinguished` | As in the source. See rule 2 |
| `is_removed_text` | The body is `[removed]` or `[deleted]` |
| `parent_kind` | `comment` or `post` |
| `parent_status` | `found`, `author_deleted`, `bot` or `outside_window` |
| `parent_author` | Author of the parent, set only when `parent_status` is `found` |
| `is_reply_to_other` | False only when the person replied to themselves |

## `posts.parquet`

One row per post by a contributor (188,805 rows).

Columns: `id`, `author`, `created_utc`, `title`, `selftext`, `link_flair_text`, `num_comments`, `score`, `distinguished`, `retrieved_utc`, `is_removed_text`.

## `reply_edges.parquet`

One row per reply from one contributor to a different, known contributor (1,347,672 rows). This is the reply graph for Part 3.

Columns: `comment_id`, `post_id`, `created_utc`, `responder`, `replied_to`, `parent_kind`.

Filter on `created_utc` before building a graph for a snapshot.

## `user_activity_monthly.parquet`

The temporal user-history table. One row per contributor per month with activity, so a missing month means zero activity (532,020 rows).

| Column | Meaning |
|---|---|
| `author`, `month` | Contributor and `YYYY-MM` |
| `n_comments`, `n_posts` | Comments and posts that month |
| `n_replies_to_others` | Comments that replied to someone else |
| `n_threads` | Distinct threads commented in |
| `n_replies_received` | Replies from other contributors |
| `n_partners` | Distinct people they exchanged replies with, in either direction |

Months do not line up with quarterly windows exactly, so use `comments` and `posts` directly when a feature must stop exactly at `snapshot_utc`. A month's row includes activity after a snapshot that falls inside that month.

## Files in `data/interim/`

| File | Use |
|---|---|
| `posts.parquet` | **Every** post in the window, including those by deleted authors (238,644 rows). Part 4 may want this, because a question still counts as a question after its author is deleted |
| `author_first_seen.parquet` | `author`, `first_seen_utc`: earliest activity across all history back to 2009. Use it to separate new from long-standing contributors |
| `comments.parquet` | Every comment in the window (1,674,889 rows). Not in the release zip, because it only exists after a rebuild from the raw data |

## Things to know by part

- **Part 2:** the classes are close to balanced, at about 44% inactive.
- **Part 3:** 144,141 contributor comments reply to a parent whose author is deleted, about 9.6%, so those edges cannot exist. The graph undercounts interactions by that much.
- **Part 4:** in 2020–2023 about 22–31% of posts have flair, depending on the year, and 76,322 of 238,644 posts (32%) have removed bodies. Titles are always present. Flair values are inconsistent (`question`, `Question`, `Question `), and `Solved` describes a status rather than a topic.
