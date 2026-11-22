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

## Part 4 tables

These are built by the Part 4 scripts (see the README), not by the pipeline, and are not in the release zip. None of them has an author or text column except `topic_features`, which is keyed by author like `contributor_labels`.

### `data/topics/post_topics.parquet`

One row per post in `interim/posts.parquet` (238,644 rows).

| Column | Meaning |
|---|---|
| `post_id`, `created_utc` | As in the posts table |
| `is_question` | Not by a bot, not distinguished by a moderator, and not flaired resource or tutorial |
| `post_type` | Normalized flair: `question`, `advice`, `debugging`, `code_review`, `topic`, `resource`, `tutorial`, `solved`, `discussion`, `other_flair` or `none`. Never a feature: `solved` is set after answers arrive |
| `body_removed` | The body is `[removed]` or `[deleted]` |
| `primary_topic` | The highest-scoring topic, or `other` when nothing matched |
| `matched_topics` | Every topic with a match, `\|`-joined in config order; `""` if none |
| `n_matched_topics` | How many topics matched |
| `score_<topic>` | 2 × matches in title and flair + min(matches in body, 5), one column per topic |

### `data/topics/topic_quarterly.parquet`

One row per snapshot and topic, including `other` (15 × 12 = 180 rows). Each row covers the window `[t − 90 days, t)`: questions by the post's time, answers and comments by their own time.

| Column | Meaning |
|---|---|
| `snapshot_date`, `snapshot_utc`, `split`, `topic` | Keys |
| `n_questions`, `n_unanswered`, `unanswered_rate` | Questions asked in the window, and those that never got a direct answer |
| `n_direct_answers`, `n_answerers` | Top-level comments on questions by someone other than the asker, and the people who wrote them |
| `n_thread_contributors` | Everyone who commented in the topic's question threads, except the asker |
| `top10_share`, `top1pct_share`, `n_for_half`, `gini`, `hhi` | How concentrated direct answers are among answerers |
| `null_top10_mean`, `null_top10_p95`, `flagged` | The null model for "relies on few people", and whether `top10_share` is above its 95th percentile |
| `top10_inactive_rate`, `labelled_answerer_inactive_rate`, `answer_share_from_leavers` | Fragility. **These use the inactivity window, so never use them as features.** NaN on test snapshots |

### `data/features/topic_features.parquet`

Same rows and order as `contributor_labels` (52,154), with keys `author`, `snapshot_date`, `snapshot_utc`, `split` and no label. Merge on `author` and `snapshot_utc` with `validate="one_to_one"`. Every column uses only replies with `created_utc < snapshot_utc`.

| Column | Meaning |
|---|---|
| `topic_replies_<topic>` | Replies to someone else in the 90-day window, in threads with that primary topic. One column per topic plus `other` and `unknown`. `unknown` means the thread's post isn't in `interim/posts.parquet`, such as December 2019 threads. The columns sum to `n_observation_replies` |
| `topic_n_topics` | Topics, other than `other` and `unknown`, with at least one reply |
| `topic_entropy` | Natural-log entropy of replies over the known topics, `other` included. 0 with no replies |
| `topic_top_share` | Share of known-topic replies that went to the person's most-replied topic. 0 with no replies |
| `topic_log_peers` | Reply-weighted mean of log(1 + distinct repliers in that topic in the same window, across everyone). Low means a niche helper |

**Leakage note.** A post's topic comes from its title, flair and body, and never from `score`, `num_comments`, `retrieved_utc` or `post_type`. The title and body were written when the post was made, but flair can be set or changed later by the asker or a moderator, so the topic is not strictly built from text that existed at posting time. A body removed after the snapshot makes the post title-only, so its topic may differ from what someone saw at the time (rule 3). Threads of non-question posts, such as tutorial-flaired posts, still count toward `topic_features` through the thread's topic; the `Tutorial` flair itself matches the career_learning pattern.

## Things to know by part

- **Part 2:** the classes are close to balanced, at about 44% inactive.
- **Part 3:** 144,141 contributor comments reply to a parent whose author is deleted, about 9.6%, so those edges cannot exist. The graph undercounts interactions by that much.
- **Part 4:** in 2020–2023 about 22–31% of posts have flair, depending on the year, and 76,322 of 238,644 posts (32%) have removed bodies. Titles are always present. Flair values are inconsistent (`question`, `Question`, `Question `), and `Solved` describes a status rather than a topic.
