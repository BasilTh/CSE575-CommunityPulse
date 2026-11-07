# Decisions

The choices the proposal left open, and the evidence behind them. All settings live in `configs/pipeline.toml`. Raise a concern before Part 2 modeling starts, because changing these changes everyone's data.

## Data source: per-subreddit Pushshift archive

We use the top-40k subreddits torrent, which holds one file per subreddit through December 2023. The Arctic Shift API was tested first, but one month of comments had not finished after 18 minutes, with repeated timeouts. Monthly whole-Reddit dumps are 60–80 GB each. Teammates get the finished tables as a shared zip, so only rebuilds need the torrent.

## Subreddit: r/learnprogramming

The proposal asks for one programming subreddit with enough history. This one has 3.8 million comments and 564 thousand posts, and its question-and-answer format suits the question of who answers others. r/AskProgramming was the alternative, at about one seventh of the size.

## Window: 2020-01-01 to 2023-12-31

These are the most recent four years available, with 1.67 million comments and 239 thousand posts. Activity before 2020 is kept only to determine when each person was first seen.

## Definitions

- **Active at snapshot `t`:** at least 5 comments replying to someone else in the 90 days before `t`. Replies are what the proposal cares about, since the concern is losing the people who answer.
- **Inactive:** no comments or posts at all in the 90 days from `t`. Asking a question counts as still being around.

An approximate sweep over 12 snapshots, before the reply filter was applied, gave these results (contributors per snapshot, then inactive rate):

| Replies needed | 30 days | 60 days | 90 days | 180 days |
|---|---|---|---|---|
| 1 (23,205) | 83.6% | 77.3% | 73.2% | 66.1% |
| 3 (6,740) | 68.2% | 59.4% | 54.4% | 46.7% |
| **5 (3,583)** | 58.5% | 49.4% | **44.5%** | 37.6% |
| 10 (1,448) | 44.3% | 35.9% | 32.1% | 26.6% |

A threshold of 1 mostly captures people who commented once and left, so predicting churn would be trivial. A threshold of 10 leaves too few people. Windows of 180 days would overlap the quarterly snapshots.

## Snapshots and splits

Snapshots fall on the first day of each quarter, from 2020-04-01 to 2023-10-01, so 15 in total. The 90-day windows do not overlap the next snapshot, and config validation refuses settings where an inactivity window would cross into the next split. The latest period is held out for testing, as the proposal requires.

## Bots

The list is 19 accounts, reviewed by hand from two scans: names resembling bots, and comments identifying themselves as automated. Removing by name or by volume would be wrong:

- Three accounts with bot-like names write normal human replies, so they stay.
- The most active account has 27,787 comments in the window, but these appear to be human replies, so it stays. Some of that person's text is repeated, which is common for an active helper.

Low-volume bots that did not sign their comments may remain. Their effect is small, since a bot would need 5 replies in 90 days to enter the labels.

## Deleted authors

Replies are linked first and deleted authors are removed afterwards. That preserves the difference between a parent with a deleted author and a parent outside the window.

## Known limitations

- **Deleted accounts look inactive.** We cannot tell someone who left from someone who deleted their account.
- **June 2023 protests.** Comments dipped to 24,018 that month, from about 30–35 thousand. The snapshot whose inactivity window covers it shows 46.4% inactive, against 43.9% and 45.4% for its neighbours, so we kept it. Any effect looks small.
- **One subreddit.** Someone who stops posting here may still be active elsewhere on Reddit. "Inactive" means inactive in this community.
- **Moderation.** Removed text and deleted authors are not missing at random. Results describe the records that survived.
- **Data license.** The torrent page lists no license. Part 5 should cite it in the third-party statement. The data stays out of Git because it holds Reddit usernames and comment text. It is shared privately with the course staff, and the repository holds only aggregates.
