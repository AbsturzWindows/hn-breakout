# Data card

**What:** every new Hacker News story, its points and comments in its first 35 minutes, and its
score 24 hours after posting. Collected live by the poller since 13.10.2026; nothing is bought or
scraped, the source is the public [Hacker News API](https://github.com/HackerNews/API) (no key).

**Where:** `gs://hn-breakout-data-15244/v1/<table>/date=YYYY-MM-DD/HHMMSS.parquet` (UTC), read and
written only through `src/hn_breakout/storage.py`. Locally `./data/` with the same layout.

| Table | Written by | One row per | Main columns |
|---|---|---|---|
| `snapshots` | poller, every 5 min | story and poll, while the story is under 35 min old | `story_id`, `time` (posted, unix s), `age_s`, `score`, `descendants` (comments), `title`, `url`, `by`, `karma`, `user_created` |
| `frontpage` | poller | rank on the front page per poll | `polled_at`, `rank`, `story_id` |
| `labels` | poller | story, once it is 24-26 h old | `story_id`, `final_score`, `dead`, `labeled_at` |
| `runs` | poller | poll | counts, failed requests, errors |
| `features` | nightly build, rebuilds the last 3 days | labelled story | the model inputs (`train.FULL`), `hit`, `complete`, `late_first_seen`, `code_version` |
| `predictions` | inference, every 5 min, one file per day | scored story | its features, `score`, `alert`, `threshold`, `model_version`, `predicted_at` |
| `history` | backfill (once) | story 15.07.-12.10. from Algolia | not used: measured as biased (decisions.md, 2026-11-22) |

**Label:** `hit = 1` if `final_score >= 100`. About 3 % of stories are hits (validation week
09.-15.12.: 263 of 7,843).

**Known gaps and limits**

- Two poller runs failed (21.10. and 28.11., a timed-out request for new stories); the next run
  was complete. Stories with a missing checkpoint (`complete = 0`) or first seen after 12 minutes
  (`late_first_seen = 1`) are excluded from training and inference.
- A day is complete after its second nightly build (labels arrive 24 h late); the retrain stops if
  a day of its validation week has no features.
- `domain_hit_rate` is computed "as of" each story; live it lacks the newest 1-2 days of labels.
- Usernames and karma are public HN data; they are stored but not shown in the UI.
