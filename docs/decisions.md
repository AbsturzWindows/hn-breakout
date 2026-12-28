# Decisions

Decisions fixed before training, so they are visibly not tuned on results.

## 2026-10-14: Hit threshold stays at 100 points

Rule from the proposal: if fewer than 2 % of stories reach 100 points, use 50 points instead.

Estimate from Algolia (`scripts/estimate_hit_rate.py`, stories from 2026-09-14 to 2026-10-12):

| | |
|---|---|
| Stories per day | 988 |
| Reach >= 100 points | 4.29 % (about 594 hits in 2 test weeks) |
| Reach >= 50 points | 6.57 % |

4.29 % is above 2 %, so the label stays: **final score >= 100 points**.

Note: the poller sees about 1,200 stories per day, about 20 % more than Algolia. The hit
rate on the poller's own labels will be compared with this estimate once a few days of
labels exist. The threshold does not change based on that comparison.


## 2026-10-17: Daily top 10 alerts

- Evaluation: per UTC calendar day, all stories posted that day are ranked by their predicted
  probability at 30 minutes. Precision of the top 10 is computed after the day has ended and
  averaged over the test days. The baseline is ranked the same way by points at 30 minutes.
- Live: the day is not over yet, so the UI alerts on a fixed probability threshold, chosen on
  the training data so that about 10 stories per day are above it.

## 2026-11-22: domain_hit_rate uses only the poller's own 24-hour labels (review point B1)

The backfilled `history` table stores Algolia points from the day of the backfill, not after
24 hours. `scripts/compare_labels.py` compares both labels on the same 15,868 stories
(14.-28.10.2026):

| | |
|---|---|
| Hit rate, 24-hour label | 3.34 % |
| Hit rate, Algolia points | 4.15 % |
| Domains with >= 20 stories | 55: Algolia higher in 16, equal in 39, lower in none |

The history label is never lower and often higher, so it would make domains look better than
the 24-hour target, and the feature would change its meaning on 13.10. Decision: `domain_hit_rate`
uses only the poller's labels. Domains with few labels fall back to the overall rate
(`PRIOR_WEIGHT` in `features.py`), so the feature is weak in the first days and improves as labels
accumulate. The `history` table stays in the bucket but is not used.

## 2026-11-22: Train, validation and test periods (review point A4)

Fixed before any model is trained. Days are UTC calendar days by posting time.

| Period | Days | Used for |
|---|---|---|
| Training | 13.10.–08.11.2026 | fitting the models |
| Validation | 09.11.–15.11.2026 (Mon–Sun) | early stopping, the live alert threshold (B2), any tuning |
| Test | 16.11.–29.11.2026 (two full weeks, Mon–Sun) | the final MS3 numbers, touched once per model |

- The test period ends on 29.11. so that its labels (24 h) and the daily feature build are
  complete before training on 01.12.
- Full weeks keep weekdays and weekends balanced, since weekends have fewer stories and more hits.
- `domain_hit_rate` for test stories may use labels from the training period, as it would live;
  it never uses a label known after the story's prediction time (A1).
- The proposal planned six weeks of training; the poller started on 13.10., so it is five.

## 2026-11-24: Title words in the model (rule from the MS1 answer to A1)

Rule set in the MS2 summary, before any training: if the full model adds less than 0.03 PR-AUC
over the momentum-only model, title words are brought forward from the stretch goals. First run
on the validation week (MLflow run `traveling-mink-63`, 7,063 stories, 273 hits):

| | PR-AUC |
|---|---|
| Baseline (points at 30 min) | 0.425 |
| Momentum-only model | 0.452 |
| Full model | 0.469 (+0.017 over momentum) |

+0.017 < 0.03, so `train.py` adds a third model: the full model plus TF-IDF title words
(learned from the training period only, words in at least 20 training stories, English stop words
removed; fixed in advance, not tuned). The model registered with `--final` is the best of the three
on the validation week.

## 2026-12-18: One model: the full model (MS3 review A1)

Only the full LightGBM model is trained and registered; the baseline stays `points_30`.

- The title-words model is dropped. On the validation week it scored 0.465 against 0.469 for the
  full model, inside the bootstrap half-width of about 0.03, and it needs a word list fitted in
  every run that is not part of the registered model.
- The momentum-only model is dropped. It answered whether the context features add anything,
  and the full model scored higher on both validation weeks of MS3 (09.-15.11. and 24.-30.11.).
- Every version of `hn-breakout` is now a LightGBM model that knows its input columns, so
  inference passes a row of the `features` table as it is.

## 2026-12-18: A gate and a champion (MS3 review B1, E3)

- Only `--retrain` registers. The model is registered if the lower end of its 95 % interval
  against the baseline is above zero and it beats the current champion on the same validation
  days (a tie keeps the champion). It then gets the alias `champion`, which inference loads.
- The alert threshold (2026-10-17) is computed in the same run on the validation week (the score
  of the 70th best story of 7 days) and stored as the tag `threshold` on the registered version,
  so it always belongs to the model in use.

## 2026-12-18: Gaps and row counts (MS3 review E1, B2)

The retrain stops without training if a day of the validation week has no features (a failed
daily build), so a gap is never mistaken for a quiet day. Every run logs how many rows it read
per day (`rows_per_day.json`), so a rerun that saw different data can be told apart. The
bootstrap now uses `scipy.stats.bootstrap` instead of its own loop (same percentile method).

## 2026-12-19: Inference every 5 minutes (MS4)

- A separate Cloud Run job (`hn-infer`) runs 2 minutes after each poller run. It scores every
  story that is at least 30 minutes old and has no prediction yet, with the same code as the
  feature build (`story_features`, `domain_hit_rate`). Stories up to 2 hours old are still
  scored, so a failed run is caught up by the next one; each story is scored once.
- Like training, stories with a missing checkpoint or seen late are not scored.
- Each run loads the `champion` and its `threshold` from the registry and stores the model
  version with every prediction, so the deployed version is always known.
- Known difference to training: `domain_hit_rate` reads labels from the built `features` table,
  which ends 1-2 days before today. Live, the newest labels are therefore missing; training saw
  them. The rate is smoothed towards the overall rate (PRIOR_WEIGHT), so the effect is small.

## 2026-12-20: UI and monitoring (MS4)

- Inference keeps one `predictions` file per day and rewrites it at every run, like the nightly
  `features` file; one file per run (288 a day) made two weeks of monitoring 4000 reads.
- The UI is a Streamlit app on Cloud Run (`hn-ui`), public, with the read-only service account.
  It shows the last 24 hours with their alerts, the deployed model version and threshold.
- Performance monitoring: per day, precision@10 of the model against the baseline and the
  precision of the alerts, once the outcomes are in the `features` table (about 2 days later).
- Drift monitoring: the last 7 days of scored stories against the training data of the MS3 model
  (13.10.-08.11.), per feature the Kolmogorov-Smirnov statistic (largest gap between the two
  distributions); above 0.1 it is flagged. No automatic action: a flag is a reason to look, and
  the weekly retrain already moves the training window.

## 2026-12-21: Files are read in parallel; parameters as an artifact (MS3 review E4)

- `storage.read` fetches all files of a table with one `fs.cat` call instead of opening them one by
  one. The daily completeness report reads about 2000 small files per table; it took 29.5 minutes
  on 21.12., with a time limit of 30.
- No separate config file (E4): periods, features and parameters stay constants at the top of
  `train.py`, which is one file already, and every run logs that file as an artifact.

## 2026-12-26: Checks for live operation (MS4)

- Every training run logs `data_per_day.csv`: rows per day and a hash of the values it read (B2).
  Row counts alone would miss changed values.
- `scripts/compare_serving.py` compares each stored live prediction with the same story in the
  nightly feature table. Two features can differ: `domain_hit_rate` (the newest labels are missing
  live) and `n_concurrent` (stories posted after the last poll are not counted yet).
- Inference stops with a clear message if there are no recent snapshots, and the app warns if the
  last prediction is more than 60 minutes old.

## 2026-12-28: PR-AUC in the monitoring (MS4)

The app now shows PR-AUC per day next to precision@10, for the model and the baseline. PR-AUC is
the main metric (proposal) and decides the gate; precision@10 only looks at the ten clearest
stories of a day, which the baseline finds as well. Added whatever it shows.
