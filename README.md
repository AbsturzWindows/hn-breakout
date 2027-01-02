# HN Breakout

Early prediction of Hacker News front-page stories (HSLU MLOps HS26).

**Prediction:** 30 minutes after a story is posted, will it reach **≥ 100 points within 24 hours**?

- **Live app:** https://hn-ui-1074655109086.europe-west6.run.app/ (the first load can take some seconds)
- **Experiments and model registry:** https://dagshub.com/AbsturzWindows/hn-breakout.mlflow
- **Documents:** [proposal](docs/proposal.pdf), summaries of [MS2](docs/ms2_summary.pdf),
  [MS3](docs/ms3_summary.pdf) and [MS4](docs/ms4_summary.pdf), [decisions](docs/decisions.md), [data card](docs/data_card.md)

The model learns from each story's votes in its first 30 minutes, recorded every 5 minutes by a
poller, because HN itself keeps no score history.

**Label:** the story's score at the first successful poller run at least 24 hours after it was
posted (usually 24h00 to 24h05). If no run succeeds between 24 and 26 hours, the story gets no
label and is left out. Hit = score ≥ 100 ([docs/decisions.md](docs/decisions.md)).

**What is different from earlier projects:** the KTH ID2223 2023/24 project
[group-5-id2223/project](https://github.com/group-5-id2223/project) predicts a story's score from
its title (BERT embedding), domain and posting time. Its daily pipeline stores the current top ten
stories and its backfill samples random old items, so each story is saved once, with whatever
score it has when fetched. HN Breakout predicts 30 minutes after posting whether a story reaches
≥ 100 points within 24 hours, from its own vote trajectory recorded every 5 minutes, with the label
always taken at the same age, and it has to beat a momentum baseline.

## Architecture

Three pipelines (feature, training, inference) that only talk through the feature store and the
model registry:

```mermaid
flowchart TB
    HN[HN API] --> F["<b>Feature pipeline</b><br/>poller every 5 min<br/>feature build daily<br/><i>Cloud Run Jobs</i>"]
    F --> FS[("Feature store<br/><i>Parquet on GCS</i>")]
    FS --> T["<b>Training pipeline</b><br/>weekly, with a gate<br/><i>GitHub Actions</i>"]
    T --> MR[("Model registry<br/><i>MLflow on DagsHub</i>")]
    MR -- "champion + threshold" --> I["<b>Inference pipeline</b><br/>every 5 min<br/><i>Cloud Run Job</i>"]
    FS -- "last snapshots" --> I
    I --> P[("Predictions<br/><i>Parquet on GCS</i>")]
    P --> UI["<b>UI and monitoring</b><br/><i>Streamlit on Cloud Run</i>"]
    FS -- "outcomes after 24 h" --> UI
```

| Part | Code | Runs on | When |
|---|---|---|---|
| Poller | `poll.py` | Cloud Run Job | every 5 min |
| Feature build | `features.py` | Cloud Run Job | daily 03:15 UTC, rebuilds the last 3 days |
| Training | `train.py` | GitHub Actions, `train.yml` | Mondays 06:00 UTC (`--retrain`), or by hand |
| Inference | `inference.py` | Cloud Run Job | every 5 min, 2 min after the poller |
| UI and monitoring | `app.py` | Cloud Run service `hn-ui` | always |
| Completeness report | `scripts/completeness.py` | GitHub Actions, `completeness.yml` | daily, table in the run log |

- **Same features in training and serving:** both call `features.py`.
- **Gate:** a new model is registered only if it beats the baseline (ranking by points at 30 min,
  95 % interval above zero) and the current champion on the same week. It then gets the alias
  `champion` and its own alert threshold (about 10 alerts per day).
- **Deployed version:** stored with every prediction and shown in the app.
- **Monitoring** (second tab of the app): PR-AUC and precision@10 per day against the baseline once
  the outcomes are known, the alerts per day, and drift of the last 7 days against the training data.

**Result (MS3, test 16.-29.11., scored once):** PR-AUC 0.366 against 0.340 for the baseline,
precision@10 per day 0.71 against 0.65. Better than the baseline, but below the +0.10 PR-AUC
targeted in the proposal.

**Live (21.-29.12., scored before the outcome was known):** mean PR-AUC per day 0.48 against 0.43 for
the baseline, precision@10 0.84 against 0.87, 10.2 alerts per day, 89 % of them correct. Current
numbers are in the monitoring tab of the app.

## Run locally

Needs [uv](https://docs.astral.sh/uv/). No account or key is needed for these steps:

```bash
git clone https://github.com/AbsturzWindows/hn-breakout && cd hn-breakout
uv sync --all-groups        # pinned versions from uv.lock, with the training and test tools
uv run pytest
uv run hn-poll              # one poller run, writes to ./data
```

With Docker: `docker build -t hn-breakout . && docker run --rm -v "$PWD/data:/app/data" hn-breakout`

The other steps need some days of polled data: a story gets its label only after 24 hours, and HN
keeps no score history to backfill from. With read access to the bucket, copy `.env.example` to
`.env`, fill it in, and run:

```bash
uv run --env-file .env hn-train --validate                    # train and log to MLflow, registers nothing
uv run --env-file .env streamlit run src/hn_breakout/app.py   # the UI
uv run --env-file .env scripts/completeness.py                # data check
```

`hn-build-features [START END]` and `hn-infer` run the same way, but write to the bucket.

## Deploy

`./deploy.sh` builds the image from the current commit and updates the three jobs, their schedules
and the UI. One-time setup: [docs/deploy_gcp.md](docs/deploy_gcp.md). Every deploy is recorded with
its commit and image digest in [docs/deploys.log](docs/deploys.log).

There is no deploy workflow on purpose: the Google account used by GitHub Actions can only read the
bucket, so no workflow can change the jobs, the data or the app. A new model needs no deploy:
training registers it in MLflow, and inference loads the current champion at every run.

## Repository

```
src/hn_breakout/
  storage.py    read/write the Parquet tables: {STORAGE_ROOT}/{table}/date=YYYY-MM-DD/
  poll.py       the poller (HN API -> snapshots, front page, labels, run log)
  features.py   feature definitions shared by training and inference + daily feature build
  train.py      training, comparison with the baseline, champion gate
  inference.py  scoring with the registered champion -> predictions
  app.py        Streamlit UI and monitoring
  backfill.py   past stories from Algolia -> history table (not used: decisions.md, 2026-11-22)
scripts/        daily completeness report, one-time data checks
tests/          unit tests against a fake HN API and Algolia
docs/           proposal, milestone summaries, decisions, data card, deployment guide
```
