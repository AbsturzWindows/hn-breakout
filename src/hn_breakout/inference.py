"""Inference pipeline: score stories at 30 minutes with the registered champion.

main() runs every 5 minutes (Cloud Run Job, after the poller). It scores every story that is at
least 30 minutes old and has no prediction yet, with the same feature code as training
(features.py), and adds the stories with their features and scores to the `predictions` table
(one file per day, rewritten by each run). Stories up to WINDOW old are still scored, so a failed
run is caught up by the next one.
"""

import logging
import os
import sys
from datetime import UTC, date, datetime, timedelta

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException

from hn_breakout import storage
from hn_breakout.features import PREDICTION_AGE, domain_hit_rate, story_features

log = logging.getLogger(__name__)

MODEL = "hn-breakout"  # registered model name; the alias "champion" marks the one in use
WINDOW = timedelta(hours=2)
FIRST_DAY = date(2026, 10, 13)  # labels for domain_hit_rate from here on, as in training


def score(model: lgb.Booster, df: pd.DataFrame) -> np.ndarray:
    """Probability of a hit. A LightGBM model knows its input columns, so every registered
    version takes a row of the features table as it is (review point A1)."""
    return model.predict(df[model.feature_name()])


def load_champion() -> tuple[lgb.Booster, int, float] | None:
    """(model, version, alert threshold) of the champion, or None before the first one."""
    try:
        version = mlflow.MlflowClient().get_model_version_by_alias(MODEL, "champion")
    except MlflowException as e:
        # no champion yet: MLflow answers RESOURCE_DOES_NOT_EXIST (no registered model) or
        # INVALID_PARAMETER_VALUE (model without the alias). Anything else, e.g. DagsHub not
        # reachable, fails the run instead of registering a champion without comparing.
        if e.error_code not in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            raise
        return None
    model = mlflow.lightgbm.load_model(f"models:/{MODEL}/{version.version}")
    return model, int(version.version), float(version.tags["threshold"])


def predict(now: datetime, root: str = storage.ROOT) -> None:
    """Score the stories that are due at `now` and add them to today's `predictions` file."""
    since = now - WINDOW - timedelta(seconds=PREDICTION_AGE)  # snapshots of the oldest due story
    snapshots = storage.read("snapshots", since, now.date(), root)
    if snapshots.empty:
        sys.exit("no snapshots in the last 2.5 hours, is the poller running?")
    stories = story_features(snapshots)
    if stories.empty:
        return
    now_s = int(now.timestamp())
    due = stories["time"].between(now_s - WINDOW.total_seconds(), now_s - PREDICTION_AGE)
    done = storage.read("predictions", (now - WINDOW).date(), now.date(), root)
    if not done.empty:
        due &= ~stories["story_id"].isin(done["story_id"])
    # like training: stories with a missing checkpoint or seen late are not scored
    stories = stories[due & (stories["complete"] == 1) & (stories["late_first_seen"] == 0)]
    if stories.empty:
        return

    labelled = storage.read("features", FIRST_DAY, now.date(), root)
    stories = stories.assign(domain_hit_rate=domain_hit_rate(stories, labelled))
    champion = load_champion()
    if champion is None:
        sys.exit("no champion registered yet")
    model, version, threshold = champion
    stories = stories.assign(score=score(model, stories))
    stories = stories.assign(
        alert=(stories["score"] >= threshold).astype(int),
        threshold=threshold,
        model_version=version,
        predicted_at=now_s,
        code_version=os.environ.get("GIT_SHA", "local"),
    )
    # one file per day (like `features`), so the UI reads two weeks from 14 files, not 4000
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    today = done[done["predicted_at"] >= midnight.timestamp()] if not done.empty else done
    day = pd.concat([today, stories]).drop_duplicates("story_id")  # each story once, even if
    storage.write("predictions", day, midnight, root)  # an old per-run file is still there
    log.info(
        "scored %d stories with version %d, %d alerts",
        len(stories),
        version,
        stories["alert"].sum(),
    )


def main() -> None:
    # INFO for our own lines only; the bucket library logs every file it opens
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    predict(datetime.now(UTC))
