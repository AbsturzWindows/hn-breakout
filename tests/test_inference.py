from datetime import UTC, datetime

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import pytest

from hn_breakout.inference import MODEL, load_champion, predict


def test_no_champion_before_the_first_alias(tmp_path, monkeypatch):
    """Before the first gated registration there is no champion, whether the registered model
    does not exist yet or exists without the alias (DagsHub, 19.12.)."""
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(f"file://{tmp_path}")
    assert load_champion() is None  # no registered model
    df = pd.DataFrame({"x": np.arange(100.0), "hit": [0, 1] * 50})
    model = lgb.train(
        {"objective": "binary", "verbosity": -1}, lgb.Dataset(df[["x"]], df["hit"]), 2
    )
    mlflow.set_experiment("test")
    with mlflow.start_run():
        mlflow.lightgbm.log_model(model, name="full", registered_model_name=MODEL)
    assert load_champion() is None  # registered, but no alias yet
    mlflow.MlflowClient().set_model_version_tag(MODEL, "1", "threshold", 0.5)
    mlflow.MlflowClient().set_registered_model_alias(MODEL, "champion", "1")
    assert load_champion()[1:] == (1, 0.5)


def test_each_due_story_is_scored_once_with_the_champion(tmp_path, monkeypatch):
    from hn_breakout import storage
    from hn_breakout.train import FULL

    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(f"file://{tmp_path}/mlruns")
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.random((200, len(FULL))), columns=FULL)
    model = lgb.train(
        {"objective": "binary", "verbosity": -1},
        lgb.Dataset(df, (df["points_30"] > 0.5).astype(int)),
        5,
    )
    mlflow.set_experiment("test")
    with mlflow.start_run():
        mlflow.lightgbm.log_model(model, name="full", registered_model_name=MODEL)
    client = mlflow.MlflowClient()
    client.set_model_version_tag(MODEL, "1", "threshold", 0.0)  # every score is an alert
    client.set_registered_model_alias(MODEL, "champion", "1")

    root = str(tmp_path / "data")
    now = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)
    t = int(now.timestamp())
    # due now, too young, too old, due at the next run
    stories = {1: t - 40 * 60, 2: t - 10 * 60, 3: t - 3 * 3600, 4: t - 28 * 60}
    snaps = pd.DataFrame(
        [
            {
                "story_id": i,
                "time": posted,
                "age_s": age,
                "score": age // 60,
                "descendants": 1,
                "karma": 100,
                "user_created": posted - 86400,
                "title": "Show HN: x",
                "url": "https://example.com/a",
            }
            for i, posted in stories.items()
            for age in range(300, 2101, 300)
            if posted + age <= t + 300  # the snapshots of both runs
        ]
    )
    storage.write("snapshots", snaps, now.replace(hour=11), root)
    labelled = pd.DataFrame(
        {"domain": ["example.com"], "hit": [1], "labeled_at": [t - 86400], "time": [t - 2 * 86400]}
    )
    storage.write("features", labelled, now.replace(hour=0), root)

    predict(now, root)
    first = storage.read("predictions", now.date(), now.date(), root)
    assert first["story_id"].tolist() == [1]
    assert first[["model_version", "alert"]].iloc[0].tolist() == [1, 1]
    predict(now.replace(minute=5), root)  # the next run adds only story 4
    second = storage.read("predictions", now.date(), now.date(), root)
    assert second["story_id"].tolist() == [1, 4]
    assert second.iloc[[0]].equals(first)
    assert len(list((tmp_path / "data/predictions").glob("*/*.parquet"))) == 1  # one per day


def test_a_silent_poller_stops_inference_with_a_clear_message(tmp_path):
    with pytest.raises(SystemExit, match="is the poller running"):
        predict(datetime(2026, 12, 26, tzinfo=UTC), str(tmp_path))
