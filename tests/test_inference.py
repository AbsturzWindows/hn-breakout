import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd

from hn_breakout.inference import MODEL, load_champion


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
