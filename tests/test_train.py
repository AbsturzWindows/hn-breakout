import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import pytest

from hn_breakout.inference import score
from hn_breakout.train import FULL, precision_at_10


def test_precision_at_10_is_averaged_per_day():
    df = pd.DataFrame(
        {"day": ["d1"] * 12 + ["d2"] * 10, "hit": [1] * 10 + [0, 0] + [1] * 5 + [0] * 5}
    )
    score = list(range(12, 0, -1)) + list(range(10, 0, -1))  # day 1: its 10 hits score highest
    assert precision_at_10(df, score) == pytest.approx((1.0 + 0.5) / 2)


def test_the_registered_model_scores_a_row_of_the_features_table(tmp_path):
    """Review point A1: inference passes the features table as it is, also after saving and
    loading through MLflow; the model picks its own columns."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.random((200, len(FULL))), columns=FULL)
    df["hit"] = (df["points_30"] > 0.7).astype(int)
    df["title"] = "Show HN: something"  # extra columns of the table are ignored
    model = lgb.train({"objective": "binary", "verbosity": -1}, lgb.Dataset(df[FULL], df["hit"]), 5)
    mlflow.lightgbm.save_model(model, tmp_path / "model")
    loaded = mlflow.lightgbm.load_model(str(tmp_path / "model"))
    assert loaded.feature_name() == FULL
    assert score(loaded, df.iloc[[0]]) == pytest.approx(score(model, df.iloc[[0]]))
