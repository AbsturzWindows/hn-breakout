from datetime import date

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import pytest

from hn_breakout.inference import score
from hn_breakout.train import (
    FULL,
    TEST,
    TRAIN,
    VALID,
    alert_threshold,
    passes_gate,
    periods,
    precision_at_10,
)


def test_precision_at_10_is_averaged_per_day():
    df = pd.DataFrame(
        {"day": ["d1"] * 12 + ["d2"] * 10, "hit": [1] * 10 + [0, 0] + [1] * 5 + [0] * 5}
    )
    score = list(range(12, 0, -1)) + list(range(10, 0, -1))  # day 1: its 10 hits score highest
    assert precision_at_10(df, score) == pytest.approx((1.0 + 0.5) / 2)


def test_fixed_periods_and_the_weekly_window():
    assert periods("--validate", date(2026, 12, 1)) == (TRAIN, VALID, None)
    assert periods("--final", date(2026, 12, 1)) == (TRAIN, VALID, TEST)
    # Monday 14.12.: the newest day with all labels is 11.12., the last 7 days validate
    train, valid, test = periods("--retrain", date(2026, 12, 14))
    assert train == (date(2026, 10, 13), date(2026, 12, 4))
    assert valid == (date(2026, 12, 5), date(2026, 12, 11))
    assert test is None


def test_retrain_never_touches_the_test_period():
    with pytest.raises(SystemExit):
        periods("--retrain", date(2026, 12, 2))  # 29.11. would be validated


def test_alert_threshold_gives_ten_alerts_per_day():
    score = np.arange(1000.0)  # 1000 stories over 7 days
    assert (score >= alert_threshold(score, days=7)).sum() == 70


def test_gate_needs_the_baseline_and_the_champion_beaten():
    assert passes_gate(ap=0.40, lower=0.01, champion_ap=None)  # first champion
    assert passes_gate(ap=0.40, lower=0.01, champion_ap=0.39)
    assert not passes_gate(ap=0.40, lower=0.01, champion_ap=0.41)  # worse than the champion
    assert not passes_gate(ap=0.40, lower=0.01, champion_ap=0.40)  # a tie keeps the champion
    assert not passes_gate(ap=0.40, lower=-0.01, champion_ap=None)  # not clearly over baseline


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
