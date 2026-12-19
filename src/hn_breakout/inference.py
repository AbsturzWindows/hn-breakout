"""Inference pipeline: score stories at 30 minutes with the registered champion."""

import mlflow
from mlflow.exceptions import MlflowException

MODEL = "hn-breakout"  # registered model name; the alias "champion" marks the one in use


def score(model, df):
    """Probability of a hit. A LightGBM model knows its input columns, so every registered
    version takes a row of the features table as it is (review point A1)."""
    return model.predict(df[model.feature_name()])


def load_champion():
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
