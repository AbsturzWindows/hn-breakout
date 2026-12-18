"""Inference pipeline: score stories at 30 minutes with the registered model."""


def score(model, df):
    """Probability of a hit. A LightGBM model knows its input columns, so every registered
    version takes a row of the features table as it is (review point A1)."""
    return model.predict(df[model.feature_name()])
