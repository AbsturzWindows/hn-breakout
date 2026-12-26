"""Training pipeline: train one LightGBM model on all features, compare it with the momentum
baseline (points at 30 min) and log everything to MLflow.

    hn-train --validate   the fixed periods from docs/decisions.md (2026-11-22), validation only
    hn-train --final      also evaluate once on the test period
    hn-train --retrain    weekly: train on everything but the last 7 complete days, validate on
                          those, and register the model if it passes the gate

Nothing is tuned.
"""

import os
import sys
from datetime import UTC, date, datetime, timedelta

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import scipy.stats
from numpy.typing import ArrayLike
from sklearn.metrics import average_precision_score

from hn_breakout import storage
from hn_breakout.features import domain_hit_rate
from hn_breakout.inference import MODEL, load_champion, score

TRAIN = (date(2026, 10, 13), date(2026, 11, 8))
VALID = (date(2026, 11, 9), date(2026, 11, 15))
TEST = (date(2026, 11, 16), date(2026, 11, 29))

FULL = [
    "points_10", "points_20", "points_30", "gain_20_30", "comments_30", "comments_per_point",
    "hour_utc", "weekday", "n_concurrent", "is_show_hn", "is_ask_hn", "has_url", "title_len",
    "has_number", "has_question_mark", "karma", "account_age_days", "domain_hit_rate",
]  # fmt: skip
PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "is_unbalance": True,
    "seed": 0,
    "verbosity": -1,
}
ROUNDS = 300
ALERTS_PER_DAY = 10  # docs/decisions.md, 2026-10-17


Period = tuple[date, date]


def periods(mode: str, today: date) -> tuple[Period, Period, Period | None]:
    """Training, validation and test days (first, last) of a mode; test is None if unused."""
    if mode == "--validate":
        return TRAIN, VALID, None
    if mode == "--final":
        return TRAIN, VALID, TEST
    if mode == "--retrain":
        last = today - timedelta(days=3)  # newest day with all labels
        if last <= TEST[1]:  # the test period stays untouched until the final evaluation
            sys.exit("the weekly retrain starts after the test period (from 03.12.)")
        return (TRAIN[0], last - timedelta(days=7)), (last - timedelta(days=6), last), None
    sys.exit("usage: hn-train [--validate | --final | --retrain]")


def precision_at_10(df: pd.DataFrame, score: ArrayLike) -> float:
    """The daily top 10 (docs/decisions.md, B2): share of hits among each day's 10 highest
    scores, averaged over the days."""
    top = df.assign(score=score).sort_values("score", ascending=False).groupby("day").head(10)
    return top.groupby("day")["hit"].mean().mean()


def bootstrap(y: ArrayLike, model: ArrayLike, baseline: ArrayLike) -> tuple[float, float]:
    """95 % interval of PR-AUC(model) - PR-AUC(baseline), resampling stories."""
    result = scipy.stats.bootstrap(
        (np.asarray(y), np.asarray(model), np.asarray(baseline)),
        lambda y, m, b: average_precision_score(y, m) - average_precision_score(y, b),
        paired=True,
        vectorized=False,
        n_resamples=1000,
        method="percentile",
        random_state=0,
    )
    return tuple(result.confidence_interval)


def alert_threshold(score: ArrayLike, days: int) -> float:
    """The score of the (ALERTS_PER_DAY * days)-th best story: about 10 alerts per day."""
    return float(np.sort(score)[::-1][ALERTS_PER_DAY * days - 1])


def passes_gate(ap: float, lower: float, champion_ap: float | None) -> bool:
    """Register only if the model beats the baseline (95 % interval above zero) and the
    current champion on the same validation days (review point B1)."""
    return lower > 0 and (champion_ap is None or ap > champion_ap)


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "--validate"
    train_days, valid_days, test_days = periods(mode, datetime.now(UTC).date())

    df = storage.read("features", train_days[0], (test_days or valid_days)[1])
    df["day"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.date
    missing = set(pd.date_range(*valid_days).date) - set(df["day"])
    if missing:  # a daily feature build failed: do not train on a gap (review point E1)
        sys.exit(f"no features for {sorted(missing)}, nothing trained")
    df["domain_hit_rate"] = domain_hit_rate(df, df)  # as of each story's prediction time (A1)
    df = df[(df["complete"] == 1) & (df["late_first_seen"] == 0)]  # incomplete or seen late
    train = df[df["day"].between(*train_days)]
    valid = df[df["day"].between(*valid_days)]
    test = df[df["day"].between(*test_days)] if test_days else None
    if test_days and test["day"].nunique() < 14:
        sys.exit("the test period is not complete yet (labels arrive 24 h after posting)")

    model = lgb.train(PARAMS, lgb.Dataset(train[FULL], train["hit"]), ROUNDS)
    metrics = {}
    for name, part in [("valid", valid)] + ([("test", test)] if test_days else []):
        print(f"{name}: {len(part)} stories, {part['hit'].sum()} hits")
        s = {"baseline": part["points_30"], "full": score(model, part)}
        for m, sc in s.items():
            ap = average_precision_score(part["hit"], sc)
            p10 = precision_at_10(part, sc)
            metrics[f"{name}_ap_{m}"], metrics[f"{name}_p10_{m}"] = ap, p10
            print(f"  {m:9} PR-AUC {ap:.3f}   precision@10 per day {p10:.3f}")
        lo, hi = bootstrap(part["hit"], s["full"], s["baseline"])
        metrics[f"{name}_full_minus_baseline_lo"] = lo
        metrics[f"{name}_full_minus_baseline_hi"] = hi
        print(f"  full - baseline PR-AUC, 95 % interval: {lo:+.3f} to {hi:+.3f}")

    threshold = alert_threshold(score(model, valid), valid["day"].nunique())
    register = False
    if mode == "--retrain":
        champion = load_champion()
        champion_ap = None
        if champion:
            champion_ap = average_precision_score(valid["hit"], score(champion[0], valid))
            metrics["valid_ap_champion"] = champion_ap
        register = passes_gate(
            metrics["valid_ap_full"], metrics["valid_full_minus_baseline_lo"], champion_ap
        )
        print(f"champion PR-AUC {champion_ap}, register: {register}")

    mlflow.set_experiment("hn-breakout")
    with mlflow.start_run():
        mlflow.set_tags(
            {
                "code_version": os.environ.get("GIT_SHA", "local"),  # the training code
                "feature_builds": ",".join(df["code_version"].unique()),  # the feature code (A3)
                "registered": register,
            }
        )
        mlflow.log_params(
            {
                "mode": mode,
                "train": f"{train_days[0]} to {train_days[1]}",
                "valid": f"{valid_days[0]} to {valid_days[1]}",
                "test": f"{test_days[0]} to {test_days[1]}" if test_days else "none",
            }
        )
        mlflow.log_params({"rounds": ROUNDS, **PARAMS})
        mlflow.log_artifact(__file__)  # periods, features and parameters are its constants (E4)
        mlflow.log_params({"train_stories": len(train), "train_hits": int(train["hit"].sum())})
        mlflow.log_params({"valid_stories": len(valid), "threshold": threshold})
        mlflow.log_metrics(metrics)
        # what the run read: rows per day and a hash of their values (review point B2)
        df["hash"] = pd.util.hash_pandas_object(df[["story_id", "hit", *FULL]], index=False)
        per_day = df.groupby("day")["hash"].agg(rows="size", hash="sum")
        mlflow.log_text(per_day.to_csv(), "data_per_day.csv")
        info = mlflow.lightgbm.log_model(
            model, name="full", registered_model_name=MODEL if register else None
        )
        if register:
            client = mlflow.MlflowClient()
            version = info.registered_model_version
            client.set_model_version_tag(MODEL, version, "threshold", threshold)
            client.set_registered_model_alias(MODEL, "champion", version)
            print(f"registered {MODEL} version {version} as champion")
