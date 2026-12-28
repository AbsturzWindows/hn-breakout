"""Streamlit UI: the latest predictions and monitoring.

    streamlit run src/hn_breakout/app.py     (STORAGE_ROOT as for the pipelines)

Reads only the bucket: `predictions` (written by inference every 5 minutes) and `features`
(built nightly; it holds the outcome `hit` of each story once its 24 hours are over).
"""

from datetime import UTC, date, datetime, timedelta

import pandas as pd
import streamlit as st
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score

from hn_breakout import storage

START = date(2026, 12, 21)  # first complete day of live predictions
REFERENCE = (date(2026, 10, 13), date(2026, 11, 8))  # part of every model's training data
DRIFT = ["points_30", "gain_20_30", "comments_30", "karma", "hour_utc", "n_concurrent"]
DRIFT_LIMIT = 0.1  # KS statistic: the two distributions differ by more than 10 percentage points


@st.cache_data(ttl=300)
def load(table: str, start: date, end: date) -> pd.DataFrame:
    return storage.read(table, start, end)


st.set_page_config(page_title="HN Breakout", layout="wide")
now = datetime.now(UTC)
pred = load("predictions", START, now.date())
if pred.empty:
    st.write("No predictions yet.")
    st.stop()
last = pred.loc[pred["predicted_at"].idxmax()]
st.title("HN Breakout")
st.write(
    "Predicts, 30 minutes after a Hacker News story is posted, whether it reaches 100 points "
    "within 24 hours. An alert means the model expects a breakout (about 10 per day)."
)
st.caption(
    f"Model: hn-breakout version {last['model_version']} (champion in MLflow), alert threshold "
    f"{last['threshold']:.3f}. Last scored: {pd.Timestamp(last['predicted_at'], unit='s'):%d.%m. %H:%M} UTC."
)
minutes = (now.timestamp() - last["predicted_at"]) / 60
if minutes > 60:
    st.warning(f"No new predictions for {minutes:.0f} minutes, the pipeline may be down.")
live, monitoring = st.tabs(["Live", "Monitoring"])

with live:
    recent = pred[pred["time"] >= now.timestamp() - 86400].sort_values("score", ascending=False)
    st.subheader(f"Last 24 hours: {len(recent)} stories, alerts: {recent['alert'].sum()}")
    table = recent.assign(
        **{"posted (UTC)": pd.to_datetime(recent["time"], unit="s")},
        link="https://news.ycombinator.com/item?id=" + recent["story_id"].astype(str),
    )
    st.dataframe(
        table[["alert", "score", "title", "points_30", "comments_30", "posted (UTC)", "link"]],
        column_config={
            "link": st.column_config.LinkColumn(display_text="open"),
            "alert": st.column_config.CheckboxColumn(),
        },
        hide_index=True,
    )

with monitoring:
    st.subheader("Performance: was the model right? (once the 24 hours are over)")
    known = pred.merge(load("features", START, now.date())[["story_id", "hit"]])
    known["day"] = pd.to_datetime(known["time"], unit="s").dt.date
    # yesterday is left out: the nightly build has only the labels of its first hours
    known = known[known["day"] <= now.date() - timedelta(days=2)]
    days = known.groupby("day").apply(
        lambda d: pd.Series(
            {
                "PR-AUC model": average_precision_score(d["hit"], d["score"]),
                "PR-AUC baseline (points at 30 min)": average_precision_score(
                    d["hit"], d["points_30"]
                ),
                "precision@10 model": d.nlargest(10, "score")["hit"].mean(),
                "precision@10 baseline": d.nlargest(10, "points_30")["hit"].mean(),
                "precision of alerts": d.loc[d["alert"] == 1, "hit"].mean(),
                "alerts": d["alert"].sum(),
                "stories": len(d),
                "hit rate": d["hit"].mean(),
                "model version": d["model_version"].max(),
            }
        )
    )
    if days.empty:
        st.write("No outcomes yet: the nightly feature build adds them about two days later.")
    else:
        st.write(
            f"Average of {len(days)} complete days since {START:%d.%m.%Y}, model against baseline: "
            f"PR-AUC {days.iloc[:, 0].mean():.2f} against {days.iloc[:, 1].mean():.2f}, precision@10 "
            f"{days.iloc[:, 2].mean():.2f} against {days.iloc[:, 3].mean():.2f}. "
            f"{days['alerts'].mean():.1f} alerts per day, of which "
            f"{known.loc[known['alert'] == 1, 'hit'].mean():.0%} reached 100 points."
        )
        st.line_chart(days.iloc[:, :2])
        st.dataframe(days)

    st.subheader("Drift: are the stories of the last 7 days like the training data?")
    ref = load("features", *REFERENCE)
    ref = ref[(ref["complete"] == 1) & (ref["late_first_seen"] == 0)]  # as in training
    week = pred[pred["time"] >= now.timestamp() - 7 * 86400]
    drift = pd.DataFrame(
        {
            "training (median)": [ref[f].median() for f in DRIFT],
            "last 7 days (median)": [week[f].median() for f in DRIFT],
            "KS statistic": [ks_2samp(ref[f].dropna(), week[f].dropna()).statistic for f in DRIFT],
        },
        index=DRIFT,
    )
    drift["drift"] = drift["KS statistic"] > DRIFT_LIMIT
    st.dataframe(drift)
    st.caption(
        f"Training data: {REFERENCE[0]:%d.%m.} to {REFERENCE[1]:%d.%m.%Y}. Drift: KS > {DRIFT_LIMIT}."
    )
