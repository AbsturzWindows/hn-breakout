"""Did the model see the same features live as in training? Compares each stored live prediction
with the same story in the nightly feature table, and what the difference does to the score.
Also compares the model with the baseline (points at 30 min) on these live stories.

    STORAGE_ROOT=gs://hn-breakout-data-15244/v1 \\
    MLFLOW_TRACKING_URI=https://dagshub.com/AbsturzWindows/hn-breakout.mlflow \\
    uv run scripts/compare_serving.py
"""

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from hn_breakout import storage
from hn_breakout.features import domain_hit_rate
from hn_breakout.inference import FIRST_DAY, load_champion, score
from hn_breakout.train import FULL, bootstrap, precision_at_10

START = date(2026, 12, 21)  # first complete day of live predictions
end = datetime.now(UTC).date() - timedelta(days=2)  # last day with all outcomes

built = storage.read("features", FIRST_DAY, end)
built["domain_hit_rate"] = domain_hit_rate(built, built)  # as in training
live = storage.read("predictions", START, end).set_index("story_id")
built["day"] = pd.to_datetime(built["time"], unit="s").dt.date  # posted from START on
built = built[(built["day"] >= START) & built["story_id"].isin(live.index)].set_index("story_id")
live = live.loc[built.index]
print(f"{len(built)} stories, {START} to {end}, {built['hit'].sum()} hits\n")

a, b = live[FULL].astype(float), built[FULL].astype(float)
differs = ~np.isclose(a, b, equal_nan=True)
print(
    pd.DataFrame(
        {
            "stories that differ": differs.mean(axis=0),
            "mean difference": (a - b).abs().mean(),
            "mean value": b.mean(),
        },
        index=FULL,
    ).round(4)
)

model, version, _ = load_champion()
print(f"\nmodel version {version}")
scores = {
    "live features": score(model, live),
    "training features": score(model, built),
    "baseline": built["points_30"],
}
for name, s in scores.items():
    ap = average_precision_score(built["hit"], s)
    print(f"{name:18} PR-AUC {ap:.4f}   precision@10 {precision_at_10(built, s):.3f}")
lo, hi = bootstrap(built["hit"], scores["live features"], scores["baseline"])
print(f"model - baseline PR-AUC, 95 % interval: {lo:+.3f} to {hi:+.3f}")
