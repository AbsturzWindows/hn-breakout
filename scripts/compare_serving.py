"""Did the model see the same features live as in training? Compares each stored live prediction
with the same story in the nightly feature table, and what the difference does to the score.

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
from hn_breakout.train import FULL, precision_at_10

START = date(2026, 12, 21)  # first complete day of live predictions
end = datetime.now(UTC).date() - timedelta(days=2)  # last day with all outcomes

built = storage.read("features", FIRST_DAY, end)
built["domain_hit_rate"] = domain_hit_rate(built, built)  # as in training
live = storage.read("predictions", START, end).set_index("story_id")
built = built[built["story_id"].isin(live.index)].set_index("story_id")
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
day = pd.to_datetime(built["time"], unit="s").dt.date
print(f"\nmodel version {version}")
for name, part in [("live features", live), ("training features", built)]:
    s = score(model, part)
    ap = average_precision_score(built["hit"], s)
    print(
        f"{name:18} PR-AUC {ap:.4f}   precision@10 {precision_at_10(built.assign(day=day), s):.3f}"
    )
