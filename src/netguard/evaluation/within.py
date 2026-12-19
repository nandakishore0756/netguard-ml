"""Within-day benchmark. Keep diagnostic artifacts separate from serving."""

import json
from pathlib import Path

import pandas as pd

from netguard.data import DAYS
from netguard.evaluation.budgets import BUDGETS, cutoff
from netguard.features import EXTENDED, FEATURES, target
from netguard.models import boosted, fit


def partition(
    df: pd.DataFrame, times: pd.Series | None = None
) -> tuple[pd.DataFrame, ...]:
    if times is not None:
        if not times.index.equals(df.index) or times.isna().any():
            raise ValueError("Expected one timestamp per cleaned row")
        order = pd.to_datetime(times, utc=True, format="ISO8601", errors="raise")
        if order.isna().any():
            raise ValueError("Missing timestamps")
    else:
        # Explicit session assumption. Preserve row order inside each file.
        order = df.source.astype(str).str.contains("Afternoon").astype(
            int
        ) + df.source.astype(str).str.contains("DDos").astype(int)
    groups = [[], [], []]
    for day in DAYS:
        idx = order[df.day == day].sort_values(kind="stable").index
        n = len(idx) * 7 // 10
        if n == 0:
            raise ValueError(f"Missing or insufficient rows on {day}")
        if times is not None:
            n = int(order.loc[idx].searchsorted(order.loc[idx[n]], side="left"))
        early = idx[:n]
        benign = early[df.loc[early, "Label"].eq("BENIGN")]
        val = benign[9::10]
        if not len(val):
            raise ValueError(f"Insufficient validation traffic on {day}")
        groups[0].extend(early[~early.isin(val)])
        groups[1].extend(val)
        groups[2].extend(idx[n:])
    return tuple(df.loc[g] for g in groups)


def benchmark(df: pd.DataFrame, cfg: dict, times: pd.Series | None = None) -> None:
    protocol = "timestamp" if times is not None else "session-row-proxy"
    out = Path("reports") / protocol
    out.mkdir(parents=True, exist_ok=True)
    train, val, test = partition(df, times)
    y = target(train)
    labels = test.Label.astype(str)
    known = labels.isin(train.Label.unique())
    benign = labels.eq("BENIGN")
    support = {
        k: v.Label.astype(str).value_counts().to_dict()
        for k, v in zip(("fit", "validation", "test"), (train, val, test), strict=True)
    }
    print(protocol, support, flush=True)
    rows = []
    for cols in (FEATURES, EXTENDED):
        x = train[cols].astype("float32")
        models = fit(x, y, cfg)
        models["lightgbm"] = boosted(x, y, cfg)
        for name, model in models.items():
            key = f"{name}-{len(cols)}"
            scores = model.predict_proba(val[cols].astype("float32"))[:, 1].astype(
                float
            )
            thresholds = {b: cutoff(scores, b) for b in BUDGETS}
            p = model.predict_proba(test[cols].astype("float32"))[:, 1].astype(float)
            for b, t in thresholds.items():
                alert = p >= t
                row = {
                    "model": key,
                    "budget": b,
                    "threshold": t,
                    "validation": float((scores >= t).mean()),
                    "test_fpr": float(alert[benign].mean()),
                    "all_recall": float(alert[~benign].mean()),
                    "known_recall": (
                        float(alert[known & ~benign].mean())
                        if (known & ~benign).any()
                        else None
                    ),
                    "known_precision": (
                        float((~benign)[alert & known].mean())
                        if (alert & known).any()
                        else None
                    ),
                }
                for family in sorted(set(labels) - {"BENIGN"}):
                    row[family] = float(alert[labels == family].mean())
                rows.append(row)
            print(key, flush=True)
    (out / "metrics.json").write_text(
        json.dumps(
            {"protocol": protocol, "support": support, "comparison": rows},
            indent=2,
            allow_nan=False,
        )
    )
    pd.DataFrame(rows).to_csv(out / "comparison.csv", index=False)
