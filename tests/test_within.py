from pathlib import Path

import pandas as pd
import pytest

from netguard.data import DAYS, load, synthetic
from netguard.evaluation.within import partition


def test_time_order(tmp_path: Path) -> None:
    synthetic(tmp_path, n=100)
    df = load(tmp_path)[0]
    times = pd.Series(
        pd.date_range("2017-07-03", periods=len(df), freq="s")[::-1].astype(str)
    )
    train, val, test = partition(df, times)
    assert set(val.Label) == {"BENIGN"}
    assert len(train) + len(val) + len(test) == len(df)
    early = pd.concat([train, val])
    assert early.index.is_unique and early.index.intersection(test.index).empty
    for day in DAYS:
        a = early[early.day == day]
        b = test[test.day == day]
        assert len(a) == 70 and len(b) == 30
        assert times.loc[a.index].max() < times.loc[b.index].min()
    with pytest.raises(ValueError):
        partition(df, times.iloc[1:])


def test_proxy_order(tmp_path: Path) -> None:
    synthetic(tmp_path, n=100)
    df = load(tmp_path)[0]
    df["source"] = "Friday-WorkingHours-Morning"
    df.loc[df.index % 100 < 20, "source"] = "Friday-WorkingHours-Afternoon-DDos"
    _, _, test = partition(df)
    assert test.source.str.endswith("DDos").sum() == 100
