from pathlib import Path

import pandas as pd

from netguard.data import DAYS
from netguard.features import COMMON


def chronological(df: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    parts = tuple(df.loc[df.day.isin(days)] for days in (DAYS[:3], DAYS[3:4], DAYS[4:]))
    if any(p.empty for p in parts) or sum(map(len, parts)) != len(df):
        raise ValueError(
            "Expected Monday–Wednesday training, Thursday validation and Friday test"
        )
    return parts


def unsw(folder: Path) -> tuple[pd.DataFrame, pd.Series] | None:
    paths = list(folder.glob("*testing-set.csv"))
    if not paths:
        print("Skipping UNSW-NB15: missing UNSW_NB15_testing-set.csv")
        return None
    df = pd.read_csv(paths[0])
    # Seconds to microseconds. UNSW source/destination approximate first/reverse.
    return pd.DataFrame(dict(zip(COMMON, [df.dur * 1e6, df.spkts, df.dpkts]))).astype(
        "float32"
    ), df.label.astype(int)
