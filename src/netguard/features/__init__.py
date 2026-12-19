import numpy as np
import pandas as pd

# Allowlist excludes ports/IPs (service and host shortcuts), timestamps,
# filenames and day (attack schedule), TCP windows (OS fingerprints),
# duplicated subflow counters and unstable rates. Direction starts at first packet.
COMMON = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets"]
LENGTHS = ["Total Length of Fwd Packets", "Total Length of Bwd Packets"]
FEATURES = (
    COMMON
    + LENGTHS
    + [
        f"{side} Packet Length {stat}"
        for side in ("Fwd", "Bwd")
        for stat in ("Min", "Max")
    ]
)


def features(df: pd.DataFrame, common: bool = False) -> pd.DataFrame:
    x = df.loc[:, COMMON if common else FEATURES].astype("float32")
    if not np.isfinite(x).all().all():
        raise ValueError("Nonfinite features")
    return x


def target(df: pd.DataFrame, multiclass: bool = False) -> pd.Series:
    y = df.Label.astype(str)
    return y if multiclass else y.ne("BENIGN").astype(int)


EXTENDED = (
    FEATURES
    + [
        f"{side} Packet Length {stat}"
        for side in ("Fwd", "Bwd")
        for stat in ("Mean", "Std")
    ]
    + [f"Flow IAT {stat}" for stat in ("Mean", "Std", "Min", "Max")]
)
