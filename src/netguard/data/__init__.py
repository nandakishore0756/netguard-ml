from pathlib import Path

import numpy as np
import pandas as pd

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]


def normalize(value: str) -> str:
    label = " ".join(value.upper().split())
    if label.startswith("WEB ATTACK"):
        for suffix in ("BRUTE FORCE", "XSS", "SQL INJECTION"):
            if label.endswith(suffix):
                return "WEB ATTACK - " + suffix
    return label


def load(folder: Path) -> tuple[pd.DataFrame, dict]:
    paths = sorted(
        folder.glob("*.csv"), key=lambda p: (DAYS.index(p.name.split("-")[0]), p.name)
    )
    if not paths:
        raise FileNotFoundError(f"No CIC CSVs in {folder}")
    frames = []
    audit = {"raw": 0, "invalid": 0, "repeated_headers": 0}
    for path in paths:
        df = pd.read_csv(path, encoding_errors="replace")
        df.columns = df.columns.str.strip().str.replace(
            r"^Fwd Header Length\.1$", "Fwd Header Length", regex=True
        )
        repeated = df.columns.duplicated()
        audit["repeated_headers"] += int(repeated.sum())
        df = df.loc[:, ~repeated].copy()
        if frames and set(df.columns) != set(frames[0].columns) - {"day", "source"}:
            raise ValueError(f"Inconsistent schema: {path}")
        audit["raw"] += len(df)
        labels = df.pop("Label").astype("string").str.strip().replace("", pd.NA)
        for col in df:
            if not pd.api.types.is_numeric_dtype(df[col]):
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.replace([np.inf, -np.inf], np.nan)
        df["Label"] = labels.map(normalize, na_action="ignore")
        df = df.dropna()
        audit["invalid"] += len(labels) - len(df)
        for col in df.select_dtypes("integer"):
            df[col] = pd.to_numeric(df[col], downcast="integer")
        df["source"] = path.name
        df["day"] = path.name.split("-")[0]
        frames.append(df)
    merged = pd.concat(frames, ignore_index=True)
    frames.clear()
    for col in ("Label", "day", "source"):
        merged[col] = merged[col].astype("category")
    # Keep earliest occurrence before narrowing floats so rounding cannot merge rows.
    keys = merged.columns.drop(["day", "source"])
    clean = merged.drop_duplicates(subset=list(keys), ignore_index=True)
    audit["duplicates"] = len(merged) - len(clean)
    audit["kept"] = len(clean)
    return clean.astype({c: "float32" for c in clean.select_dtypes("float64")}), audit


def synthetic(folder: Path, seed: int = 42, n: int = 80) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for day in DAYS:
        attack = rng.random(n) < 0.25
        pd.DataFrame(
            {
                " Flow Duration": rng.integers(1, 100000, n),
                "Total Fwd Packets": rng.poisson(3 + attack * 4) + 1,
                " Total Backward Packets": rng.poisson(2, n),
                **{
                    f"Total Length of {side} Packets": rng.integers(1000, 5000, n)
                    for side in ("Fwd", "Bwd")
                },
                **{
                    f"{side} Packet Length {stat}": rng.integers(low, low + 100, n)
                    for side in ("Fwd", "Bwd")
                    for stat, low in (("Min", 0), ("Max", 900))
                },
                "Flow Bytes/s": rng.random(n),
                " Label": np.where(attack, "DoS Hulk", "BENIGN"),
            }
        ).to_csv(folder / f"{day}-demo.csv", index=False, mode="x")
