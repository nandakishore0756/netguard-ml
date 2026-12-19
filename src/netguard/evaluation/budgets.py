from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from netguard.features import EXTENDED, FEATURES, target
from netguard.models import boosted, fit
from netguard.split import chronological

BUDGETS = (0.001, 0.01, 0.05)


def cutoff(benign: np.ndarray, budget: float) -> float:
    """Exclude all ties at the first disallowed rank under >= decisions."""
    if not len(benign) or not 0 <= budget < 1 or not np.isfinite(benign).all():
        raise ValueError("Invalid benign scores or budget")
    rank = int(len(benign) * budget)
    return float(np.nextafter(np.sort(benign.astype(float))[-rank - 1], np.inf))


def freeze(df: pd.DataFrame, cfg: dict, out: Path) -> None:
    train, val, _ = chronological(df)
    y = target(train)
    labels = target(val)
    out.mkdir(parents=True, exist_ok=True)
    for cols in (FEATURES, EXTENDED):
        x = train[cols].astype("float32")
        models = fit(x, y, cfg)
        models["lightgbm"] = boosted(x, y, cfg)
        for name, model in models.items():
            key = f"{name}-{len(cols)}"
            p = model.predict_proba(val[cols].astype("float32"))[:, 1].astype(float)
            benign = p[labels == 0]
            thresholds = {b: cutoff(benign, b) for b in BUDGETS}
            cal = IsotonicRegression(out_of_bounds="clip").fit(p, labels)
            joblib.dump(
                {
                    "name": key,
                    "model": model,
                    "columns": cols,
                    "calibrator": cal,
                    "thresholds": thresholds,
                    "validation_fpr": {
                        b: float((benign >= t).mean()) for b, t in thresholds.items()
                    },
                },
                out / f"{key}.joblib",
            )
            print(key, thresholds, flush=True)


def save_measurements(directory: Path, rows: list[dict]) -> None:
    import json
    from hashlib import sha256

    for name in sorted({r["model"] for r in rows}):
        path = directory / f"{name}.joblib"
        data = {
            "version": sha256(path.read_bytes()).hexdigest()[:16],
            "friday": {
                str(r["budget"]): r["friday"] for r in rows if r["model"] == name
            },
        }
        path.with_suffix(".json").write_text(json.dumps(data, indent=2))


def compare(df: pd.DataFrame, candidates: Path, out: Path) -> None:
    import json
    import shutil

    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import brier_score_loss

    test = df.loc[df.day == "Friday"]
    y = target(test)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    errors = {}
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharex=True, sharey=True)
    for ax, path in zip(axes.flat, sorted(candidates.glob("*.joblib")), strict=True):
        obj = joblib.load(path)
        name = obj["name"]
        p = (
            obj["model"]
            .predict_proba(test[obj["columns"]].astype("float32"))[:, 1]
            .astype(float)
        )
        calibrated = obj["calibrator"].predict(p)
        errors[name] = {}
        for label, s in [("raw", p), ("isotonic", calibrated)]:
            errors[name][label] = float(brier_score_loss(y, s))
            rate, mean = calibration_curve(y, s, n_bins=12, strategy="uniform")
            ax.plot(mean, rate, "o-", label=label)
        ax.plot([0, 1], [0, 1], "k--")
        ax.set_title(name)
        ax.legend()
        for b, t in obj["thresholds"].items():
            alert = p >= t
            row = {
                "model": name,
                "budget": b,
                "threshold": t,
                "validation": obj["validation_fpr"][b],
                "friday": float(alert[y == 0].mean()),
                "recall": float(alert[y == 1].mean()),
                "precision": float(y[alert].mean()) if alert.any() else 0.0,
            }
            for family in ("DDOS", "PORTSCAN", "BOT"):
                mask = test.Label == family
                row[family] = float(alert[mask].mean()) if mask.any() else None
            rows.append(row)
    fig.supxlabel("Mean predicted probability")
    fig.supylabel("Observed attack fraction")
    fig.tight_layout()
    fig.savefig(out / "reliability.png")
    plt.close(fig)
    save_measurements(candidates, rows)
    primary = [r for r in rows if r["budget"] == 0.01]
    eligible = [r for r in primary if r["friday"] <= 0.01]
    best = (
        max(eligible, key=lambda r: (r["recall"], r["precision"]))
        if eligible
        else min(primary, key=lambda r: r["friday"])
    )
    winner = best["model"]
    shutil.copyfile(
        candidates / f"{winner}.joblib", candidates.parent / "selected.joblib"
    )
    (out / "metrics.json").write_text(
        json.dumps(
            {"selected": winner, "comparison": rows, "brier": errors},
            indent=2,
            allow_nan=False,
        )
    )
    table = pd.DataFrame(rows).sort_values(["budget", "model"])
    table.to_csv(out / "comparison.csv", index=False)
    print(table.to_string(index=False), winner, errors)


def experiment(config: dict) -> None:
    from netguard.data import load
    from netguard.split import unsw

    data, _ = load(Path(config["data"]))
    directory = Path("models/candidates")
    freeze(data, config, directory)
    compare(data, directory, Path("reports/budgets"))
    if unsw(Path(config["unsw"])) is not None:
        print("Use the common-feature evaluation for UNSW-NB15.")
