import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from netguard.evaluation import importance, score
from netguard.features import features, target
from netguard.models import boosted
from netguard.split import chronological, unsw


def select_threshold(y: pd.Series, p: np.ndarray, goal: float) -> float:
    attacks = p[y.to_numpy() == 1]
    if not len(attacks) or not 0 < goal <= 1:
        raise ValueError("Need validation attacks and recall in (0,1]")
    return float(np.sort(attacks)[-int(np.ceil(goal * len(attacks)))])


def run_main(
    command: str, cfg: dict, df: pd.DataFrame, audit: dict, artifact: Path
) -> None:
    train, val, test = chronological(df)
    external = unsw(Path(cfg["unsw"]))
    x, y = features(train), target(train)
    if command == "train":
        artifact.parent.mkdir(exist_ok=True)
        bundle = {"config": cfg, "features": list(x)}
        for key in (["main", "common"] if external is not None else ["main"]):
            common = key == "common"
            model = boosted(features(train, common), y, cfg)
            p = model.predict_proba(features(val, common))[:, 1]
            bundle[key] = (model, select_threshold(target(val), p, cfg["recall"]))
        joblib.dump(bundle, artifact)
    else:
        bundle = joblib.load(artifact)
        if bundle["config"] != cfg or bundle["features"] != list(x):
            raise ValueError("Configuration or feature change requires retraining")
    model, t = bundle["main"]
    out = Path("reports") / datetime.now(UTC).strftime("main-%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print(out, flush=True)
    results = {
        "config": cfg,
        "audit": audit,
        "features": list(x),
        "weights": {str(k): len(y) / (2 * v) for k, v in y.value_counts().items()},
        "unsw": "Skipped, missing testing CSV",
    }
    lines = [
        "# LightGBM binary evaluation",
        f"Balanced weights. Trained Monday through Wednesday. Highest Thursday threshold reaching {cfg['recall']:.0%} recall was {t:.12g}. Frozen for Friday.",
        "",
        "|Day|Attack precision|Attack recall|Attack F1|Macro F1|PR-AUC|FPR|Batch µs/flow|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for day, part in [("Thursday", val), ("Friday", test)]:
        m = results[day] = score(
            model,
            features(part),
            target(part),
            cfg["recall"],
            out / f"{day}.png",
            t,
            part.Label,
        )
        a = m["classes"]["attack"]
        lines.append(
            f"|{day}|{a['precision']:.4f}|{a['recall']:.4f}|{a['f1-score']:.4f}|{m['classes']['macro avg']['f1-score']:.4f}|{m['pr_auc']:.4f}|{m['fpr']:.4f}|{m['batch_us_per_flow']:.3f}|"
        )
    lines.extend(["", "## Friday attack recall", ""])
    for family, row in results["Friday"]["family_recall"].items():
        lines.append(f"- {family} {row['recall']:.4%} of {row['support']:,} flows")
    if external is not None:
        if "common" not in bundle:
            raise ValueError("Retrain with UNSW present")
        common_model, ct = bundle["common"]
        for name, (xx, yy) in [
            ("common_friday", (features(test, True), target(test))),
            ("common_unsw", external),
        ]:
            results[name] = score(
                common_model, xx, yy, cfg["recall"], out / f"{name}.png", ct
            )
        drop = (
            results["common_friday"]["classes"]["macro avg"]["f1-score"]
            - results["common_unsw"]["classes"]["macro avg"]["f1-score"]
        )
        results["unsw"] = f"Common-feature macro-F1 drop {drop:.5f}"
    lines.extend(
        [
            "",
            "## Honest limitations",
            "DDoS performance may reflect similarity to Wednesday's DoS traffic. Thursday has very few attacks and a different family mix. Scores are uncalibrated. Live flow boundaries and payload accounting remain unverified. Batch latency excludes capture.",
            f"UNSW-NB15 — {results['unsw']}.",
            f"Permutation SHAP used {min(1000,len(test))} Friday flows and {min(200,len(train))} training background flows.",
        ]
    )
    results["shap"] = importance(
        model, x, features(test), cfg["seed"], out / "shap.png"
    )
    (out / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    (out / "report.md").write_text("\n".join(lines) + "\n")
