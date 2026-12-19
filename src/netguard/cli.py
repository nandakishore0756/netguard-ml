import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd
import yaml

from netguard.data import load, synthetic
from netguard.evaluation import importance, score
from netguard.features import features, target
from netguard.models import fit
from netguard.split import chronological, unsw


def run(command: str, cfg: dict, df: pd.DataFrame, audit: dict, artifact: Path) -> None:
    train, val, test = chronological(df)
    x, y = features(train), target(train)
    external = unsw(Path(cfg["unsw"]))
    if command == "train":
        artifact.parent.mkdir(exist_ok=True)
        bundle = {
            "models": fit(x, y, cfg),
            "config": cfg,
            "common": (
                fit(features(train, True), y, cfg) if external is not None else None
            ),
        }
        joblib.dump(bundle, artifact)
    else:
        bundle = joblib.load(artifact)
        if bundle["config"] != cfg:
            raise ValueError("Configuration changed. Retrain first.")
    out = Path("reports") / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    results = {
        "config": cfg,
        "audit": audit,
        "weights": {str(k): len(y) / (2 * v) for k, v in y.value_counts().items()},
        "support": df.groupby(["day", "Label"], observed=True)
        .size()
        .unstack(fill_value=0)
        .to_dict(),
        "unsw": "skipped" if external is None else "available",
    }
    report = [
        "# Binary baseline evaluation",
        "Monday–Wednesday training, Thursday validation, Friday test. Attack threshold 0.5. Matrices use true rows and predicted columns, benign first.",
        "|Model|Day|Macro F1|PR area|FPR at target recall|Batch µs/flow|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, model in bundle["models"].items():
        metrics = results[name] = {}
        for day, part in [("Thursday", val), ("Friday", test)]:
            xx = features(part)
            m = metrics[day] = score(
                model, xx, target(part), cfg["recall"], out / f"{name}-{day}.png"
            )
            m["alert_fraction_by_label"] = (
                pd.Series(model.predict_proba(xx)[:, 1] >= 0.5, index=part.index)
                .groupby(part.Label, observed=True)
                .mean()
                .to_dict()
            )
            report.append(
                f"|{name}|{day}|{m['classes']['macro avg']['f1-score']:.4f}|{m.get('pr_auc',0):.4f}|{m.get('fpr',0):.4f}|{m['batch_us_per_flow']:.3f}|"
            )
        metrics["shap"] = importance(
            model, x, features(test), cfg["seed"], out / f"{name}-shap.png"
        )
        if external is not None:
            if not bundle["common"]:
                raise ValueError(
                    "Retrain with UNSW present to fit common-feature models"
                )
            for key, (xx, yy) in {
                "common_friday": (features(test, True), target(test)),
                "common_unsw": external,
            }.items():
                metrics[key] = score(
                    bundle["common"][name],
                    xx,
                    yy,
                    cfg["recall"],
                    out / f"{name}-{key}.png",
                )
            drop = (
                metrics["common_friday"]["classes"]["macro avg"]["f1-score"]
                - metrics["common_unsw"]["classes"]["macro avg"]["f1-score"]
            )
            metrics["macro_f1_drop"] = drop
            report.append(
                f"|{name} Friday minus UNSW|common features|{drop:.4f}|—|—|—|"
            )
    report.extend(
        [
            "",
            "## Honest limitations",
            f"UNSW-NB15 {results['unsw']}. Common features approximate direction and duration across exporters. Target recall {cfg['recall']} uses each split’s own ROC curve for diagnosis only. Batch latency excludes capture. SHAP estimates use up to 1000 Friday rows and 200 training background rows. See metrics.json for support, class weights, matrices and per-family alert fractions.",
            "Attack families change by day. Heartbleed occurs only in training and SQL injection and infiltration have tiny validation support in CIC. Deduplication changes prevalence and different records can still share model inputs. Scores are uncalibrated. No live performance has been measured.",
        ]
    )
    (out / "report.md").write_text("\n".join(report) + "\n")
    (out / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    print(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=["train", "evaluate", "serve", "compare", "within", "live", "replay"],
    )
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--model", choices=["baseline", "lightgbm"], default="baseline")
    parser.add_argument(
        "--candidate",
        choices=[
            f"{name}-{n}"
            for name in ("forest", "logistic", "lightgbm")
            for n in (9, 17)
        ],
        default="forest-9",
    )
    parser.add_argument(
        "--budget", type=float, choices=[0.001, 0.01, 0.05], default=0.01
    )
    parser.add_argument("--timestamps", type=Path)
    parser.add_argument("--session-order-proxy", action="store_true")
    parser.add_argument("--iface", help="Named interface for experimental live capture")
    parser.add_argument(
        "--sudo-capture",
        action="store_true",
        help="Run only the experimental dumpcap helper with sudo",
    )
    parser.add_argument("--pcap", type=Path)
    parser.add_argument("--alerts", type=Path, default=Path("logs/alerts.jsonl"))
    parser.add_argument(
        "--rate", type=int, default=60, help="Maximum alerts per 60-second window"
    )
    args = parser.parse_args()
    if args.command in ("live", "replay"):
        if args.command == "live" and (
            not args.iface or args.iface.lower() == "any" or args.pcap
        ):
            parser.error(
                "Experimental live capture requires --iface NAME and forbids any or --pcap"
            )
        if args.command == "replay" and (
            not args.pcap or args.iface or args.sudo_capture
        ):
            parser.error("Replay requires --pcap FILE and cannot capture")
        if args.rate < 1:
            parser.error("--rate must be positive")
        from netguard.live import run

        try:
            run(args)
        except KeyboardInterrupt:
            pass
        return
    if args.command == "serve":
        import uvicorn

        from netguard.serving import create_app

        uvicorn.run(
            create_app(
                Path("models/candidates") / f"{args.candidate}.joblib", args.budget
            ),
            host="127.0.0.1",
            port=8000,
        )
        return
    cfg = yaml.safe_load(args.config.read_text())
    if args.command == "within":
        from netguard.evaluation.within import benchmark

        if bool(args.timestamps) == args.session_order_proxy:
            parser.error(
                "Choose exactly one of --timestamps FILE or --session-order-proxy"
            )
        times = (
            pd.read_csv(args.timestamps, index_col="clean_index")["timestamp"]
            if args.timestamps
            else None
        )
        benchmark(load(Path(cfg["data"]))[0], cfg, times)
        return
    if args.command == "compare":
        from netguard.evaluation.budgets import experiment

        experiment(cfg)
        return
    if args.demo:
        cfg.update(data="data/demo", unsw="data/demo/unused", trees=8)
        if not Path(cfg["data"]).exists():
            synthetic(Path(cfg["data"]), cfg["seed"])
    if args.model == "lightgbm":
        from netguard.evaluation.main import run_main

        return run_main(
            args.command,
            cfg,
            *load(Path(cfg["data"])),
            Path("models/demo-main.joblib" if args.demo else "models/lightgbm.joblib"),
        )
    run(
        args.command,
        cfg,
        *load(Path(cfg["data"])),
        Path("models/demo.joblib" if args.demo else "models/baseline.joblib"),
    )
