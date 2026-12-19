from hashlib import sha256
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import Field

from netguard.features import EXTENDED, FEATURES

Flow = dict[
    str, Annotated[float, Field(strict=True, ge=0, le=1e15, allow_inf_nan=False)]
]
Batch = Annotated[list[Flow], Field(min_length=1, max_length=1024)]


def create_app(
    path: Path = Path("models/candidates/forest-9.joblib"), budget: float = 0.01
) -> FastAPI:
    bundle = joblib.load(path)
    model = bundle["model"]
    cols = bundle["columns"]
    # LightGBM normalizes spaces during fitting. Keep API field names unchanged.
    expected = (
        [s.replace(" ", "_") for s in cols]
        if bundle["name"].startswith("lightgbm-")
        else cols
    )
    if cols not in (FEATURES, EXTENDED) or list(model.feature_names_in_) != expected:
        raise ValueError("Model feature mismatch")
    version = sha256(path.read_bytes()).hexdigest()[:16]
    threshold = bundle["thresholds"][budget]
    app = FastAPI(title="netguard-ml", version=version)

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "version": version,
            "model": bundle["name"],
            "features": cols,
            "threshold": threshold,
            "validation_fpr_budget": budget,
        }

    @app.post("/predict")
    def predict(payload: Flow | Batch) -> dict:
        rows = payload if isinstance(payload, list) else [payload]
        if any(row.keys() != set(cols) for row in rows):
            raise HTTPException(422, detail={"required_features": cols})
        x = pd.DataFrame(rows, columns=cols, dtype="float32")
        scores = np.asarray(model.predict_proba(x)[:, 1], dtype=float)
        probabilities = bundle["calibrator"].predict(scores)
        return {
            "version": version,
            "threshold": threshold,
            "predictions": [
                {
                    "attack": bool(s >= threshold),
                    "raw_score": float(s),
                    "calibrated_probability": float(p),
                }
                for s, p in zip(scores, probabilities, strict=True)
            ],
        }

    return app
