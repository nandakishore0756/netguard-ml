from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.isotonic import IsotonicRegression

from netguard.data import load, synthetic
from netguard.evaluation.budgets import cutoff
from netguard.features import features, target
from netguard.models import fit
from netguard.serving import create_app
from netguard.split import chronological


def test_api(tmp_path: Path) -> None:
    synthetic(tmp_path)
    train, val, test = chronological(load(tmp_path)[0])
    model = fit(
        features(train), target(train), {"seed": 42, "jobs": 1, "trees": 4, "depth": 4}
    )["forest"]
    scores = model.predict_proba(features(val))[:, 1]
    t = cutoff(scores[target(val) == 0], 0.01)
    cal = IsotonicRegression(out_of_bounds="clip").fit(scores, target(val))
    x = features(test).iloc[:3]
    obj = {
        "name": "demo",
        "model": model,
        "columns": list(x),
        "thresholds": {0.01: t, 0.05: 0.25},
        "calibrator": cal,
    }
    path = tmp_path / "model.joblib"
    joblib.dump(obj, path)
    client = TestClient(create_app(path))
    health = client.get("/health").json()
    assert TestClient(create_app(path, 0.05)).get("/health").json()["threshold"] == 0.25
    rows = x[x.columns[::-1]].to_dict("records")
    batch = client.post("/predict", json=rows).json()
    assert batch["version"] == health["version"]
    assert batch["threshold"] == t
    assert (
        client.post("/predict", json=rows[0]).json()["predictions"]
        == batch["predictions"][:1]
    )
    for result, p in zip(
        batch["predictions"], model.predict_proba(x)[:, 1], strict=True
    ):
        assert result["attack"] == (p >= t)
        assert result["calibrated_probability"] == cal.predict([p])[0]
    for bad in [[], {}, rows[0] | {"Label": 1}, rows[0] | {"Flow Duration": -1}]:
        assert client.post("/predict", json=bad).status_code == 422
    obj["columns"].reverse()
    joblib.dump(obj, path)
    with pytest.raises(ValueError):
        create_app(path)
