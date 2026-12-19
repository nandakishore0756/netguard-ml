from pathlib import Path

import pytest

from netguard.data import load, synthetic
from netguard.evaluation import score
from netguard.features import features, target
from netguard.models import fit
from netguard.split import chronological


def test_baselines(tmp_path: Path) -> None:
    synthetic(tmp_path)
    train, _, test = chronological(load(tmp_path)[0])
    models = fit(
        features(train), target(train), {"seed": 42, "trees": 4, "depth": 4, "jobs": 1}
    )
    for name, model in models.items():
        assert model[-1].class_weight == "balanced"
        x = features(test)
        with pytest.raises(ValueError):
            model.predict(x.iloc[:, ::-1])
        result = score(model, x, target(test), 0.95, tmp_path / f"{name}.png")
        assert sum(map(sum, result["matrix"])) == len(test)
        assert result["achieved_recall"] >= 0.95
