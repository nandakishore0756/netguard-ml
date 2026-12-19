from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from netguard.evaluation import score
from netguard.evaluation.main import select_threshold


def test_validation_ties() -> None:
    y = pd.Series([1, 1, 1, 1, 0])
    assert select_threshold(y, np.array([0.1, 0.3, 0.3, 0.7, 0.9]), 0.5) == 0.3
    with pytest.raises(ValueError):
        select_threshold(y * 0, np.ones(5), 0.95)


def test_frozen_threshold(tmp_path: Path) -> None:
    class Fixed:
        def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
            return np.array([[0.4, 0.6], [0.3, 0.7], [0.2, 0.8]])

    m = score(
        Fixed(),
        pd.DataFrame({"x": [1, 2, 3]}),
        pd.Series([0, 1, 1]),
        0.95,
        tmp_path / "plot.png",
        0.8,
        pd.Series(["BENIGN", "BOT", "PORTSCAN"]),
    )
    assert m["matrix"] == [[1, 0], [1, 1]]
    assert m["threshold"] == 0.8
    assert m["family_recall"]["BOT"]["recall"] == 0
    assert m["family_recall"]["PORTSCAN"]["recall"] == 1
