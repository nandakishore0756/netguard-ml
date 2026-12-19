from pathlib import Path

import pytest

from netguard.data import load, synthetic
from netguard.features import FEATURES, features, target
from netguard.split import chronological, unsw


def test_contract(tmp_path: Path) -> None:
    synthetic(tmp_path)
    df, _ = load(tmp_path)
    df["Destination Port"] = target(df)
    train, val, test = chronological(df)
    assert set(train.day) == {"Monday", "Tuesday", "Wednesday"}
    assert set(val.day) == {"Thursday"} and set(test.day) == {"Friday"}
    assert list(features(df)) == FEATURES
    assert not set(FEATURES) & {"Label", "day", "source", "Destination Port"}
    assert set(target(df, True)) == {"BENIGN", "DOS HULK"}
    with pytest.raises(KeyError):
        features(df.drop(columns="Flow Duration"))
    assert unsw(tmp_path) is None
    (tmp_path / "UNSW_NB15_testing-set.csv").write_text(
        "dur,spkts,dpkts,label\n0.5,3,1,0\n"
    )
    assert unsw(tmp_path)[0].values.tolist() == [[500000, 3, 1]]
