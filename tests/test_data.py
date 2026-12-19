from pathlib import Path

from netguard.data import load, synthetic


def test_cleanup(tmp_path: Path) -> None:
    header = b" Fwd Header Length, Fwd Header Length, Flow Bytes/s, Label\n"
    row = b"2,2,4, Web Attack \x96 XSS \n"
    (tmp_path / "Monday-a.csv").write_bytes(
        header + row + b"1,1,inf,BENIGN\n1,1,-inf,BENIGN\n1,1,,BENIGN\n"
    )
    (tmp_path / "Friday-a.csv").write_bytes(header + row)
    df, a = load(tmp_path)
    assert a == {
        "raw": 5,
        "invalid": 3,
        "duplicates": 1,
        "kept": 1,
        "repeated_headers": 2,
    }
    assert df.columns.is_unique
    assert df.Label.tolist() == ["WEB ATTACK - XSS"]
    assert df.source.tolist() == ["Monday-a.csv"]


def test_demo(tmp_path: Path) -> None:
    synthetic(tmp_path)
    assert len(load(tmp_path)[0]) == 400
