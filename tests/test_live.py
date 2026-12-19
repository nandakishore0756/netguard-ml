import json
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import joblib
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.isotonic import IsotonicRegression

from netguard.evaluation.budgets import save_measurements
from netguard.features import FEATURES
from netguard.live import Alerts, capture_command, run


def test_interface_guard() -> None:
    for bad in ("", "any", "ANY", "1", "../lo", "-i"):
        with pytest.raises(ValueError):
            capture_command(bad)
    with (
        patch("pathlib.Path.is_dir", return_value=True),
        patch(
            "subprocess.check_output",
            return_value=b'[{"ifname":"eth0","addr_info":[{"local":"192.0.2.7"}]}]',
        ),
    ):
        cmd = capture_command("eth0", True)
        assert cmd[:3] == ["sudo", "--", "/usr/bin/dumpcap"]
        assert "-p" in cmd and cmd[cmd.index("-i") + 1] == "eth0"
        assert "host 192.0.2.7" in cmd[cmd.index("-f") + 1]


def test_limits(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    sink = Alerts(path, limit=1, max_bytes=50, backups=2)
    for i in range(10):
        for _ in range(2):
            sink.write({"value": "x" * 20}, i * 60)
    sink.handler.close()
    assert sink.dropped == 10
    assert len(list(tmp_path.iterdir())) == 3
    assert all(p.stat().st_size <= 50 for p in tmp_path.iterdir())


def test_replay_alert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    from scapy.config import conf

    with (
        patch("scapy.interfaces.NetworkInterfaceDict.reload"),
        patch.object(conf, "route_autoload", False),
        patch.object(conf, "route6_autoload", False),
    ):
        from scapy.layers.inet import IP, UDP
        from scapy.layers.l2 import Ether
        from scapy.utils import wrpcap

        from netguard.live.flows import Packet, flows
    one = Packet(1, ("192.0.2.1", 1), ("192.0.2.2", 2), 17, 3)
    assert list(flows([one, 20_000_000, one])) == [[one], [one]]
    monkeypatch.chdir(tmp_path)
    directory = Path("models/candidates")
    directory.mkdir(parents=True)
    model = DummyClassifier(strategy="constant", constant=1).fit(
        pd.DataFrame([[0] * 9, [1] * 9], columns=FEATURES), [0, 1]
    )
    cal = IsotonicRegression().fit([0.0, 1.0], [0.0, 0.8])
    joblib.dump(
        {
            "model": model,
            "columns": FEATURES,
            "thresholds": {0.01: 0.5},
            "calibrator": cal,
        },
        directory / "demo.joblib",
    )
    save_measurements(directory, [{"model": "demo", "budget": 0.01, "friday": 0.012}])
    pkt = IP(src="192.0.2.7", dst="198.51.100.8") / UDP() / b"private-payload"
    pkt = Ether(src="02:00:00:00:00:01", dst="02:00:00:00:00:02") / pkt
    pkt.time = 1700000000
    wrpcap("demo.pcap", [pkt])
    from netguard.live import capture

    captured = list(capture(["cat", "demo.pcap"]))
    assert len(captured) == 1 and captured[0].length == 15
    args = Namespace(
        command="replay",
        pcap=Path("demo.pcap"),
        alerts=Path("alerts.jsonl"),
        rate=1,
        budget=0.01,
        candidate="demo",
    )
    run(args)
    raw = args.alerts.read_text()
    event = json.loads(raw)
    assert event["calibrated_score"] == 0.8 and event["model"] == "demo"
    assert event["threshold"] == 0.5 and event["budget"] == 0.01
    assert "192.0.2.7" not in raw and "private-payload" not in raw
    assert event["flow"]["src"] == "192.0.2.0/24"
    assert "1.2000%" in capsys.readouterr().err
