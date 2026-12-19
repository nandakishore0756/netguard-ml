from decimal import Decimal
from pathlib import Path

import pandas as pd

from netguard.data import load
from netguard.features import EXTENDED, features


def test_parity(tmp_path: Path) -> None:
    from unittest.mock import patch

    from scapy.config import conf

    with (
        patch("scapy.interfaces.NetworkInterfaceDict.reload"),
        patch.object(conf, "route_autoload", False),
        patch.object(conf, "route6_autoload", False),
    ):
        from scapy.layers.inet import IP, TCP, UDP
        from scapy.utils import wrpcap

        from netguard.replay import replay
    packets = []
    for i, (us, n) in enumerate([(0, 0), (10, 2), (30, 4), (60, 6)]):
        a, b = ("192.0.2.1", "192.0.2.2")[:: 1 if i % 2 == 0 else -1]
        pkt = IP(src=a, dst=b) / TCP(sport=10 + i % 2, dport=11 - i % 2) / bytes(n)
        pkt.time = Decimal(us) / 1000000
        packets.append(pkt)
    path = tmp_path / "flow.pcap"
    wrpcap(str(path), packets)
    expected = [60, 2, 2, 4, 8, 0, 4, 2, 6, 2, 8**0.5, 4, 8**0.5, 20, 10, 10, 30]
    pd.DataFrame([expected + ["BENIGN"]], columns=EXTENDED + ["Label"]).to_csv(
        tmp_path / "Monday-fixture.csv", index=False
    )
    train = load(tmp_path)[0][EXTENDED].astype("float32")
    pd.testing.assert_frame_equal(replay(path), train, check_exact=True)
    pd.testing.assert_frame_equal(features(replay(path)), features(train))
    single = IP(src=a, dst=b) / UDP() / bytes(3)
    wrpcap(str(path), [single])
    assert replay(path).values.tolist() == [
        [0, 1, 0, 3, 0, 3, 3, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0]
    ]
