"""Offline parity check for a single pre-segmented IPv4 TCP/UDP flow."""

from pathlib import Path

import pandas as pd
from scapy.utils import PcapReader

from netguard.features import EXTENDED


def replay(path: Path) -> pd.DataFrame:
    from netguard.live.flows import decode, flows, summarize

    with PcapReader(str(path)) as packets:
        groups = flows(p for pkt in packets if (p := decode(pkt)) is not None)
        batch = next(groups, None)
        if not batch or next(groups, None) is not None:
            raise ValueError("Expected one complete IPv4 TCP or UDP flow")
        return pd.DataFrame([summarize(batch)], columns=EXTENDED, dtype="float32")
