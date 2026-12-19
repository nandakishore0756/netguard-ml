"""Bounded, bidirectional IPv4 flow assembly for experimental capture and replay."""

from collections import OrderedDict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import scapy.layers.l2  # noqa: F401 - register Ethernet and Linux cooked capture formats
from scapy.layers.inet import IP, TCP, UDP

Endpoint = tuple[str, int]


@dataclass(frozen=True)
class Packet:
    us: int
    src: Endpoint
    dst: Endpoint
    protocol: int
    length: int
    close: bool = False


def decode(pkt: Any) -> Packet | None:
    ip = pkt.getlayer(IP)
    if ip is None or ip.frag or ip.flags.MF:
        return None
    segment = ip.payload
    if not isinstance(segment, (TCP, UDP)):
        return None
    tcp = isinstance(segment, TCP)
    header = 4 * segment.dataofs if tcp else 8
    size = ip.len - 4 * ip.ihl - header
    if size < 0 or (tcp and header < 20):
        return None
    return Packet(
        int(pkt.time * 1000000),
        (ip.src, segment.sport),
        (ip.dst, segment.dport),
        ip.proto,
        size,
        bool(tcp and int(segment.flags) & 5),
    )


def summarize(packets: list[Packet]) -> dict:
    first = packets[0]
    sizes = [[], []]
    for p in packets:
        sizes[int(p.src != first.src)].append(p.length)
    row = {
        "Flow Duration": packets[-1].us - first.us,
        "Total Fwd Packets": len(sizes[0]),
        "Total Backward Packets": len(sizes[1]),
    }
    for side, values in zip(("Fwd", "Bwd"), sizes, strict=True):
        row[f"Total Length of {side} Packets"] = sum(values)
        stats(row, f"{side} Packet Length", values)
    stats(row, "Flow IAT", np.diff([p.us for p in packets]).tolist())
    return row


def flows(
    events: Iterable[Packet | int],
    idle: int = 15_000_000,
    capacity: int = 4096,
    max_packets: int = 512,
) -> Iterator[list[Packet]]:
    """Integer events are idle-clock ticks. Never retain packet bodies."""
    active: OrderedDict[tuple, list[Packet]] = OrderedDict()
    for event in events:
        now = event if isinstance(event, int) else event.us
        while active and now - next(iter(active.values()))[-1].us >= idle:
            yield active.popitem(last=False)[1]
        if isinstance(event, int):
            continue
        key = (event.protocol, *sorted((event.src, event.dst)))
        batch = active.pop(key, [])
        if batch and (now < batch[-1].us or now - batch[0].us >= 120_000_000):
            yield batch
            batch = []
        batch.append(event)
        if event.close or len(batch) >= max_packets:
            yield batch
        else:
            if len(active) >= capacity:
                yield active.popitem(last=False)[1]
            active[key] = batch
    yield from active.values()


def stats(row: dict, key: str, values: list[int]) -> None:
    v = values or [0]
    row.update(
        {
            f"{key} Min": min(v),
            f"{key} Max": max(v),
            f"{key} Mean": np.mean(v),
            f"{key} Std": np.std(v, ddof=1) if len(v) > 1 else 0,
        }
    )
