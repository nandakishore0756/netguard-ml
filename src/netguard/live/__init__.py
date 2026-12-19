"""Experimental local capture and offline replay."""

import json
import logging
import subprocess
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from hashlib import sha256
from ipaddress import IPv4Address, IPv4Network
from logging.handlers import RotatingFileHandler
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from typing import Any

import joblib
import pandas as pd


def capture_command(iface: str, sudo: bool = False) -> list[str]:
    if (
        not iface
        or iface.lower() == "any"
        or iface.isnumeric()
        or not Path("/sys/class/net", iface).is_dir()
        or "/" in iface
        or iface in (".", "..")
        or iface.startswith("-")
    ):
        raise ValueError(
            "Experimental capture requires a named local interface, never any"
        )
    info = json.loads(
        subprocess.check_output(["ip", "-j", "-4", "addr", "show", "dev", iface])
    )
    hosts = [
        str(IPv4Address(a["local"]))
        for dev in info
        if dev["ifname"] == iface
        for a in dev["addr_info"]
    ]
    if not hosts:
        raise ValueError("No local IPv4 address on named interface")
    expr = "ip and (tcp or udp) and (" + " or ".join("host " + h for h in hosts) + ")"
    return (["sudo", "--"] if sudo else []) + [
        "/usr/bin/dumpcap",
        "-q",
        "-p",
        "-i",
        iface,
        "-s",
        "160",
        "-f",
        expr,
        "-F",
        "pcap",
        "-w",
        "-",
    ]


def events(stream: Any) -> Iterator[Any]:
    from scapy.utils import PcapReader

    from netguard.live.flows import decode

    with PcapReader(stream) as reader:
        for pkt in reader:
            p = decode(pkt)
            if p is not None:
                yield p


def capture(command: list[str]) -> Iterator[Any]:
    queue: Queue = Queue(maxsize=2048)
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:

        def read() -> None:
            try:
                for packet in events(proc.stdout):
                    queue.put(packet)
            except Exception as exc:  # noqa: BLE001 - re-raised in the consumer thread
                queue.put(exc)
            finally:
                queue.put(None)

        Thread(target=read, daemon=True).start()
        try:
            while True:
                try:
                    item = queue.get(timeout=1)
                except Empty:
                    yield time.time_ns() // 1000
                    continue
                if item is None:
                    if proc.wait():
                        raise RuntimeError("Capture helper failed")
                    return
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            if proc.poll() is None:
                proc.terminate()


class Alerts:
    def __init__(
        self, path: Path, limit: int = 60, max_bytes: int = 5_000_000, backups: int = 3
    ):
        if min(limit, max_bytes, backups) < 1:
            raise ValueError("Positive rate and rotation bounds required")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.handler = RotatingFileHandler(
            path, maxBytes=max_bytes, backupCount=backups, encoding="utf8"
        )
        self.limit = limit
        self.window = None
        self.count = self.dropped = 0

    def write(self, event: dict, clock: float) -> None:
        if self.window is None or clock - self.window >= 60:
            self.window = clock
            self.count = 0
        if self.count >= self.limit:
            self.dropped += 1
            return
        self.count += 1
        line = json.dumps(event, allow_nan=False, separators=(",", ":"))
        self.handler.handle(
            logging.LogRecord("netguard", logging.INFO, "", 0, line, (), None)
        )
        print(line, flush=True)


def run(args: Any) -> None:
    import sys

    from netguard.live.flows import flows, summarize

    live = args.command == "live"
    command = capture_command(args.iface, args.sudo_capture) if live else None
    path = Path("models/candidates") / f"{args.candidate}.joblib"
    bundle = joblib.load(path)
    version = sha256(path.read_bytes()).hexdigest()[:16]
    metadata = json.loads(path.with_suffix(".json").read_text())
    if metadata["version"] != version:
        raise ValueError("Friday metrics do not match artifact. Run netguard compare.")
    fpr = metadata["friday"][str(args.budget)]
    threshold = bundle["thresholds"][args.budget]
    mode = "experimental live" if live else "offline replay"
    print(
        f"{mode} | {args.candidate} | budget {args.budget:.2%} | measured Friday FPR {fpr:.4%} | threshold {threshold:.9g}",
        file=sys.stderr,
    )
    print(
        "Real-world precision will likely be far lower than the table because attacks are rare.",
        file=sys.stderr,
    )
    if live:
        print(
            f"Experimental live capture observes only your own machine's IPv4 traffic on {args.iface}.",
            file=sys.stderr,
            flush=True,
        )
    sink = Alerts(args.alerts, args.rate)
    total = 0
    try:
        source = capture(command) if live else events(str(args.pcap))
        for batch in flows(source):
            total += 1
            row = summarize(batch)
            x = pd.DataFrame([row], columns=bundle["columns"], dtype="float32")
            score = float(bundle["model"].predict_proba(x)[0, 1])
            if score < threshold:
                continue
            first = batch[0]
            end = batch[-1].us / 1e6
            event = {
                "timestamp": datetime.fromtimestamp(end, UTC).isoformat(),
                "mode": mode,
                "model": args.candidate,
                "version": version,
                "budget": args.budget,
                "threshold": threshold,
                "raw_score": score,
                "calibrated_score": float(bundle["calibrator"].predict([score])[0]),
                "flow": {
                    "src": str(IPv4Network((first.src[0], 24), strict=False)),
                    "dst": str(IPv4Network((first.dst[0], 24), strict=False)),
                    "protocol": first.protocol,
                    "packets": len(batch),
                    "payload_bytes": sum(p.length for p in batch),
                    "duration_us": row["Flow Duration"],
                },
            }
            sink.write(event, time.monotonic() if live else end)
    finally:
        sink.handler.close()
        print(
            f"{mode}: {total} flows scored, {sink.dropped} alerts rate-limited",
            file=sys.stderr,
        )
