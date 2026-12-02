"""Unit I: network model, exceptions, streaming and Pandas chains."""
import csv
import heapq
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd


class AMLError(Exception):
    """Base class for engine errors."""


class InvalidWireRecordError(AMLError):
    """A raw record is missing fields or has bad values."""


class CircularFlowDetectedError(AMLError):
    

    """Funds returned to their origin within the time window."""
    def __init__(self, cycle: list[str], window_hours: float):
        """Set up the object state."""
        self.cycle = cycle
        super().__init__(f"Circular flow {' -> '.join(cycle)} within {window_hours:.0f}h")


@dataclass(frozen=True)
class WireTransfer:
    """One validated, immutable wire transfer."""
    tx_id: str
    sender_acct: str
    receiver_acct: str
    amount: float
    timestamp: datetime
    corridor: str
    pattern: str = "normal"
    is_laundering: int = 0

    @classmethod
    def fromRecord(cls, rec: dict) -> "WireTransfer":
        """Validate a raw record and build a WireTransfer."""
        try:
            tx = cls(
                str(rec["tx_id"]), str(rec["sender_acct"]).strip().upper(),
                str(rec["receiver_acct"]).strip().upper(), float(rec["amount"]),
                datetime.fromisoformat(rec["timestamp"]), str(rec["corridor"]),
                str(rec.get("pattern", "normal")), int(rec.get("is_laundering", 0)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidWireRecordError(f"Bad record: {rec}") from exc
        if tx.amount <= 0:
            raise InvalidWireRecordError(f"Non-positive amount in {tx.tx_id}")
        return tx


class EntityResolver:
    

    """Union-find that merges accounts sharing an identifier."""
    def __init__(self):
        """Set up the object state."""
        self._parent: dict[str, str] = {}

    def resolve(self, key: str) -> str:
        """Return the representative entity of an account."""
        self._parent.setdefault(key, key)
        while self._parent[key] != key:
            self._parent[key] = self._parent[self._parent[key]]
            key = self._parent[key]
        return key

    def link(self, a: str, b: str) -> None:
        """Merge the entities of two accounts."""
        self._parent[self.resolve(b)] = self.resolve(a)


class AccountNetwork:
    

    """Directed transfer network with online cycle detection."""
    def __init__(self, resolver: EntityResolver | None = None):
        """Set up the object state."""
        self.resolver = resolver or EntityResolver()
        self.outbound: dict[str, list[tuple[str, datetime]]] = {}
        self.transactions: list[WireTransfer] = []

    def findPath(self, node, target, earliest, latest, path):
        """Depth-first search for a time-ordered path to the target."""
        if node == target:
            return path
        if len(path) >= 5:
            return None
        for nxt, ts in self.outbound.get(node, []):
            if earliest < ts < latest and nxt not in path:
                found = self.findPath(nxt, target, ts, latest, path + [nxt])
                if found:
                    return found
        return None

    def addTransfer(self, tx: WireTransfer, window_hours: float = 24.0) -> None:
        
        """Add a wire and raise if it closes a cycle."""
        src = self.resolver.resolve(tx.sender_acct)
        dst = self.resolver.resolve(tx.receiver_acct)
        self.transactions.append(tx)
        self.outbound.setdefault(src, []).append((dst, tx.timestamp))
        if src == dst:
            return
        path = self.findPath(dst, src, tx.timestamp - timedelta(hours=window_hours),
                               tx.timestamp, [dst])
        if path:
            raise CircularFlowDetectedError([src] + path, window_hours)

    def toDataframe(self) -> pd.DataFrame:
        """Return all wires, with entity ids, as a DataFrame."""
        return pd.DataFrame([vars(t) for t in self.transactions]).assign(
            sender_entity=lambda d: d["sender_acct"].map(self.resolver.resolve),
            receiver_entity=lambda d: d["receiver_acct"].map(self.resolver.resolve),
        )


def readFile(path: Path, errors: list[str]):
    """Yield valid wires from a file and log bad rows."""
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = fh if path.suffix == ".jsonl" else csv.DictReader(fh)
        for row in rows:
            try:
                record = json.loads(row) if path.suffix == ".jsonl" else row
                yield WireTransfer.fromRecord(record)
            except (json.JSONDecodeError, InvalidWireRecordError) as exc:
                errors.append(f"{path.name}: {exc}")


def streamWireFiles(paths, errors: list[str]):
    
    """Lazily merge time-sorted files into one stream."""
    for p in map(Path, paths):
        if not p.is_file():
            raise AMLError(f"Input file not found: {p}")
        if p.suffix not in (".jsonl", ".csv"):
            raise AMLError(f"Unsupported file type: {p.name}")
    return heapq.merge(*(readFile(Path(p), errors) for p in paths),
                       key=lambda t: t.timestamp)


def detectFanBursts(df: pd.DataFrame, window: str = "6h", min_parties: int = 4) -> pd.DataFrame:
    
    """Flag fan-in and fan-out bursts in a rolling window."""
    def side(data, account, other, prefix):
        """Compute rolling counts for senders or receivers."""
        ordered = data.sort_values([account, "timestamp"], kind="stable")
        codes = ordered.assign(code=lambda d: pd.factorize(d[other])[0])
        roll = codes.set_index("timestamp").groupby(account, sort=True)["code"].rolling(window)
        return data.assign(**{
            f"{prefix}_count": pd.Series(roll.count().to_numpy(), index=ordered.index),
            f"{prefix}_parties": pd.Series(
                roll.apply(lambda a: len(set(a)), raw=True).to_numpy(), index=ordered.index),
        })

    return (
        df.assign(timestamp=lambda d: pd.to_datetime(d["timestamp"]))
        .sort_values("timestamp", kind="stable")
        .reset_index(drop=True)
        .pipe(side, "sender_acct", "receiver_acct", "out")
        .pipe(side, "receiver_acct", "sender_acct", "in")
        .assign(
            fan_out_flag=lambda d: d["out_parties"] >= min_parties,
            fan_in_flag=lambda d: d["in_parties"] >= min_parties,
        )
    )
