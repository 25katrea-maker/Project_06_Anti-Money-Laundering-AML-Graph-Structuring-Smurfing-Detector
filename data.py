"""Synthetic wire data with planted laundering patterns."""
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

CORRIDORS = ["DOM-DOM", "US-AE", "US-HK", "US-CH"]
FIELDS = ["tx_id", "sender_acct", "receiver_acct", "amount", "timestamp", "corridor",
          "pattern", "is_laundering"]


def createSampleStreams(data_dir: Path, n_normal: int = 6000, seed: int = 42):
    """Write labelled synthetic wires to one JSONL and one CSV file."""
    rng = np.random.default_rng(seed)
    start = datetime(2026, 9, 1)
    minutes = 60 * 24 * 60  
    rows = []

    def add(src, dst, amount, ts, pattern, corridor_p=(0.7, 0.1, 0.1, 0.1)):
        """Append one wire record."""
        rows.append({
            "tx_id": f"TX{len(rows):06d}", "sender_acct": src, "receiver_acct": dst,
            "amount": round(float(amount), 2), "timestamp": ts.isoformat(timespec="seconds"),
            "corridor": str(rng.choice(CORRIDORS, p=corridor_p)),
            "pattern": pattern, "is_laundering": int(pattern != "normal"),
        })

    def when():
        """Pick a random timestamp."""
        return start + timedelta(minutes=int(rng.integers(0, minutes)))

    for _ in range(n_normal):
        a, b = rng.choice(400, size=2, replace=False)
        add(f"ACC_{a:04d}", f"ACC_{b:04d}", rng.lognormal(7.8, 0.9), when(), "normal")

    risky = (0.4, 0.2, 0.2, 0.2)
    for k in range(25):  
        for kind in ("fan_out", "fan_in"):
            t0 = when()
            for i in range(6):
                hub, leaf = f"HUB_{kind}_{k}", f"MULE_{kind}_{k}_{i}"
                src, dst = (hub, leaf) if kind == "fan_out" else (leaf, hub)
                add(src, dst, rng.uniform(8200, 9990),
                    t0 + timedelta(minutes=int(20 * i + rng.integers(0, 15))), kind, risky)
    for k in range(25):  
        t0, amount = when(), rng.uniform(12000, 30000)
        ring = [f"CYC_{k}_{i}" for i in range(int(rng.integers(3, 5)))]
        for i, src in enumerate(ring):
            add(src, ring[(i + 1) % len(ring)], amount * 0.98**i,
                t0 + timedelta(hours=i + 1), "cycle", risky)

    rows.sort(key=lambda r: r["timestamp"])
    data_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path, csv_path = data_dir / "wires_batch1.jsonl", data_dir / "wires_batch2.csv"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for r in rows[::2]:
            fh.write(json.dumps(r) + "\n")
        fh.write("{this is a corrupt record}\n")  
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows[1::2])
    return jsonl_path, csv_path
