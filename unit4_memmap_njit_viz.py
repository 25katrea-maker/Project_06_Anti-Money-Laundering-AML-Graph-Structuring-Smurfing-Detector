"""Unit IV: memmap storage, cycle detection, HDF5 and plots."""
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from numba import njit

WIRE_DTYPE = np.dtype([("tx_id", "<u8"), ("src", "<u4"), ("dst", "<u4"),
                       ("amount", "<f8"), ("ts", "<i8")])  


def createWireStore(path, real, n_records, chunk=1_000_000, seed=0):
    """Write wires to a structured memmap in chunks."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_records = max(n_records, len(real))
    mm = np.memmap(path, dtype=WIRE_DTYPE, mode="w+", shape=(n_records,))
    mm[: len(real)] = real
    rng = np.random.default_rng(seed)
    for start in range(len(real), n_records, chunk):
        m = min(chunk, n_records - start)
        block = np.empty(m, dtype=WIRE_DTYPE)
        block["tx_id"] = np.arange(start, start + m)
        block["src"] = rng.integers(1_000_000, 11_000_000, m)
        block["dst"] = rng.integers(1_000_000, 11_000_000, m)
        block["amount"] = rng.lognormal(7.8, 0.9, m)
        block["ts"] = rng.integers(real["ts"].min(), real["ts"].max(), m)
        mm[start : start + m] = block
    mm.flush()
    del mm
    return path


def outOfCoreSubgraph(path, seeds, hops=3, chunk=1_000_000):
    """Expand a subgraph from seeds, reading one chunk at a time."""
    mm = np.memmap(path, dtype=WIRE_DTYPE, mode="r")
    nodes = np.unique(np.asarray(seeds, dtype=np.uint32))
    for _ in range(hops):
        found = []
        for start in range(0, len(mm), chunk):
            block = mm[start : start + chunk]
            hit = np.isin(block["src"], nodes) | np.isin(block["dst"], nodes)
            found.append(np.array(block[hit]))
        edges = np.concatenate(found)
        nodes = np.unique(np.concatenate([nodes, edges["src"], edges["dst"]]))
    return edges


@njit
def cycleKernel(src, dst, ts, head, order, window, max_len):
    """Iterative depth-first search for time-ordered cycles."""
    in_cycle = np.zeros(src.size, dtype=np.bool_)
    count = 0
    path = np.zeros(max_len, dtype=np.int64)    
    cursor = np.zeros(max_len, dtype=np.int64)  
    for first in order:
        origin = src[first]
        if dst[first] == origin:
            continue
        path[0] = first
        depth = 1
        cursor[1] = head[dst[first]]
        while depth > 0:
            last = path[depth - 1]
            node = dst[last]
            e = cursor[depth]
            if e >= head[node + 1]:
                depth -= 1                       
                continue
            cursor[depth] += 1
            if ts[e] <= ts[last] or ts[e] - ts[first] > window:
                continue
            if dst[e] == origin:
                count += 1
                in_cycle[e] = True
                for k in range(depth):
                    in_cycle[path[k]] = True
            elif depth + 1 < max_len:
                seen = False
                for k in range(depth):
                    if dst[path[k]] == dst[e]:
                        seen = True
                if not seen:
                    path[depth] = e
                    depth += 1
                    cursor[depth] = head[dst[e]]
    return count, in_cycle


def detectCycles(edges, window_sec=86400, max_len=5):
    
    """Return the cycle count and the wire ids involved."""
    if len(edges) == 0:
        return 0, np.empty(0, dtype=np.uint64)
    edges = edges[np.lexsort((edges["ts"], edges["src"]))]
    ids, inverse = np.unique(np.concatenate([edges["src"], edges["dst"]]), return_inverse=True)
    src, dst = np.split(inverse.astype(np.int64), 2)
    head = np.searchsorted(src, np.arange(len(ids) + 1))
    count, flag = cycleKernel(src, dst, edges["ts"].copy(), head,
                                np.argsort(edges["ts"], kind="stable"), window_sec, max_len)
    return count, edges["tx_id"][flag]


def saveHdf5(path, edges, cycle_ids):
    """Save the subgraph and cycle ids to HDF5."""
    with h5py.File(path, "w") as f:
        f.create_dataset("subgraph", data=edges, compression="gzip")
        f.create_dataset("cycle_tx_ids", data=cycle_ids)


def generatePlots(df, out_dir):
    """Save the jointplot and burst heatmap."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = df.assign(log_amount=np.log10(df["amount"]),
                     hour=df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60,
                     label=df["is_laundering"].map({0: "normal", 1: "laundering"}))
    grid = sns.jointplot(data=data, x="hour", y="log_amount", hue="label", s=12, alpha=0.6)
    grid.figure.suptitle("Wire amount vs. hour of day", y=1.02)
    grid.savefig(out / "jointplot.png", dpi=150)
    plt.close(grid.figure)

    bursts = df[df["fan_in_flag"] | df["fan_out_flag"]]
    table = (bursts.pivot_table(index=bursts["timestamp"].dt.dayofweek,
                                columns=bursts["timestamp"].dt.hour,
                                values="amount", aggfunc="count")
             .reindex(index=range(7), columns=range(24)).fillna(0))
    fig, ax = plt.subplots(figsize=(12, 4))
    image = ax.imshow(table, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(24))
    ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set(title="Network burst heatmap (flagged wires)", xlabel="Hour of day")
    fig.colorbar(image, ax=ax, label="Wires")
    fig.tight_layout()
    fig.savefig(out / "burst_heatmap.png", dpi=150)
    plt.close(fig)
