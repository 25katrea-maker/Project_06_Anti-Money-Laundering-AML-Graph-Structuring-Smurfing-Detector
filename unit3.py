"""Unit III: vectorised NumPy and a Numba gufunc."""
import numpy as np
from numba import float64, guvectorize
from numpy.lib.stride_tricks import sliding_window_view


def adjacencyMatrix(src, dst, amount, n):
    """Build the amount-weighted adjacency matrix."""
    adj = np.zeros((n, n))
    np.add.at(adj, (src, dst), amount)
    return adj


def pairwiseVelocity(src, dst, amount, ts_sec, window_sec=86400):
    """Money per hour flowing between chained wire pairs."""
    dt = np.subtract.outer(ts_sec, ts_sec).T          
    chained = np.equal.outer(dst, src) & (dt > 0) & (dt <= window_sec)
    moved = np.minimum.outer(amount, amount)
    return np.divide(moved * 3600.0, dt, out=np.zeros(dt.shape), where=chained)


def rollingBurstWindows(src, ts_sec, amount, size=4, max_span_sec=21600):
    """Strided windows over each sender's consecutive wires."""
    order = np.lexsort((ts_sec, src))
    s, t, a = (sliding_window_view(x[order], size) for x in (src, ts_sec, amount))
    valid = (s[:, 0] == s[:, -1]) & (t[:, -1] - t[:, 0] <= max_span_sec)
    return s[valid, 0], a[valid].sum(axis=1)


def blockDiagonalSubgraphs(adj, split):
    """Reassemble two communities as a block-diagonal matrix."""
    top, bottom = np.vsplit(adj, [split])
    a, b = top[:, :split], bottom[:, split:]
    return np.block([[a, np.zeros((len(a), len(b)))], [np.zeros((len(b), len(a))), b]])


@guvectorize([(float64[:, :], float64, float64[:])], "(n,n),()->(n)", nopython=True)
def pagerankGufunc(adj, damping, rank):
    """Weighted PageRank centrality."""
    n = adj.shape[0]
    out = np.zeros(n)
    for i in range(n):
        for j in range(n):
            out[i] += adj[i, j]
    rank[:] = 1.0 / n
    for _ in range(50):
        dangling = 0.0
        for i in range(n):
            if out[i] == 0.0:
                dangling += rank[i]
        new = np.full(n, (1.0 - damping) / n + damping * dangling / n)
        for i in range(n):
            if out[i] > 0.0:
                for j in range(n):
                    new[j] += damping * rank[i] * adj[i, j] / out[i]
        rank[:] = new
