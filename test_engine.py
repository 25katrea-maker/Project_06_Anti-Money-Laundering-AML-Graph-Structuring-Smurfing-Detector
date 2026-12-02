from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from aml_engine import unit1 as u1
from aml_engine import unit3 as u3
from aml_engine import unit4_memmap_njit_viz as u4
from aml_engine.advanced import thresholdProximity
from aml_engine.rules import RuleAuditEngine, RuleFactory

START = datetime(2026, 1, 1)


def wire(i, src, dst, hours):
    return u1.WireTransfer(f"T{i}", src, dst, 9000.0, START + timedelta(hours=hours), "DOM-DOM")


def test_bad_record_raises():
    with pytest.raises(u1.InvalidWireRecordError):
        u1.WireTransfer.fromRecord({"tx_id": "1"})


def test_cycle_raises():
    net = u1.AccountNetwork()
    net.addTransfer(wire(1, "A", "B", 1))
    net.addTransfer(wire(2, "B", "C", 2))
    with pytest.raises(u1.CircularFlowDetectedError):
        net.addTransfer(wire(3, "C", "A", 3))


def test_old_cycle_ignored():
    net = u1.AccountNetwork()
    net.addTransfer(wire(1, "A", "B", 1))
    net.addTransfer(wire(2, "B", "A", 50))


def test_entity_link():
    resolver = u1.EntityResolver()
    resolver.link("A", "B")
    assert resolver.resolve("A") == resolver.resolve("B")


def test_njit_cycle():
    edges = np.zeros(3, dtype=u4.WIRE_DTYPE)
    edges["tx_id"], edges["src"] = [0, 1, 2], [0, 1, 2]
    edges["dst"], edges["ts"] = [1, 2, 0], [10, 20, 30]
    count, ids = u4.detectCycles(edges)
    assert count == 1 and sorted(ids) == [0, 1, 2]


def test_adjacency_adds_repeats():
    adj = u3.adjacencyMatrix(np.array([0, 0]), np.array([1, 1]), np.array([5.0, 7.0]), 2)
    assert adj[0, 1] == 12.0


def test_threshold_ufunc():
    scores = thresholdProximity(np.array([5000.0, 9000.0, 12000.0]), 10000.0)
    np.testing.assert_allclose(scores, [0.0, 0.5, 0.0])


def test_rules():
    df = pd.DataFrame({"tx_id": ["a"], "sender_acct": ["x"], "receiver_acct": ["y"],
                       "amount": [9000.0], "timestamp": [START], "fan_out_flag": [True],
                       "fan_in_flag": [False], "cycle_flag": [False], "ae_flag": [False]})
    assert RuleAuditEngine().audit(df)["rules_hit"].iloc[0] == 2
    with pytest.raises(ValueError):
        RuleFactory.create("unknown")
