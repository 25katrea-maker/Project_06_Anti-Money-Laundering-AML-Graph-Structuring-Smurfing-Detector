"""Runs all five units end to end."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from .advanced import runExtras
from . import unit1 as u1
from . import unit2 as u2
from . import unit3 as u3
from . import unit4_memmap_njit_viz as u4
from . import unit5 as u5
from .data import createSampleStreams
from .rules import RuleAuditEngine


def main(argv=None):
    """Run the full pipeline."""
    parser = argparse.ArgumentParser(description="AML structuring and smurfing detector")
    parser.add_argument("--records", type=int, default=1_000_000,
                        help="memmap size; use 50000000 for the full run (1.6 GB)")
    parser.add_argument("--out", type=Path, default=Path("artifacts_run"))
    args = parser.parse_args(argv)
    out = args.out

    
    files = createSampleStreams(out / "streams")
    network, errors, cycle_alerts = u1.AccountNetwork(), [], 0
    
    network.resolver.link("HUB_FAN_OUT_0", "HUB_FAN_OUT_1")
    for tx in u1.streamWireFiles(files, errors):
        try:
            network.addTransfer(tx)
        except u1.CircularFlowDetectedError:
            cycle_alerts += 1
    df = u1.detectFanBursts(network.toDataframe())
    print(f"[Unit I]   wires={len(df)} entities={pd.concat([df.sender_entity, df.receiver_entity]).nunique()} rejected={len(errors)} cycle_alerts={cycle_alerts} "
          f"fan_out={df.fan_out_flag.sum()} fan_in={df.fan_in_flag.sum()}")

    
    feats = u2.buildFeatures(df)
    train, test = u2.timeSplit(feats)
    train = train[train["pattern"] != "cycle"]
    known = test[test["pattern"] != "cycle"]
    _, X_train, X_test, logit = u2.fitRareEventLogit(train, known)
    _, ens = u2.fitEnsemble(X_train, train["is_laundering"], X_test, known["is_laundering"])
    print(f"[Unit II]  logit ROC={logit['roc_auc']:.3f} PR={logit['pr_auc']:.3f} | "
          f"ensemble ROC={ens['roc_auc']:.3f} PR={ens['pr_auc']:.3f} (test set, known patterns)")

    
    accounts = pd.Index(pd.concat([df.sender_acct, df.receiver_acct]).unique())
    src = accounts.get_indexer(df.sender_acct)
    dst = accounts.get_indexer(df.receiver_acct)
    ts = df.timestamp.to_numpy().astype("datetime64[s]").astype(np.int64)
    amount = df.amount.to_numpy()
    adj = u3.adjacencyMatrix(src, dst, amount, len(accounts))
    velocity = u3.pairwiseVelocity(src[:2000], dst[:2000], amount[:2000], ts[:2000])
    burst_src, _ = u3.rollingBurstWindows(src, ts, amount)
    blocks = u3.blockDiagonalSubgraphs(adj, len(accounts) // 2)
    rank = u3.pagerankGufunc(adj, 0.85)
    print(f"[Unit III] adjacency={adj.shape} velocity_pairs={np.count_nonzero(velocity)} "
          f"burst_windows={len(burst_src)} block={blocks.shape} top_account={accounts[rank.argmax()]}")

    
    real = np.zeros(len(df), dtype=u4.WIRE_DTYPE)
    real["tx_id"], real["src"], real["dst"] = np.arange(len(df)), src, dst
    real["amount"], real["ts"] = amount, ts
    store = u4.createWireStore(out / "wires.dat", real, args.records)
    seeds = np.unique(src[df.fan_out_flag | df.fan_in_flag | (df.amount > 12000)])
    edges = u4.outOfCoreSubgraph(store, seeds, hops=3)
    n_cycles, cycle_ids = u4.detectCycles(edges)
    u4.saveHdf5(out / "subgraph.h5", edges, cycle_ids)
    df["cycle_flag"] = np.isin(np.arange(len(df)), cycle_ids)
    u4.generatePlots(df, out / "plots")
    print(f"[Unit IV]  stored={max(args.records, len(df)):,} subgraph_edges={len(edges):,} "
          f"cycles={n_cycles}")

    
    components, iterations = u5.sparkConnectedComponents(df)
    X = feats[u2.NUMERIC].to_numpy()
    normal_train = train[train["is_laundering"] == 0].index
    feats["ae_error"], threshold = u5.autoencoderErrors(X[normal_train], X)
    df["ae_flag"] = feats["ae_error"] > threshold
    train = train.assign(ae_error=feats.loc[train.index, "ae_error"])
    test = test.assign(ae_error=feats.loc[test.index, "ae_error"])
    prob = u5.fastaiClassifier(train, test, u2.NUMERIC + ["ae_error"])
    flagged = (prob > 0.5) | (test["ae_error"].to_numpy() > threshold)
    unseen = (test["pattern"] == "cycle").to_numpy()
    normal = (test["pattern"] == "normal").to_numpy()
    print(f"[Unit V]   components={components.comp.nunique()} (converged in {iterations} iterations) "
          f"zero_day_recall={flagged[unseen].mean():.2f} false_alarm_rate={flagged[normal].mean():.3f}")

    report = RuleAuditEngine().audit(df)
    report.to_csv(out / "audit_report.csv", index=False)
    components.to_csv(out / "components.csv", index=False)
    print(f"[Audit]    flagged={len(report)} report={out / 'audit_report.csv'}")
    runExtras(df, train, test, src, amount, ts, edges, out)
