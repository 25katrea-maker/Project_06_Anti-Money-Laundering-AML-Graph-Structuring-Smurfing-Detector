"""Unit V: PySpark components, autoencoder and FastAI classifier."""
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn


def sparkConnectedComponents(edges: pd.DataFrame, max_iter: int = 30):
    
    """Label connected components by iterative joins."""
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    os.environ["PYSPARK_PYTHON"] = os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    spark = (SparkSession.builder.master("local[2]").appName("aml-components")
             .config("spark.ui.enabled", "false")
             .config("spark.sql.shuffle.partitions", "4").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    try:
        e = spark.createDataFrame(edges[["sender_acct", "receiver_acct"]]).toDF("u", "v")
        both = e.union(e.select(F.col("v").alias("u"), F.col("u").alias("v"))).distinct().cache()
        labels = (both.select(F.col("u").alias("acct")).distinct()
                  .withColumn("comp", F.col("acct")).localCheckpoint())
        for iteration in range(1, max_iter + 1):
            incoming = (both.join(labels, both.u == labels.acct)
                        .select(F.col("v").alias("acct"), "comp"))
            if iteration == 1:
                incoming.explain(mode="formatted")
            new = (labels.union(incoming).groupBy("acct")
                   .agg(F.min("comp").alias("comp")).localCheckpoint())
            changed = (new.join(labels.withColumnRenamed("comp", "old"), "acct")
                       .filter("comp != old").count())
            labels = new
            if changed == 0:
                return labels.toPandas(), iteration
        raise RuntimeError(f"Components did not converge in {max_iter} iterations")
    finally:
        spark.stop()


class Autoencoder(nn.Module):
    """Small autoencoder for anomaly detection."""
    def __init__(self, n_features: int):
        """Set up the object state."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 16), nn.ReLU(), nn.Linear(16, 3), nn.ReLU(),
            nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, n_features))

    def forward(self, x):
        """Reconstruct the input."""
        return self.net(x)


def autoencoderErrors(train_normal: np.ndarray, everything: np.ndarray, epochs=40, seed=42):
    
    """Train on normal wires and return errors and a threshold."""
    torch.manual_seed(seed)
    mean, std = train_normal.mean(0), train_normal.std(0) + 1e-6

    def toTensor(a):
        """Standardise values and convert to a tensor."""
        return torch.tensor((a - mean) / std, dtype=torch.float32)

    x = toTensor(train_normal)
    model = Autoencoder(x.shape[1])
    optimiser = torch.optim.Adam(model.parameters(), lr=5e-3)
    for _ in range(epochs):
        for batch in torch.randperm(len(x)).split(128):
            optimiser.zero_grad()
            nn.functional.mse_loss(model(x[batch]), x[batch]).backward()
            optimiser.step()
    model.eval()
    with torch.no_grad():
        def error(t):
            """Mean squared reconstruction error per row."""
            return ((model(t) - t) ** 2).mean(1).numpy()
        return error(toTensor(everything)), float(np.quantile(error(x), 0.99))


def fastaiClassifier(train: pd.DataFrame, test: pd.DataFrame, cont_names: list[str], seed=42):
    
    """Train a FastAI tabular model and score the test set."""
    from fastai.tabular.all import (CategoryBlock, Categorify, CrossEntropyLossFlat,
                                    Normalize, TabularDataLoaders, accuracy,
                                    set_seed, tabular_learner)

    set_seed(seed, reproducible=True)
    train = train.reset_index(drop=True)
    valid_idx = list(range(int(len(train) * 0.85), len(train)))
    dls = TabularDataLoaders.from_df(
        train, procs=[Categorify, Normalize], cat_names=["corridor"], cont_names=cont_names,
        y_names="is_laundering", y_block=CategoryBlock(), valid_idx=valid_idx, bs=128,
        device=torch.device("cpu"))
    positive = train["is_laundering"].mean()
    weights = torch.tensor([1.0, float(np.sqrt((1 - positive) / positive))])
    learn = tabular_learner(dls, layers=[32, 16], metrics=accuracy,
                            loss_func=CrossEntropyLossFlat(weight=weights))
    with learn.no_bar(), learn.no_logging():
        learn.fit_one_cycle(5, 1e-2)
        preds, _ = learn.get_preds(dl=dls.test_dl(test))
    return preds[:, 1].numpy()
