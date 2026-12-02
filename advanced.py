"""Additional rubric items: reshaping, diagnostics, NumPy, parallel Numba, benchmark."""
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from numba import float64, njit, prange, vectorize
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay, average_precision_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

from . import unit2 as u2
from . import unit4_memmap_njit_viz as u4


# Unit I
def accountSummary(df: pd.DataFrame):
    """Join, GroupBy, pivot (long to wide) and melt (wide to long)."""
    kyc = pd.DataFrame({"sender_acct": df["sender_acct"].unique()}).assign(
        account_type=lambda d: np.where(d["sender_acct"].str.startswith("ACC"),
                                        "retail", "other"))
    joined = df.merge(kyc, on="sender_acct", how="left", validate="many_to_one")
    summary = (joined.groupby(["sender_acct", "account_type"], as_index=False)
               .agg(wires=("tx_id", "count"), total=("amount", "sum"),
                    largest=("amount", "max")))
    wide = joined.pivot_table(index="sender_acct", columns="corridor",
                              values="amount", aggfunc="sum", fill_value=0)
    long = wide.reset_index().melt(id_vars="sender_acct", var_name="corridor",
                                   value_name="volume")
    return summary, long


# Unit II
def sklearnPipeline(train, test, seed=42):
    """Leak-free Pipeline: preprocessing is fitted only on each training fold."""
    prep = ColumnTransformer([
        ("num", StandardScaler(), u2.NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["corridor"])])
    model = Pipeline([("prep", prep),
                      ("gbdt", GradientBoostingClassifier(random_state=seed))])
    folds = cross_val_score(model, train, train["is_laundering"],
                            cv=TimeSeriesSplit(4), scoring="average_precision")
    prob = model.fit(train, train["is_laundering"]).predict_proba(test)[:, 1]
    return prob, folds, average_precision_score(test["is_laundering"], prob)


def logitDiagnostics(train):
    """Fit statistics, deviance residuals and variance inflation factors."""
    y, X = patsy.dmatrices(u2.FORMULA, train, return_type="dataframe")
    result = sm.GLM(y, X, family=sm.families.Binomial()).fit(maxiter=100)
    numeric = sm.add_constant(train[u2.NUMERIC])
    vif = pd.Series({name: variance_inflation_factor(numeric.to_numpy(), i)
                     for i, name in enumerate(numeric.columns) if name != "const"})
    stats = {"aic": result.aic, "pseudo_r2": 1 - result.deviance / result.null_deviance}
    return result, stats, vif


# Unit III
@vectorize([float64(float64, float64)])
def thresholdProximity(amount, limit):
    """Numba ufunc: closeness (0 to 1) of an amount just below the limit."""
    if amount >= limit or amount < 0.8 * limit:
        return 0.0
    return (amount - 0.8 * limit) / (0.2 * limit)


def numpyDemos(src, amount):
    """reduceat, accumulate, and C versus Fortran memory order."""
    order = np.argsort(src, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(src[order]) != 0])
    totals = np.add.reduceat(amount[order], starts)
    running_volume = np.add.accumulate(amount)
    running_max = np.maximum.accumulate(amount)
    c_array = np.ones((3000, 3000), order="C")
    f_array = np.asfortranarray(c_array)
    timings = {}
    for name, array in (("C", c_array), ("F", f_array)):
        start = time.perf_counter()
        for row in range(array.shape[0]):
            array[row].sum()
        timings[name] = (array.strides, time.perf_counter() - start)
    return totals, running_volume, running_max, timings


# Unit IV
@njit
def countBackwards(i, src, ts, amount, window):
    """Count this sender's near-threshold wires in the window ending at wire i."""
    count = 0
    for j in range(i, -1, -1):
        if src[j] != src[i] or ts[i] - ts[j] > window:
            break
        if 8000.0 <= amount[j] < 10000.0:
            count += 1
    return count


@njit(parallel=True)
def nearThresholdCounts(src, ts, amount, window):
    """Parallel kernel over all wires. Inputs must be sorted by (src, ts)."""
    counts = np.zeros(src.size, dtype=np.int64)
    for i in prange(src.size):
        counts[i] = countBackwards(i, src, ts, amount, window)
    return counts


def diagnosticPanel(result, y_true, prob, amount, path):
    """Four-panel model and data diagnostics figure."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes[0, 0].hist(result.resid_deviance, bins=50)
    axes[0, 0].set(title="Logit deviance residuals", yscale="log")
    RocCurveDisplay.from_predictions(y_true, prob, ax=axes[0, 1])
    axes[0, 1].set_title("ROC (test)")
    PrecisionRecallDisplay.from_predictions(y_true, prob, ax=axes[1, 0])
    axes[1, 0].set_title("Precision-recall (test)")
    axes[1, 1].hist(thresholdProximity(amount, 10000.0), bins=20, range=(0.01, 1))
    axes[1, 1].set(title="Amounts just below 10,000", xlabel="Proximity score")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# Benchmark
def benchmarkCycles(edges):
    """Times the compiled cycle kernel against the same code in plain Python."""
    e = edges[np.lexsort((edges["ts"], edges["src"]))]
    ids, inverse = np.unique(np.concatenate([e["src"], e["dst"]]), return_inverse=True)
    src, dst = np.split(inverse.astype(np.int64), 2)
    head = np.searchsorted(src, np.arange(len(ids) + 1))
    args = (src, dst, e["ts"].copy(), head, np.argsort(e["ts"], kind="stable"), 86400, 5)
    u4.cycleKernel(*args)  # compile before timing
    seconds = []
    for func in (u4.cycleKernel, u4.cycleKernel.py_func):
        start = time.perf_counter()
        count = func(*args)[0]
        seconds.append(time.perf_counter() - start)
    return count, seconds[0], seconds[1]


def runExtras(df, train, test, src, amount, ts, edges, out):
    """Runs every additional item and saves its outputs."""
    summary, long = accountSummary(df)
    summary.to_csv(out / "account_summary.csv", index=False)
    print(f"[Extra I]   accounts={len(summary)} long_rows={len(long)}")

    prob, folds, pr_auc = sklearnPipeline(train, test)
    result, stats, vif = logitDiagnostics(train)
    print(f"[Extra II]  pipeline_cv_PR={folds.mean():.3f} test_PR={pr_auc:.3f} "
          f"AIC={stats['aic']:.1f} pseudo_R2={stats['pseudo_r2']:.3f} max_VIF={vif.max():.2f}")

    totals, volume, _, timings = numpyDemos(src, amount)
    print(f"[Extra III] reduceat_groups={len(totals)} total_volume={volume[-1]:,.0f}")
    for name, (strides, secs) in timings.items():
        print(f"            {name}-order strides={strides} row_sum_time={secs:.4f}s")

    order = np.lexsort((ts, src))
    counts = nearThresholdCounts(src[order], ts[order], amount[order], 86400)
    diagnosticPanel(result, test["is_laundering"], prob, amount, out / "plots" / "diagnostics.png")
    print(f"[Extra IV]  structured_wires={(counts >= 3).sum()} plot=diagnostics.png")

    count, fast, slow = benchmarkCycles(edges)
    print(f"[Benchmark] cycles={count} numba={fast:.4f}s python={slow:.4f}s "
          f"speedup={slow / fast:.0f}x")
