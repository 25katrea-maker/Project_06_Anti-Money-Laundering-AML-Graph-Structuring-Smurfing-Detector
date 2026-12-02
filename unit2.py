"""Unit II: Patsy features, rare-event logit and ML ensemble."""
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

CORRIDOR = "C(corridor, Treatment('DOM-DOM'))"
FORMULA = (
    "is_laundering ~ log_amount + out_count + in_count + out_burst_ratio + in_burst_ratio"
    f" + {CORRIDOR} + {CORRIDOR}:out_burst_ratio + {CORRIDOR}:log_amount"
)
NUMERIC = ["log_amount", "out_count", "in_count", "out_burst_ratio", "in_burst_ratio", "pass_through"]


def buildFeatures(burst_df: pd.DataFrame) -> pd.DataFrame:
    
    """Create burst, pass-through and amount features from past data."""
    df = burst_df.copy()
    for account, prefix in (("sender_acct", "out"), ("receiver_acct", "in")):
        ordered = df.sort_values([account, "timestamp"], kind="stable")
        long_count = (ordered.set_index("timestamp").groupby(account)["amount"]
                      .rolling("72h").count().to_numpy())
        df[f"{prefix}_burst_ratio"] = df[f"{prefix}_count"] / pd.Series(long_count, index=ordered.index)
    
    left = df[["timestamp", "sender_acct", "amount"]].reset_index()
    right = df[["timestamp", "receiver_acct", "amount"]].rename(
        columns={"receiver_acct": "sender_acct", "amount": "received"})
    matched = pd.merge_asof(left, right, on="timestamp", by="sender_acct",
                            tolerance=pd.Timedelta("24h"), allow_exact_matches=False).set_index("index")
    df["pass_through"] = (matched["amount"] / matched["received"]).between(0.9, 1.05).astype(float)
    df["log_amount"] = np.log1p(df["amount"])
    return df


def timeSplit(df: pd.DataFrame, train_frac: float = 0.7):
    """Split chronologically into train and test sets."""
    cut = int(len(df) * train_frac)
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def metrics(y, score):
    """Return ROC-AUC and PR-AUC."""
    return {"roc_auc": roc_auc_score(y, score), "pr_auc": average_precision_score(y, score)}


def fitRareEventLogit(train: pd.DataFrame, test: pd.DataFrame):
    
    """Weighted logistic regression with intercept correction."""
    y, X = patsy.dmatrices(FORMULA, train, return_type="dataframe")
    y = y.to_numpy().ravel()
    weight = (y == 0).sum() / (y == 1).sum()
    result = sm.GLM(y, X, family=sm.families.Binomial(),
                    freq_weights=np.where(y == 1, weight, 1.0)).fit(maxiter=100)
    params = result.params.copy()
    params["Intercept"] -= np.log(weight)  # restore the true base rate
    X_test = patsy.build_design_matrices([X.design_info], test, return_type="dataframe")[0]
    prob = 1 / (1 + np.exp(-X_test.to_numpy() @ params.to_numpy()))
    return params, X, X_test, metrics(test["is_laundering"], prob)


def fitEnsemble(X_train, y_train, X_test, y_test, seed: int = 42):
    
    """Blend GradientBoosting and IsolationForest scores."""
    iso = IsolationForest(n_estimators=200, random_state=seed).fit(X_train)
    gbdt = GradientBoostingClassifier(random_state=seed).fit(X_train, y_train)
    ref = np.sort(-iso.score_samples(X_train))
    anomaly = np.searchsorted(ref, -iso.score_samples(X_test)) / len(ref)  
    score = 0.8 * gbdt.predict_proba(X_test)[:, 1] + 0.2 * anomaly
    return score, metrics(y_test, score)
