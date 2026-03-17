from typing import List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb

from .config import (
    CLS_TARGET,
    DATE_COL,
    REG_TARGET,
    TICKER_COL,
    XGB_EARLY_STOPPING,
    XGB_NUM_BOOST_ROUND,
    XGB_PARAMS,
)


def make_rank_labels(y: pd.Series, n_bins: int = 5) -> np.ndarray:
    if y.nunique() <= 1:
        return np.zeros(len(y), dtype=int)

    try:
        bins = pd.qcut(y.rank(method="first"), q=n_bins, labels=False)
        return np.asarray(bins, dtype=int)
    except Exception:
        return pd.Series(y).rank(method="average").astype(int).values


def build_xgb_rank_matrices(
    df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[xgb.DMatrix, np.ndarray, pd.DataFrame]:
    meta_cols = [DATE_COL, TICKER_COL, REG_TARGET]
    if "sector" in df.columns:
        meta_cols.append("sector")

    work = df[meta_cols + feature_cols].copy()
    work = work.dropna(subset=[REG_TARGET]).reset_index(drop=True)

    x = work[feature_cols].copy()
    y_cont = work[REG_TARGET].astype(float).copy()

    groups = []
    y_rank = np.zeros(len(work), dtype=float)

    for _, group in work.groupby(DATE_COL, sort=True):
        idx = group.index.to_numpy()
        y_rank[idx] = make_rank_labels(group[REG_TARGET], n_bins=5)
        groups.append(len(group))

    dmat = xgb.DMatrix(x, label=y_rank)
    dmat.set_group(groups)
    return dmat, y_cont.values, work[meta_cols].copy()


def train_xgb_ranker(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    feature_cols: List[str],
):
    dtrain, _, _ = build_xgb_rank_matrices(train_df, feature_cols)
    dvalid, _, _ = build_xgb_rank_matrices(valid_df, feature_cols)

    return xgb.train(
        params=XGB_PARAMS,
        dtrain=dtrain,
        num_boost_round=XGB_NUM_BOOST_ROUND,
        evals=[(dtrain, "train"), (dvalid, "valid")],
        early_stopping_rounds=XGB_EARLY_STOPPING,
        verbose_eval=False,
    )


def predict_xgb_ranker(
    booster,
    df: pd.DataFrame,
    feature_cols: List[str],
) -> pd.DataFrame:
    keep_cols = [DATE_COL, TICKER_COL, REG_TARGET, CLS_TARGET]
    if "sector" in df.columns:
        keep_cols.append("sector")
    if "industry" in df.columns:
        keep_cols.append("industry")

    work = df[keep_cols + feature_cols].copy()
    dmat = xgb.DMatrix(work[feature_cols].copy())
    work["pred_score"] = booster.predict(dmat)
    return work
