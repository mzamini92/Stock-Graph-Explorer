from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import (
    BASELINE_FEATURES,
    CLS_TARGET,
    COMPOSITE_BASELINE_COMPONENTS,
    CONSTANT_THRESH,
    DATE_COL,
    DROP_HIGHLY_CONSTANT,
    GRAPH_BASELINE_COMPONENTS,
    MODEL_VARIANTS,
    MIN_NON_NULL_FRAC,
    REG_TARGET,
    STATIC_CATEGORY_COLUMNS,
    TICKER_COL,
)


@dataclass
class Window:
    train_dates: List[pd.Timestamp]
    valid_dates: List[pd.Timestamp]
    test_dates: List[pd.Timestamp]
    window_id: int


def winsorize_by_date(
    df: pd.DataFrame,
    target_col: str,
    lower_q: float = 0.01,
    upper_q: float = 0.99,
) -> pd.DataFrame:
    df = df.copy()

    def _clip_group(group: pd.DataFrame) -> pd.DataFrame:
        x = pd.to_numeric(group[target_col], errors="coerce")
        lo = x.quantile(lower_q)
        hi = x.quantile(upper_q)
        group[target_col] = x.clip(lower=lo, upper=hi)
        return group

    return df.groupby(DATE_COL, group_keys=False).apply(_clip_group)


def zscore_by_date(df: pd.DataFrame, col: str, out_col: Optional[str] = None) -> pd.DataFrame:
    df = df.copy()
    out_col = out_col or f"{col}_z"

    def _zscore_group(group: pd.DataFrame) -> pd.DataFrame:
        x = pd.to_numeric(group[col], errors="coerce")
        mu = x.mean()
        sd = x.std(ddof=0)
        if pd.isna(sd) or sd == 0:
            group[out_col] = 0.0
        else:
            group[out_col] = (x - mu) / sd
        return group

    return df.groupby(DATE_COL, group_keys=False).apply(_zscore_group)


def neutralize_by_sector(
    df: pd.DataFrame,
    score_col: str,
    out_col: Optional[str] = None,
) -> pd.DataFrame:
    df = df.copy()
    out_col = out_col or f"{score_col}_sector_neutral"

    if "sector" not in df.columns:
        df[out_col] = df[score_col]
        return df

    def _neutralize_group(group: pd.DataFrame) -> pd.DataFrame:
        group[out_col] = group[score_col] - group.groupby("sector")[score_col].transform("mean")
        return group

    return df.groupby(DATE_COL, group_keys=False).apply(_neutralize_group)


def _build_baseline_component_scores(
    df: pd.DataFrame,
    components: List[tuple],
) -> List[pd.Series]:
    parts = []
    for column, sign in components:
        if column not in df.columns:
            continue
        temp = zscore_by_date(df[[DATE_COL, column]].copy(), column, out_col=f"__z_{column}")
        df[f"__z_{column}"] = temp[f"__z_{column}"]
        parts.append(sign * df[f"__z_{column}"])
    return parts


def add_baseline_scores(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for column in BASELINE_FEATURES:
        if column in df.columns:
            df[f"baseline_{column}"] = pd.to_numeric(df[column], errors="coerce")

    composite_parts = _build_baseline_component_scores(df, COMPOSITE_BASELINE_COMPONENTS)
    if composite_parts:
        df["baseline_composite"] = np.sum(composite_parts, axis=0)

    graph_parts = _build_baseline_component_scores(df, GRAPH_BASELINE_COMPONENTS)
    if graph_parts:
        df["baseline_graph_composite"] = np.sum(graph_parts, axis=0)

    temp_cols = [column for column in df.columns if column.startswith("__z_")]
    if temp_cols:
        df = df.drop(columns=temp_cols)

    return df


def add_categorical_indicator_features(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    df = df.copy()
    columns = columns or STATIC_CATEGORY_COLUMNS

    indicator_frames = [df]
    for column in columns:
        if column not in df.columns:
            continue
        dummies = pd.get_dummies(
            df[column].fillna("Unknown").astype(str),
            prefix=column,
            prefix_sep="__",
            dtype=np.float32,
        )
        indicator_frames.append(dummies)

    if len(indicator_frames) == 1:
        return df
    return pd.concat(indicator_frames, axis=1)


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])

    if "sector" not in df.columns:
        if "sector_final" in df.columns:
            df["sector"] = df["sector_final"]
        elif "av_sector" in df.columns:
            df["sector"] = df["av_sector"]
        else:
            df["sector"] = "Unknown"

    if "industry" not in df.columns:
        if "industry_final" in df.columns:
            df["industry"] = df["industry_final"]
        elif "av_industry" in df.columns:
            df["industry"] = df["av_industry"]
        else:
            df["industry"] = "Unknown"

    df["sector"] = df["sector"].fillna("Unknown").astype(str)
    df["industry"] = df["industry"].fillna("Unknown").astype(str)

    return df.sort_values([DATE_COL, TICKER_COL]).reset_index(drop=True)


def load_edges(path: str) -> pd.DataFrame:
    edges = pd.read_csv(path)
    required_columns = {"source", "target"}
    if not required_columns.issubset(set(edges.columns)):
        raise ValueError(f"{path} must contain columns: {required_columns}")

    for column in ["weight", "raw_corr", "resid_corr", "factor_similarity"]:
        if column not in edges.columns:
            edges[column] = 1.0 if column == "weight" else 0.0

    return edges


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    excluded = {
        DATE_COL,
        TICKER_COL,
        REG_TARGET,
        CLS_TARGET,
        "sector",
        "industry",
        "sector_input",
        "industry_input",
        "av_sector",
        "av_industry",
        "asset_type",
        "exchange",
        "currency",
        "country",
        "sector_final",
        "industry_final",
    }

    feature_cols = [
        column
        for column in df.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(df[column])
    ]

    feature_cols = [
        column
        for column in feature_cols
        if df[column].notna().mean() >= MIN_NON_NULL_FRAC
    ]

    if DROP_HIGHLY_CONSTANT:
        filtered = []
        for column in feature_cols:
            value_counts = df[column].value_counts(dropna=False, normalize=True)
            top_frac = value_counts.iloc[0] if len(value_counts) else 1.0
            if top_frac < CONSTANT_THRESH:
                filtered.append(column)
        feature_cols = filtered

    return feature_cols


def make_walkforward_windows(
    unique_dates: List[pd.Timestamp],
    min_train_dates: int,
    valid_dates: int,
    test_dates: int,
    step_dates: int,
) -> List[Window]:
    windows = []
    n_dates = len(unique_dates)
    window_id = 0
    start = min_train_dates

    while True:
        train_end = start
        valid_end = train_end + valid_dates
        test_end = valid_end + test_dates

        if test_end > n_dates:
            break

        windows.append(
            Window(
                train_dates=unique_dates[:train_end],
                valid_dates=unique_dates[train_end:valid_end],
                test_dates=unique_dates[valid_end:test_end],
                window_id=window_id,
            )
        )
        window_id += 1
        start += step_dates

    return windows


def select_feature_columns_for_variant(
    feature_cols: List[str],
    variant_name: str,
) -> List[str]:
    variant = MODEL_VARIANTS[variant_name]
    allowed_numeric = variant["allowed_numeric_features"]
    allowed_numeric_prefixes = tuple(variant.get("allowed_numeric_prefixes", []))
    excluded_numeric = set(variant.get("excluded_numeric_features", []))
    allowed_category_columns = variant["allowed_category_columns"]
    allowed_category_prefixes = tuple(f"{column}__" for column in allowed_category_columns)

    allowed_numeric_set = set(allowed_numeric) if allowed_numeric is not None else None
    selected = []
    for column in feature_cols:
        is_category_dummy = column.startswith(allowed_category_prefixes)
        if column in excluded_numeric and not is_category_dummy:
            continue
        if allowed_numeric is None:
            selected.append(column)
            continue
        if (
            column in allowed_numeric_set
            or column.startswith(allowed_numeric_prefixes)
            or is_category_dummy
        ):
            selected.append(column)
    return selected
