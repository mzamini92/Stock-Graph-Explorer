from typing import List, Tuple

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def fit_preprocessors(
    df_train: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[List[str], SimpleImputer, StandardScaler]:
    x_train = df_train[feature_cols].copy()
    for column in feature_cols:
        x_train[column] = pd.to_numeric(x_train[column], errors="coerce")

    keep_cols = x_train.columns[x_train.notna().any(axis=0)].tolist()
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    x_train_imputed = imputer.fit_transform(x_train[keep_cols])
    scaler.fit(x_train_imputed)

    return keep_cols, imputer, scaler


def transform_features(
    df: pd.DataFrame,
    feature_cols: List[str],
    keep_cols: List[str],
    imputer: SimpleImputer,
    scaler: StandardScaler,
) -> pd.DataFrame:
    x = df[feature_cols].copy()
    for column in feature_cols:
        x[column] = pd.to_numeric(x[column], errors="coerce")

    x = x[keep_cols].copy()
    x_imputed = imputer.transform(x)
    x_scaled = scaler.transform(x_imputed)
    return pd.DataFrame(x_scaled, columns=keep_cols, index=df.index)


def fill_missing_rank_features(frames: List[pd.DataFrame], feature_cols: List[str]) -> None:
    for frame in frames:
        for column in feature_cols:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
            if frame[column].isna().all():
                frame[column] = 0.0
            else:
                frame[column] = frame[column].fillna(frame[column].median())
