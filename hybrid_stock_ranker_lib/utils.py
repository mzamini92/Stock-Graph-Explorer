import json
import math
import os
import random

import numpy as np
import pandas as pd
import torch


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(obj, path: str) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def sharpe_ratio(x: pd.Series, annualization: float = 252 / 5) -> float:
    x = pd.Series(x).dropna()
    if len(x) < 2 or x.std(ddof=1) == 0:
        return np.nan
    return float((x.mean() / x.std(ddof=1)) * math.sqrt(annualization))


def max_drawdown(returns: pd.Series) -> float:
    if len(returns) == 0:
        return np.nan
    equity = (1 + returns.fillna(0)).cumprod()
    peak = equity.cummax()
    dd = equity / peak - 1
    return float(dd.min())


def rank_to_zscore(s: pd.Series) -> pd.Series:
    r = s.rank(method="average")
    return (r - r.mean()) / (r.std(ddof=0) + 1e-12)
