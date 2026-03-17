from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

from .config import CLS_TARGET, DATE_COL, REG_TARGET, TICKER_COL
from .data import add_baseline_scores, neutralize_by_sector
from .utils import max_drawdown, rank_to_zscore, sharpe_ratio


def evaluate_predictions(
    pred_df: pd.DataFrame,
    score_col: str = "pred_score",
    top_frac: float = 0.10,
    sector_neutral: bool = False,
    turnover_cost_bps: float = 0.0,
) -> Tuple[pd.DataFrame, Dict]:
    daily_rows = []
    prev_weights = None

    work = pred_df.copy()
    work[score_col] = pd.to_numeric(work[score_col], errors="coerce")
    work[REG_TARGET] = pd.to_numeric(work[REG_TARGET], errors="coerce")

    if sector_neutral:
        work = neutralize_by_sector(work, score_col, out_col=f"{score_col}_neutral")
        use_score = f"{score_col}_neutral"
    else:
        use_score = score_col

    for current_date, group in work.groupby(DATE_COL, sort=True):
        group = group.dropna(subset=[use_score, REG_TARGET]).copy()
        if len(group) < 10:
            continue

        if sector_neutral and "sector" in group.columns:
            baskets = []
            for _, sector_group in group.groupby("sector"):
                sector_group = sector_group.sort_values(use_score, ascending=False)
                if len(sector_group) < 4:
                    continue

                count = max(1, int(len(sector_group) * top_frac))
                top = sector_group.head(count).copy()
                bottom = sector_group.tail(count).copy()
                top["side"] = 1.0
                bottom["side"] = -1.0
                baskets.append(pd.concat([top, bottom], axis=0))

            if not baskets:
                continue
            basket = pd.concat(baskets, axis=0)
        else:
            group = group.sort_values(use_score, ascending=False)
            count = max(1, int(len(group) * top_frac))
            top = group.head(count).copy()
            bottom = group.tail(count).copy()
            top["side"] = 1.0
            bottom["side"] = -1.0
            basket = pd.concat([top, bottom], axis=0)

        long_count = max(1, int((basket["side"] > 0).sum()))
        short_count = max(1, int((basket["side"] < 0).sum()))

        basket["weight"] = 0.0
        basket.loc[basket["side"] > 0, "weight"] = 1.0 / long_count
        basket.loc[basket["side"] < 0, "weight"] = -1.0 / short_count

        gross_ret = float((basket["weight"] * basket[REG_TARGET]).sum())
        current_weights = basket.groupby(TICKER_COL)["weight"].sum().sort_index()

        if prev_weights is None:
            turnover = np.nan
            cost = 0.0
        else:
            union = prev_weights.index.union(current_weights.index)
            prev_aligned = prev_weights.reindex(union).fillna(0.0)
            curr_aligned = current_weights.reindex(union).fillna(0.0)
            turnover = float((curr_aligned - prev_aligned).abs().sum() / 2.0)
            cost = turnover * (turnover_cost_bps / 10000.0)

        net_ret = gross_ret - cost
        prev_weights = current_weights.copy()

        top_mean = float(basket.loc[basket["side"] > 0, REG_TARGET].mean())
        bottom_mean = float(basket.loc[basket["side"] < 0, REG_TARGET].mean())
        spread = top_mean - bottom_mean

        daily_rows.append(
            {
                DATE_COL: current_date,
                "n_names": int(len(group)),
                "gross_long_short_return": gross_ret,
                "turnover_cost": cost,
                "net_long_short_return": net_ret,
                "avg_top_return": top_mean,
                "avg_bottom_return": bottom_mean,
                "spread": spread,
                "hit": float(spread > 0),
                "turnover": turnover,
            }
        )

    daily_df = pd.DataFrame(daily_rows)
    if len(daily_df) == 0:
        return daily_df, {
            "n_dates": 0,
            "avg_gross_return": np.nan,
            "avg_net_return": np.nan,
            "avg_spread": np.nan,
            "gross_sharpe": np.nan,
            "net_sharpe": np.nan,
            "hit_rate": np.nan,
            "avg_turnover": np.nan,
            "max_drawdown_net": np.nan,
        }

    return daily_df, {
        "n_dates": int(len(daily_df)),
        "avg_gross_return": float(daily_df["gross_long_short_return"].mean()),
        "avg_net_return": float(daily_df["net_long_short_return"].mean()),
        "avg_spread": float(daily_df["spread"].mean()),
        "gross_sharpe": sharpe_ratio(daily_df["gross_long_short_return"]),
        "net_sharpe": sharpe_ratio(daily_df["net_long_short_return"]),
        "hit_rate": float(daily_df["hit"].mean()),
        "avg_turnover": (
            float(daily_df["turnover"].dropna().mean())
            if daily_df["turnover"].notna().any()
            else np.nan
        ),
        "max_drawdown_net": max_drawdown(daily_df["net_long_short_return"]),
    }


def classification_side_metrics(pred_df: pd.DataFrame) -> Dict:
    work = pred_df.dropna(subset=[CLS_TARGET]).copy()
    if len(work) == 0:
        return {"accuracy_at_0.5": np.nan, "roc_auc": np.nan}

    prob = 1 / (1 + np.exp(-rank_to_zscore(work["pred_score"])))
    y_true = work[CLS_TARGET].astype(int).values
    y_pred = (prob >= 0.5).astype(int)
    return {
        "accuracy_at_0.5": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, prob)) if len(np.unique(y_true)) > 1 else np.nan,
    }


def run_baseline_suite(
    pred_df: pd.DataFrame,
    top_frac: float,
    sector_neutral: bool,
    turnover_cost_bps: float,
):
    pred_df = add_baseline_scores(pred_df)

    candidate_scores = ["pred_score"]
    for column in pred_df.columns:
        if column.startswith("baseline_"):
            candidate_scores.append(column)

    summary_rows = []
    daily_outputs = {}

    for score_col in candidate_scores:
        daily_df, metrics = evaluate_predictions(
            pred_df=pred_df,
            score_col=score_col,
            top_frac=top_frac,
            sector_neutral=sector_neutral,
            turnover_cost_bps=turnover_cost_bps,
        )
        summary_rows.append({"score_col": score_col, **metrics})
        daily_outputs[score_col] = daily_df

    summary = (
        pd.DataFrame(summary_rows)
        .sort_values("avg_net_return", ascending=False)
        .reset_index(drop=True)
    )
    return summary, daily_outputs
