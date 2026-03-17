import os
import warnings
from typing import Dict, List, Tuple

import joblib
import pandas as pd
import torch

from .config import (
    CLS_TARGET,
    DATASET_CSV,
    DATE_COL,
    EDGES_CSV,
    MODEL_VARIANTS,
    MIN_TRAIN_DATES,
    OUT_DIR,
    RANDOM_STATE,
    REG_TARGET,
    SECTOR_NEUTRAL,
    STEP_DATES,
    TEST_DATES,
    TICKER_COL,
    TOP_FRAC,
    TURNOVER_COST_BPS,
    VALID_DATES,
    WINSORIZE_LOWER_Q,
    WINSORIZE_TARGETS,
    WINSORIZE_UPPER_Q,
)
from .data import (
    Window,
    add_categorical_indicator_features,
    get_feature_columns,
    load_dataset,
    load_edges,
    make_walkforward_windows,
    select_feature_columns_for_variant,
    winsorize_by_date,
)
from .evaluation import classification_side_metrics, evaluate_predictions, run_baseline_suite
from .gnn import infer_gnn_embeddings, train_gnn_window
from .graph import build_static_graph
from .preprocessing import fill_missing_rank_features, fit_preprocessors
from .ranking import predict_xgb_ranker, train_xgb_ranker
from .utils import ensure_dir, save_json, seed_everything

warnings.filterwarnings("ignore")


def _print_dataset_summary(
    df: pd.DataFrame,
    feature_cols: List[str],
    unique_dates,
    all_tickers,
    device: str,
    windows: List[Window],
) -> None:
    print(f"Rows               : {len(df):,}")
    print(f"Unique dates       : {len(unique_dates):,}")
    print(f"Unique tickers     : {len(all_tickers):,}")
    print(f"Candidate features : {len(feature_cols):,}")
    print(f"Device              : {device}")
    print(f"Walk-forward windows: {len(windows)}")


def _print_window_header(window: Window) -> None:
    print("\n" + "=" * 80)
    print(f"WINDOW {window.window_id}")
    print(f"Train: {window.train_dates[0].date()} -> {window.train_dates[-1].date()} ({len(window.train_dates)} dates)")
    print(f"Valid: {window.valid_dates[0].date()} -> {window.valid_dates[-1].date()} ({len(window.valid_dates)} dates)")
    print(f"Test : {window.test_dates[0].date()} -> {window.test_dates[-1].date()} ({len(window.test_dates)} dates)")


def _augment_splits_with_embeddings(
    gnn_model,
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    keep_cols: List[str],
    imputer,
    scaler,
    ticker_to_idx: Dict[str, int],
    static_edge_index: torch.Tensor,
    device: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    train_emb = infer_gnn_embeddings(
        gnn_model,
        train_df,
        feature_cols,
        keep_cols,
        imputer,
        scaler,
        ticker_to_idx,
        static_edge_index,
        device,
    )
    valid_emb = infer_gnn_embeddings(
        gnn_model,
        valid_df,
        feature_cols,
        keep_cols,
        imputer,
        scaler,
        ticker_to_idx,
        static_edge_index,
        device,
    )
    test_emb = infer_gnn_embeddings(
        gnn_model,
        test_df,
        feature_cols,
        keep_cols,
        imputer,
        scaler,
        ticker_to_idx,
        static_edge_index,
        device,
    )

    train_aug = train_df.merge(train_emb, on=[DATE_COL, TICKER_COL], how="left")
    valid_aug = valid_df.merge(valid_emb, on=[DATE_COL, TICKER_COL], how="left")
    test_aug = test_df.merge(test_emb, on=[DATE_COL, TICKER_COL], how="left")

    gnn_feature_cols = [column for column in train_aug.columns if column.startswith("gnn_emb_")] + [
        "gnn_rank_score",
        "gnn_up_prob",
    ]
    rank_feature_cols = keep_cols + gnn_feature_cols
    fill_missing_rank_features([train_aug, valid_aug, test_aug], rank_feature_cols)
    return train_aug, valid_aug, test_aug, rank_feature_cols


def _prepare_ranker_inputs_without_gnn(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    train_aug = train_df.copy()
    valid_aug = valid_df.copy()
    test_aug = test_df.copy()
    fill_missing_rank_features([train_aug, valid_aug, test_aug], feature_cols)
    return train_aug, valid_aug, test_aug, feature_cols


def _build_window_metrics_row(
    window: Window,
    portfolio_metrics: Dict,
    side_metrics: Dict,
    baseline_summary: pd.DataFrame,
) -> Dict:
    best_baseline = baseline_summary.iloc[0].to_dict() if len(baseline_summary) else {}
    return {
        "window_id": window.window_id,
        "train_start": str(window.train_dates[0].date()),
        "train_end": str(window.train_dates[-1].date()),
        "valid_start": str(window.valid_dates[0].date()),
        "valid_end": str(window.valid_dates[-1].date()),
        "test_start": str(window.test_dates[0].date()),
        "test_end": str(window.test_dates[-1].date()),
        "model_avg_gross_return": portfolio_metrics.get("avg_gross_return"),
        "model_avg_net_return": portfolio_metrics.get("avg_net_return"),
        "model_avg_spread": portfolio_metrics.get("avg_spread"),
        "model_gross_sharpe": portfolio_metrics.get("gross_sharpe"),
        "model_net_sharpe": portfolio_metrics.get("net_sharpe"),
        "model_hit_rate": portfolio_metrics.get("hit_rate"),
        "model_avg_turnover": portfolio_metrics.get("avg_turnover"),
        "model_max_drawdown_net": portfolio_metrics.get("max_drawdown_net"),
        "cls_accuracy_at_0.5": side_metrics.get("accuracy_at_0.5"),
        "cls_roc_auc": side_metrics.get("roc_auc"),
        "best_baseline_name": best_baseline.get("score_col"),
        "best_baseline_avg_net_return": best_baseline.get("avg_net_return"),
        "best_baseline_net_sharpe": best_baseline.get("net_sharpe"),
    }


def _save_window_outputs(
    output_dir: str,
    window_id: int,
    test_pred: pd.DataFrame,
    daily_perf: pd.DataFrame,
    portfolio_metrics: Dict,
    side_metrics: Dict,
    baseline_summary: pd.DataFrame,
    baseline_daily: Dict[str, pd.DataFrame],
    booster,
    imputer,
    scaler,
    gnn_model,
) -> None:
    window_dir = os.path.join(output_dir, f"window_{window_id:03d}")
    ensure_dir(window_dir)

    baseline_summary.to_csv(os.path.join(window_dir, "baseline_summary.csv"), index=False)
    for score_name, daily_df in baseline_daily.items():
        safe_name = score_name.replace("/", "_")
        daily_df.to_csv(os.path.join(window_dir, f"daily_{safe_name}.csv"), index=False)

    test_pred.to_csv(os.path.join(window_dir, "test_predictions.csv"), index=False)
    daily_perf.to_csv(os.path.join(window_dir, "daily_portfolio_returns.csv"), index=False)

    save_json(portfolio_metrics, os.path.join(window_dir, "portfolio_metrics.json"))
    save_json(side_metrics, os.path.join(window_dir, "classification_side_metrics.json"))

    booster.save_model(os.path.join(window_dir, "xgb_ranker.json"))
    joblib.dump(imputer, os.path.join(window_dir, "imputer.joblib"))
    joblib.dump(scaler, os.path.join(window_dir, "scaler.joblib"))
    if gnn_model is not None:
        torch.save(gnn_model.state_dict(), os.path.join(window_dir, "gnn_model.pt"))

    score_gain = booster.get_score(importance_type="gain")
    importance_df = pd.DataFrame(
        {"feature": list(score_gain.keys()), "gain": list(score_gain.values())}
    ).sort_values("gain", ascending=False)
    importance_df.to_csv(os.path.join(window_dir, "xgb_feature_importance_gain.csv"), index=False)


def _save_feature_manifest(
    output_dir: str,
    feature_cols: List[str],
    variant_name: str,
    variant_config: Dict,
    candidate_feature_cols: List[str],
) -> None:
    manifest = {
        "model_variant": variant_name,
        "display_name": variant_config["display_name"],
        "feature_count": len(feature_cols),
        "candidate_feature_count": len(candidate_feature_cols),
        "features": feature_cols,
        "allowed_numeric_features": variant_config["allowed_numeric_features"],
        "excluded_numeric_features": variant_config.get("excluded_numeric_features", []),
        "allowed_category_columns": variant_config["allowed_category_columns"],
        "use_gnn": variant_config.get("use_gnn", True),
        "gnn_cls_loss_weight": variant_config.get("gnn_cls_loss_weight"),
    }
    save_json(manifest, os.path.join(output_dir, "feature_manifest.json"))


def _save_aggregate_outputs(output_dir: str, all_test_preds_df: pd.DataFrame) -> Dict:
    agg_daily, agg_portfolio = evaluate_predictions(
        pred_df=all_test_preds_df,
        score_col="pred_score",
        top_frac=TOP_FRAC,
        sector_neutral=SECTOR_NEUTRAL,
        turnover_cost_bps=TURNOVER_COST_BPS,
    )
    agg_side = classification_side_metrics(all_test_preds_df)
    agg_baseline_summary, agg_baseline_daily = run_baseline_suite(
        pred_df=all_test_preds_df,
        top_frac=TOP_FRAC,
        sector_neutral=SECTOR_NEUTRAL,
        turnover_cost_bps=TURNOVER_COST_BPS,
    )

    agg_daily.to_csv(os.path.join(output_dir, "aggregate_daily_portfolio_returns.csv"), index=False)
    agg_baseline_summary.to_csv(os.path.join(output_dir, "aggregate_baseline_summary.csv"), index=False)

    for score_name, daily_df in agg_baseline_daily.items():
        safe_name = score_name.replace("/", "_")
        daily_df.to_csv(os.path.join(output_dir, f"aggregate_daily_{safe_name}.csv"), index=False)

    save_json(agg_portfolio, os.path.join(output_dir, "aggregate_portfolio_metrics.json"))
    save_json(agg_side, os.path.join(output_dir, "aggregate_classification_side_metrics.json"))

    print("\n" + "=" * 80)
    print("AGGREGATE WALK-FORWARD RESULTS")
    print("Model portfolio:", agg_portfolio)
    print("Classification:", agg_side)
    print("\nAggregate baseline comparison:")
    print(agg_baseline_summary.to_string(index=False))
    print(f"\nSaved all outputs to: {output_dir}")

    return {
        "n_dates": agg_portfolio.get("n_dates"),
        "avg_gross_return": agg_portfolio.get("avg_gross_return"),
        "avg_net_return": agg_portfolio.get("avg_net_return"),
        "avg_spread": agg_portfolio.get("avg_spread"),
        "gross_sharpe": agg_portfolio.get("gross_sharpe"),
        "net_sharpe": agg_portfolio.get("net_sharpe"),
        "hit_rate": agg_portfolio.get("hit_rate"),
        "avg_turnover": agg_portfolio.get("avg_turnover"),
        "max_drawdown_net": agg_portfolio.get("max_drawdown_net"),
        "cls_accuracy_at_0.5": agg_side.get("accuracy_at_0.5"),
        "cls_roc_auc": agg_side.get("roc_auc"),
    }


def _run_model_variant(
    variant_name: str,
    variant_config: Dict,
    df: pd.DataFrame,
    feature_cols: List[str],
    windows: List[Window],
    ticker_to_idx: Dict[str, int],
    static_edge_index: torch.Tensor,
    device: str,
) -> Dict:
    output_dir = variant_config["output_dir"]
    ensure_dir(output_dir)

    _save_feature_manifest(
        output_dir=output_dir,
        feature_cols=feature_cols,
        variant_name=variant_name,
        variant_config=variant_config,
        candidate_feature_cols=get_feature_columns(df),
    )

    print("\n" + "#" * 80)
    print(f"MODEL VARIANT: {variant_name} ({variant_config['display_name']})")
    print(f"Feature count : {len(feature_cols)}")
    print(f"Output dir    : {output_dir}")
    print(f"Use GNN       : {variant_config.get('use_gnn', True)}")
    print(f"GNN cls weight: {variant_config.get('gnn_cls_loss_weight', 0.0)}")

    all_test_preds = []
    all_window_metrics = []

    for window in windows:
        _print_window_header(window)

        train_df = df[df[DATE_COL].isin(window.train_dates)].copy()
        valid_df = df[df[DATE_COL].isin(window.valid_dates)].copy()
        test_df = df[df[DATE_COL].isin(window.test_dates)].copy()

        keep_cols, imputer, scaler = fit_preprocessors(train_df, feature_cols)
        gnn_model = None
        if variant_config.get("use_gnn", True):
            gnn_model = train_gnn_window(
                train_df=train_df,
                valid_df=valid_df,
                feature_cols=feature_cols,
                keep_cols=keep_cols,
                imputer=imputer,
                scaler=scaler,
                ticker_to_idx=ticker_to_idx,
                static_edge_index=static_edge_index,
                device=device,
                cls_loss_weight=variant_config.get("gnn_cls_loss_weight", 0.0),
            )
            train_aug, valid_aug, test_aug, rank_feature_cols = _augment_splits_with_embeddings(
                gnn_model,
                train_df,
                valid_df,
                test_df,
                feature_cols,
                keep_cols,
                imputer,
                scaler,
                ticker_to_idx,
                static_edge_index,
                device,
            )
        else:
            train_aug, valid_aug, test_aug, rank_feature_cols = _prepare_ranker_inputs_without_gnn(
                train_df,
                valid_df,
                test_df,
                keep_cols,
            )

        booster = train_xgb_ranker(
            train_df=train_aug,
            valid_df=valid_aug,
            feature_cols=rank_feature_cols,
        )
        test_pred = predict_xgb_ranker(
            booster=booster,
            df=test_aug,
            feature_cols=rank_feature_cols,
        )
        test_pred["window_id"] = window.window_id
        test_pred["model_variant"] = variant_name

        daily_perf, portfolio_metrics = evaluate_predictions(
            pred_df=test_pred,
            score_col="pred_score",
            top_frac=TOP_FRAC,
            sector_neutral=SECTOR_NEUTRAL,
            turnover_cost_bps=TURNOVER_COST_BPS,
        )
        side_metrics = classification_side_metrics(test_pred)
        baseline_summary, baseline_daily = run_baseline_suite(
            pred_df=test_pred,
            top_frac=TOP_FRAC,
            sector_neutral=SECTOR_NEUTRAL,
            turnover_cost_bps=TURNOVER_COST_BPS,
        )

        print("Model portfolio metrics:", portfolio_metrics)
        print("Classification side metrics:", side_metrics)
        print("\nBaseline comparison:")
        print(baseline_summary.to_string(index=False))

        _save_window_outputs(
            output_dir=output_dir,
            window_id=window.window_id,
            test_pred=test_pred,
            daily_perf=daily_perf,
            portfolio_metrics=portfolio_metrics,
            side_metrics=side_metrics,
            baseline_summary=baseline_summary,
            baseline_daily=baseline_daily,
            booster=booster,
            imputer=imputer,
            scaler=scaler,
            gnn_model=gnn_model,
        )

        all_test_preds.append(test_pred)
        all_window_metrics.append(
            _build_window_metrics_row(window, portfolio_metrics, side_metrics, baseline_summary)
        )

    all_test_preds_df = pd.concat(all_test_preds, ignore_index=True)
    all_metrics_df = pd.DataFrame(all_window_metrics)

    all_test_preds_df.to_csv(os.path.join(output_dir, "all_test_predictions.csv"), index=False)
    all_metrics_df.to_csv(os.path.join(output_dir, "walkforward_window_metrics.csv"), index=False)

    aggregate_metrics = _save_aggregate_outputs(output_dir, all_test_preds_df)
    return {
        "model_variant": variant_name,
        "display_name": variant_config["display_name"],
        "feature_count": len(feature_cols),
        **aggregate_metrics,
    }


def main() -> None:
    seed_everything(RANDOM_STATE)
    ensure_dir(OUT_DIR)

    print(f"Loading dataset: {DATASET_CSV}")
    df = load_dataset(DATASET_CSV)

    if WINSORIZE_TARGETS:
        print("Applying date-wise winsorization to forward returns...")
        df = winsorize_by_date(
            df,
            target_col=REG_TARGET,
            lower_q=WINSORIZE_LOWER_Q,
            upper_q=WINSORIZE_UPPER_Q,
        )
        df[CLS_TARGET] = (df[REG_TARGET] > 0).astype(int)

    df = add_categorical_indicator_features(df)

    print(f"Loading edges: {EDGES_CSV}")
    edges_df = load_edges(EDGES_CSV)

    candidate_feature_cols = get_feature_columns(df)
    unique_dates = sorted(df[DATE_COL].dropna().unique())
    all_tickers = sorted(df[TICKER_COL].dropna().unique())
    windows = make_walkforward_windows(
        unique_dates=unique_dates,
        min_train_dates=MIN_TRAIN_DATES,
        valid_dates=VALID_DATES,
        test_dates=TEST_DATES,
        step_dates=STEP_DATES,
    )
    if not windows:
        raise ValueError("No walk-forward windows created. Reduce MIN_TRAIN_DATES/VALID_DATES/TEST_DATES.")

    static_edge_index, _, ticker_to_idx, _ = build_static_graph(
        edges_df=edges_df,
        all_tickers=all_tickers,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _print_dataset_summary(df, candidate_feature_cols, unique_dates, all_tickers, device, windows)

    comparison_rows = []
    for variant_name, variant_config in MODEL_VARIANTS.items():
        variant_feature_cols = select_feature_columns_for_variant(candidate_feature_cols, variant_name)
        if not variant_feature_cols:
            raise ValueError(f"No feature columns available for model variant: {variant_name}")

        comparison_rows.append(
            _run_model_variant(
                variant_name=variant_name,
                variant_config=variant_config,
                df=df,
                feature_cols=variant_feature_cols,
                windows=windows,
                ticker_to_idx=ticker_to_idx,
                static_edge_index=static_edge_index,
                device=device,
            )
        )

    comparison_df = pd.DataFrame(comparison_rows).sort_values("avg_net_return", ascending=False)
    comparison_df.to_csv(os.path.join(OUT_DIR, "model_variant_comparison.csv"), index=False)
    print("\nModel variant comparison:")
    print(comparison_df.to_string(index=False))
