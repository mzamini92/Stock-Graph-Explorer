import os

DATASET_CSV = "stock_graph_training_dataset_merged.csv"
EDGES_CSV = "stock_graph_sparse_edges.csv"
OUT_DIR = "prod_hybrid_stock_ranker"

DATE_COL = "date"
TICKER_COL = "ticker"
REG_TARGET = "target_ret_5d"
CLS_TARGET = "target_up_5d"

MIN_TRAIN_DATES = 25
VALID_DATES = 10
TEST_DATES = 7
STEP_DATES = 7

TOP_FRAC = 0.10
SECTOR_NEUTRAL = True
TURNOVER_COST_BPS = 10.0

WINSORIZE_TARGETS = True
WINSORIZE_LOWER_Q = 0.01
WINSORIZE_UPPER_Q = 0.99

MAX_WEIGHT_PER_NAME = 0.05

BASELINE_FEATURES = [
    "mom_20",
    "mom_60",
    "mom_120",
    "ret_5d",
    "ret_20d",
    "pagerank",
    "weighted_degree",
    "nbr_mom_20",
    "nbr_mom_60",
    "nbr_ret_20d",
    "quality_score_proxy",
    "growth_score_proxy",
    "sentiment_score_proxy",
]

COMPOSITE_BASELINE_COMPONENTS = [
    ("mom_20", 1.0),
    ("mom_60", 1.0),
    ("mom_120", 1.0),
    ("ret_20d", 1.0),
    ("drawdown_252", 1.0),
    ("vol_20", -1.0),
    ("vol_60", -1.0),
    ("quality_score_proxy", 1.0),
    ("growth_score_proxy", 1.0),
    ("sentiment_score_proxy", 0.5),
    ("last_surprise_pct", 0.5),
    ("news_buzz_z_proxy", 0.5),
]

GRAPH_BASELINE_COMPONENTS = [
    ("pagerank", 1.0),
    ("weighted_degree", 1.0),
    ("clustering", 1.0),
    ("nbr_mom_20", 1.0),
    ("nbr_mom_60", 1.0),
    ("nbr_ret_20d", 1.0),
]

GNN_HIDDEN = 64
GNN_EMBED = 32
GNN_LAYERS = 2
GNN_DROPOUT = 0.15
GNN_LR = 1e-3
GNN_WEIGHT_DECAY = 1e-5
GNN_EPOCHS = 40
GNN_EARLY_STOP = 7
GNN_CLS_LOSS_WEIGHT = 0.30

XGB_PARAMS = {
    "objective": "rank:ndcg",
    "eval_metric": "ndcg@10",
    "tree_method": "hist",
    "learning_rate": 0.05,
    "max_depth": 6,
    "min_child_weight": 10,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "random_state": 42,
}

XGB_NUM_BOOST_ROUND = 500
XGB_EARLY_STOPPING = 30
RANDOM_STATE = 42

MIN_NON_NULL_FRAC = 0.02
DROP_HIGHLY_CONSTANT = True
CONSTANT_THRESH = 0.999

STATIC_CATEGORY_COLUMNS = ["sector", "industry"]

SAFE_STATIC_AV_NUMERIC_FEATURES = [
    "beta",
    "book_value",
    "debt_to_equity",
    "current_ratio",
    "return_on_equity_ttm",
    "return_on_assets_ttm",
]

PRICE_GRAPH_NUMERIC_FEATURES = [
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "vol_20",
    "vol_60",
    "mom_20",
    "mom_60",
    "mom_120",
    "ma_gap_20",
    "ma_gap_60",
    "drawdown_252",
    "avg_volume_20",
    "dollar_volume_20",
    "volume_z_20",
    "beta_spy_60",
    "degree",
    "weighted_degree",
    "pagerank",
    "clustering",
    "core_number",
    "nbr_count",
    "nbr_raw_corr",
    "nbr_resid_corr",
    "nbr_factor_similarity",
    "nbr_ret_5d",
    "nbr_ret_20d",
    "nbr_vol_20",
    "nbr_vol_60",
    "nbr_mom_20",
    "nbr_mom_60",
    "nbr_mom_120",
    "nbr_ma_gap_20",
    "nbr_ma_gap_60",
    "nbr_drawdown_252",
    "nbr_volume_z_20",
    "nbr_beta_spy_60",
]

NEWS_EARNINGS_NUMERIC_FEATURES = [
    "last_reported_eps",
    "last_estimated_eps",
    "last_surprise",
    "last_surprise_pct",
    "earnings_surprise_mean_4q",
    "earnings_surprise_std_4q",
    "earnings_surprise_positive_rate_4q",
    "earnings_yoy_growth_last",
    "days_since_last_earnings",
    "days_to_next_report",
    "news_count_1d",
    "news_count_7d",
    "news_count_30d",
    "news_sentiment_1d",
    "news_sentiment_7d",
    "news_sentiment_30d",
    "news_relevance_weighted_sentiment_30d",
    "news_sentiment_vol_30d",
    "news_buzz_z_proxy",
    "news_recentness_score",
    "quarterly_earnings_growth_yoy",
    "quarterly_revenue_growth_yoy",
    "sentiment_score_proxy",
]

RAW_AV_NUMERIC_FEATURES = [
    "market_cap",
    "ebitda",
    "pe_ratio",
    "peg_ratio",
    "book_value",
    "dividend_per_share",
    "dividend_yield",
    "eps",
    "revenue_ttm",
    "gross_profit_ttm",
    "diluted_eps_ttm",
    "quarterly_earnings_growth_yoy",
    "quarterly_revenue_growth_yoy",
    "analyst_target_price",
    "trailing_pe",
    "forward_pe",
    "price_to_sales_ratio_ttm",
    "price_to_book_ratio",
    "ev_to_revenue",
    "ev_to_ebitda",
    "beta",
    "week_52_high",
    "week_52_low",
    "moving_average_50d",
    "moving_average_200d",
    "shares_outstanding",
    "shares_float",
    "shares_short",
    "shares_short_prior_month",
    "short_ratio",
    "short_percent_outstanding",
    "short_percent_float",
    "percent_insiders",
    "percent_institutions",
    "profit_margin",
    "operating_margin_ttm",
    "return_on_assets_ttm",
    "return_on_equity_ttm",
    "revenue_per_share_ttm",
    "debt_to_equity",
    "current_ratio",
    "quick_ratio",
    "market_cap_log",
    "revenue_ttm_log",
    "ebitda_margin_proxy",
    "gross_margin_proxy",
    "analyst_target_upside",
    "short_interest_stress",
    "quality_score_proxy",
    "valuation_score_proxy",
    "growth_score_proxy",
    "sentiment_score_proxy",
    "has_analyst_target_price",
    "has_earnings_snapshot",
    "has_news_flow",
    "has_balance_sheet_data",
]

RELATIVE_AV_FEATURE_PREFIXES = [
    "date_rel_",
    "sector_rel_",
]

RELATIVE_AV_BLOCK_FEATURES = [
    "sector_rel_profitability_block",
    "sector_rel_balance_sheet_block",
    "sector_rel_valuation_block",
    "sector_rel_growth_block",
    "date_rel_profitability_block",
    "date_rel_balance_sheet_block",
    "date_rel_valuation_block",
    "date_rel_growth_block",
]

PRIMARY_MODEL_VARIANT = "all_features_no_raw_av"
BENCHMARK_MODEL_VARIANT = "relative_av_only"

MODEL_VARIANTS = {
    "all_features": {
        "display_name": "All features",
        "output_dir": os.path.join(OUT_DIR, "all_features"),
        "allowed_numeric_features": None,
        "excluded_numeric_features": [],
        "allowed_category_columns": STATIC_CATEGORY_COLUMNS,
        "use_gnn": True,
        "gnn_cls_loss_weight": GNN_CLS_LOSS_WEIGHT,
    },
    "safe_static_av": {
        "display_name": "Safe slow/static AV",
        "output_dir": os.path.join(OUT_DIR, "safe_static_av"),
        "allowed_numeric_features": SAFE_STATIC_AV_NUMERIC_FEATURES,
        "excluded_numeric_features": [],
        "allowed_category_columns": STATIC_CATEGORY_COLUMNS,
        "use_gnn": True,
        "gnn_cls_loss_weight": GNN_CLS_LOSS_WEIGHT,
    },
    "gnn_rank_only": {
        "display_name": "All features, rank-only GNN",
        "output_dir": os.path.join(OUT_DIR, "gnn_rank_only"),
        "allowed_numeric_features": None,
        "excluded_numeric_features": [],
        "allowed_category_columns": STATIC_CATEGORY_COLUMNS,
        "use_gnn": True,
        "gnn_cls_loss_weight": 0.0,
    },
    "xgb_only_all_features": {
        "display_name": "XGB only, all features",
        "output_dir": os.path.join(OUT_DIR, "xgb_only_all_features"),
        "allowed_numeric_features": None,
        "excluded_numeric_features": [],
        "allowed_category_columns": STATIC_CATEGORY_COLUMNS,
        "use_gnn": False,
        "gnn_cls_loss_weight": 0.0,
    },
    "price_graph_only": {
        "display_name": "Price and graph only",
        "output_dir": os.path.join(OUT_DIR, "price_graph_only"),
        "allowed_numeric_features": PRICE_GRAPH_NUMERIC_FEATURES,
        "excluded_numeric_features": [],
        "allowed_category_columns": STATIC_CATEGORY_COLUMNS,
        "use_gnn": True,
        "gnn_cls_loss_weight": GNN_CLS_LOSS_WEIGHT,
    },
    "no_news_no_earnings": {
        "display_name": "All features, no news or earnings",
        "output_dir": os.path.join(OUT_DIR, "no_news_no_earnings"),
        "allowed_numeric_features": None,
        "excluded_numeric_features": NEWS_EARNINGS_NUMERIC_FEATURES,
        "allowed_category_columns": STATIC_CATEGORY_COLUMNS,
        "use_gnn": True,
        "gnn_cls_loss_weight": GNN_CLS_LOSS_WEIGHT,
    },
    "relative_av_only": {
        "display_name": "Relative AV only",
        "output_dir": os.path.join(OUT_DIR, "relative_av_only"),
        "allowed_numeric_features": RELATIVE_AV_BLOCK_FEATURES + [
            "has_analyst_target_price",
            "has_earnings_snapshot",
            "has_news_flow",
            "has_balance_sheet_data",
        ],
        "allowed_numeric_prefixes": RELATIVE_AV_FEATURE_PREFIXES,
        "excluded_numeric_features": [],
        "allowed_category_columns": STATIC_CATEGORY_COLUMNS,
        "use_gnn": True,
        "gnn_cls_loss_weight": GNN_CLS_LOSS_WEIGHT,
    },
    "safe_static_av_plus_graph": {
        "display_name": "Safe static AV plus graph",
        "output_dir": os.path.join(OUT_DIR, "safe_static_av_plus_graph"),
        "allowed_numeric_features": SAFE_STATIC_AV_NUMERIC_FEATURES + [
            "degree",
            "weighted_degree",
            "pagerank",
            "clustering",
            "core_number",
            "nbr_count",
            "nbr_raw_corr",
            "nbr_resid_corr",
            "nbr_factor_similarity",
            "nbr_ret_5d",
            "nbr_ret_20d",
            "nbr_vol_20",
            "nbr_vol_60",
            "nbr_mom_20",
            "nbr_mom_60",
            "nbr_mom_120",
            "nbr_ma_gap_20",
            "nbr_ma_gap_60",
            "nbr_drawdown_252",
            "nbr_volume_z_20",
            "nbr_beta_spy_60",
        ] + RELATIVE_AV_BLOCK_FEATURES,
        "allowed_numeric_prefixes": [],
        "excluded_numeric_features": [],
        "allowed_category_columns": STATIC_CATEGORY_COLUMNS,
        "use_gnn": True,
        "gnn_cls_loss_weight": GNN_CLS_LOSS_WEIGHT,
    },
    "all_features_no_raw_av": {
        "display_name": "All features, no raw AV",
        "output_dir": OUT_DIR,
        "allowed_numeric_features": None,
        "allowed_numeric_prefixes": [],
        "excluded_numeric_features": RAW_AV_NUMERIC_FEATURES,
        "allowed_category_columns": STATIC_CATEGORY_COLUMNS,
        "use_gnn": True,
        "gnn_cls_loss_weight": GNN_CLS_LOSS_WEIGHT,
    },
    "all_features_no_fast_event": {
        "display_name": "All features, no fast event",
        "output_dir": os.path.join(OUT_DIR, "all_features_no_fast_event"),
        "allowed_numeric_features": None,
        "allowed_numeric_prefixes": [],
        "excluded_numeric_features": NEWS_EARNINGS_NUMERIC_FEATURES + [
            "analyst_target_price",
            "analyst_target_upside",
            "short_ratio",
            "short_percent_outstanding",
            "short_percent_float",
            "shares_short",
            "shares_short_prior_month",
            "short_interest_stress",
        ],
        "allowed_category_columns": STATIC_CATEGORY_COLUMNS,
        "use_gnn": True,
        "gnn_cls_loss_weight": GNN_CLS_LOSS_WEIGHT,
    },
}
