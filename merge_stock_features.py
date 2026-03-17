# merge_stock_features.py

import pandas as pd
import numpy as np

YF_DATASET_CSV = "stock_graph_training_dataset.csv"
AV_FEATURES_CSV = "alpha_vantage_features_latest.csv"
OUT_CSV = "stock_graph_training_dataset_merged.csv"

SECTOR_RELATIVE_COLS = [
    "beta",
    "book_value",
    "trailing_pe",
    "forward_pe",
    "price_to_book_ratio",
    "ev_to_ebitda",
    "profit_margin",
    "operating_margin_ttm",
    "return_on_assets_ttm",
    "return_on_equity_ttm",
    "debt_to_equity",
    "current_ratio",
    "quick_ratio",
    "quarterly_revenue_growth_yoy",
    "quarterly_earnings_growth_yoy",
    "earnings_yoy_growth_last",
    "quality_score_proxy",
    "valuation_score_proxy",
    "growth_score_proxy",
    "sentiment_score_proxy",
    "short_interest_stress",
]


def zscore_with_fallback(x: pd.Series) -> pd.Series:
    x = pd.to_numeric(x, errors="coerce")
    mu = x.mean()
    sd = x.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return pd.Series(0.0, index=x.index)
    return (x - mu) / sd


def add_groupwise_zscores(
    df: pd.DataFrame,
    value_col: str,
    prefix: str,
    group_col: str,
) -> None:
    if value_col not in df.columns or group_col not in df.columns:
        return
    out_col = f"{prefix}_{value_col}_z"
    df[out_col] = (
        df.groupby(["date", group_col], group_keys=False)[value_col]
        .transform(zscore_with_fallback)
    )


def add_cross_sectional_features(merged: pd.DataFrame) -> pd.DataFrame:
    merged = merged.copy()

    for col in SECTOR_RELATIVE_COLS:
        if col not in merged.columns:
            continue
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
        merged[f"date_rel_{col}_z"] = (
            merged.groupby("date", group_keys=False)[col]
            .transform(zscore_with_fallback)
        )
        add_groupwise_zscores(merged, col, "sector_rel", "sector")

    missing_flags = {
        "has_analyst_target_price": "analyst_target_price",
        "has_earnings_snapshot": "last_reported_eps",
        "has_news_flow": "news_count_30d",
        "has_balance_sheet_data": "debt_to_equity",
    }
    for out_col, source_col in missing_flags.items():
        if source_col in merged.columns:
            merged[out_col] = merged[source_col].notna().astype(float)

    composite_specs = {
        "sector_rel_profitability_block": [
            ("sector_rel_return_on_equity_ttm_z", 1.0),
            ("sector_rel_return_on_assets_ttm_z", 1.0),
            ("sector_rel_profit_margin_z", 1.0),
            ("sector_rel_operating_margin_ttm_z", 1.0),
        ],
        "sector_rel_balance_sheet_block": [
            ("sector_rel_current_ratio_z", 1.0),
            ("sector_rel_quick_ratio_z", 1.0),
            ("sector_rel_debt_to_equity_z", -1.0),
        ],
        "sector_rel_valuation_block": [
            ("sector_rel_trailing_pe_z", -1.0),
            ("sector_rel_forward_pe_z", -1.0),
            ("sector_rel_price_to_book_ratio_z", -1.0),
            ("sector_rel_ev_to_ebitda_z", -1.0),
        ],
        "sector_rel_growth_block": [
            ("sector_rel_quarterly_revenue_growth_yoy_z", 1.0),
            ("sector_rel_quarterly_earnings_growth_yoy_z", 1.0),
            ("sector_rel_earnings_yoy_growth_last_z", 1.0),
        ],
        "date_rel_profitability_block": [
            ("date_rel_return_on_equity_ttm_z", 1.0),
            ("date_rel_return_on_assets_ttm_z", 1.0),
            ("date_rel_profit_margin_z", 1.0),
            ("date_rel_operating_margin_ttm_z", 1.0),
        ],
        "date_rel_balance_sheet_block": [
            ("date_rel_current_ratio_z", 1.0),
            ("date_rel_quick_ratio_z", 1.0),
            ("date_rel_debt_to_equity_z", -1.0),
        ],
        "date_rel_valuation_block": [
            ("date_rel_trailing_pe_z", -1.0),
            ("date_rel_forward_pe_z", -1.0),
            ("date_rel_price_to_book_ratio_z", -1.0),
            ("date_rel_ev_to_ebitda_z", -1.0),
        ],
        "date_rel_growth_block": [
            ("date_rel_quarterly_revenue_growth_yoy_z", 1.0),
            ("date_rel_quarterly_earnings_growth_yoy_z", 1.0),
            ("date_rel_earnings_yoy_growth_last_z", 1.0),
        ],
    }

    for out_col, parts in composite_specs.items():
        available = [sign * merged[col] for col, sign in parts if col in merged.columns]
        if available:
            merged[out_col] = np.nanmean(np.vstack(available), axis=0)

    return merged


def main():
    yf = pd.read_csv(YF_DATASET_CSV)
    av = pd.read_csv(AV_FEATURES_CSV)

    yf["ticker"] = yf["ticker"].astype(str).str.strip().str.upper()
    av["ticker"] = av["ticker"].astype(str).str.strip().str.upper()

    # Remove duplicate AV rows if any
    av = av.drop_duplicates(subset=["ticker"], keep="last").copy()

    merged = yf.merge(av, on="ticker", how="left", suffixes=("", "_av"))

    # Prefer AV sector/industry if available, else fall back to YF/base columns
    if "sector_final" in merged.columns:
        merged["sector"] = merged["sector_final"].fillna(merged.get("sector"))
    elif "av_sector" in merged.columns:
        merged["sector"] = merged["av_sector"].fillna(merged.get("sector"))

    if "industry_final" in merged.columns:
        merged["industry"] = merged["industry_final"].fillna(merged.get("industry"))
    elif "av_industry" in merged.columns:
        merged["industry"] = merged["av_industry"].fillna(merged.get("industry"))

    merged["sector"] = merged.get("sector", pd.Series(index=merged.index)).fillna("Unknown")
    merged["industry"] = merged.get("industry", pd.Series(index=merged.index)).fillna("Unknown")

    # Convert obvious numerics
    non_numeric = {
        "date", "ticker", "sector", "industry",
        "sector_input", "industry_input",
        "av_sector", "av_industry",
        "asset_type", "exchange", "currency", "country",
        "sector_final", "industry_final",
    }

    for c in merged.columns:
        if c not in non_numeric:
            merged[c] = pd.to_numeric(merged[c], errors="ignore")

    if "date" in merged.columns:
        merged["date"] = pd.to_datetime(merged["date"], errors="coerce")

    merged = add_cross_sectional_features(merged)

    merged.to_csv(OUT_CSV, index=False)
    print(f"Saved merged dataset to {OUT_CSV}")
    print("Rows:", len(merged))
    print("Cols:", len(merged.columns))
    print(merged.head())


if __name__ == "__main__":
    main()
