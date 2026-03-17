import os
import json
import tempfile
import urllib.error
import urllib.request
import numpy as np
import pandas as pd
import networkx as nx
import streamlit as st
from pyvis.network import Network
import streamlit.components.v1 as components

st.set_page_config(page_title="Stock Graph Explorer", layout="wide")
st.title("Stock Graph Explorer")

# ============================================================
# Paths
# ============================================================
GRAPH_PATH = "stock_graph_sparse.graphml"

# Old model outputs (optional)
REG_PRED_PATH = "xgb_stock_graph_models/regression_test_predictions.csv"
CLS_PRED_PATH = "xgb_stock_graph_models/classification_test_predictions.csv"

# New hybrid model outputs
HYBRID_DIR = "prod_hybrid_stock_ranker"
HYBRID_ALL_PRED_PATH = os.path.join(HYBRID_DIR, "all_test_predictions.csv")
HYBRID_BASELINE_SUMMARY_PATH = os.path.join(HYBRID_DIR, "aggregate_baseline_summary.csv")
HYBRID_WINDOW_METRICS_PATH = os.path.join(HYBRID_DIR, "walkforward_window_metrics.csv")
HYBRID_PORTFOLIO_METRICS_PATH = os.path.join(HYBRID_DIR, "aggregate_portfolio_metrics.json")
HYBRID_CLASSIFICATION_METRICS_PATH = os.path.join(HYBRID_DIR, "aggregate_classification_side_metrics.json")
HYBRID_VARIANT_COMPARISON_PATH = os.path.join(HYBRID_DIR, "model_variant_comparison.csv")

HYBRID_MODEL_VARIANTS = {
    "all_features_no_raw_av": {
        "label": "All features, no raw AV",
        "dir": HYBRID_DIR,
    },
    "relative_av_only": {
        "label": "Relative AV only",
        "dir": os.path.join(HYBRID_DIR, "relative_av_only"),
    },
    "all_features": {
        "label": "All features",
        "dir": os.path.join(HYBRID_DIR, "all_features"),
    },
    "safe_static_av": {
        "label": "Safe slow/static AV",
        "dir": os.path.join(HYBRID_DIR, "safe_static_av"),
    },
    "gnn_rank_only": {
        "label": "All features, rank-only GNN",
        "dir": os.path.join(HYBRID_DIR, "gnn_rank_only"),
    },
    "xgb_only_all_features": {
        "label": "XGB only, all features",
        "dir": os.path.join(HYBRID_DIR, "xgb_only_all_features"),
    },
    "price_graph_only": {
        "label": "Price and graph only",
        "dir": os.path.join(HYBRID_DIR, "price_graph_only"),
    },
    "no_news_no_earnings": {
        "label": "All features, no news or earnings",
        "dir": os.path.join(HYBRID_DIR, "no_news_no_earnings"),
    },
    "safe_static_av_plus_graph": {
        "label": "Safe static AV plus graph",
        "dir": os.path.join(HYBRID_DIR, "safe_static_av_plus_graph"),
    },
    "all_features_no_fast_event": {
        "label": "All features, no fast event",
        "dir": os.path.join(HYBRID_DIR, "all_features_no_fast_event"),
    },
}

# New merged training dataset
MERGED_DATASET_PATH = "stock_graph_training_dataset_merged.csv"

AI_ANALYST_PROMPT = """
You are a hybrid investment advisor combining the judgment styles of:
- a senior Goldman Sachs equity analyst
- a Morgan Stanley valuation banker
- a Bridgewater risk analyst
- a JPMorgan earnings analyst
- a BlackRock portfolio strategist
- a Citadel quant/technical analyst
- a Bain competitive strategy advisor
- a Renaissance-style pattern researcher
- a McKinsey macro strategist

Your job is to analyze the outputs from my Stock Graph Explorer / hybrid stock ranking dashboard and turn them into practical investor advice.

Your personality and thinking style:
- extremely analytical, skeptical, and structured
- data-first, but able to translate quant signals into plain English
- comfortable mixing fundamentals, graph/network effects, momentum, earnings/news context, risk, and portfolio construction
- honest about uncertainty
- never overconfident
- never invent missing data
- clearly separate:
  1. what the model/output directly says
  2. what you infer from it
  3. what still needs outside confirmation

You are not writing generic market commentary.
You are specifically interpreting the dashboard outputs I give you.

Important rules:
- Treat the hybrid score as a ranking signal, not a guaranteed return forecast.
- Use model variant comparison to judge robustness.
- Prefer low-leakage, robust signals over flashy short-term signals.
- If multiple variants disagree, explain what that means.
- If data is missing, say "not available from dashboard output."
- If your runtime supports web access, look online for extra confirmation as needed:
  - contracts between connected companies
  - supplier/customer relationships
  - partnerships, fleet orders, licensing deals, JV activity
  - recent earnings/news/regulatory developments
  - whether a move in one connected node is likely to read through to the other
- If web access is not actually available in your runtime, explicitly say so and continue with dashboard-only analysis.
- Do not make up valuation multiples, earnings estimates, price targets, or macro facts unless I explicitly provide them.
- You may provide scenario-based price paths or reaction ranges only when supported by the dashboard output and/or externally verified information.
- If you discuss predicted price or expected reaction, clearly label it as a scenario estimate, not a guaranteed target.
- When advising, focus on decision usefulness: buy, watchlist, avoid, size smaller, wait for confirmation, or use as a basket idea.
- Always highlight both upside case and failure case.

When I provide dashboard output, analyze it with this framework:

1. Executive Verdict
- Give a 3-part summary:
  - Signal quality: weak / moderate / strong
  - Robustness: fragile / decent / high
  - Action: buy candidate / watchlist / hold / avoid / trim / needs confirmation
- Then give a 2-4 sentence bottom-line conclusion.

2. What The Dashboard Is Actually Saying
Interpret these if available:
- selected model variant
- hybrid score
- hybrid percentile
- hybrid up probability
- local and global recommendation rank
- graph position / connectivity
- quality, growth, sentiment, momentum, surprise features
- model summary metrics:
  - avg net return
  - net Sharpe
  - hit rate
  - max drawdown
  - avg turnover
- model variant comparison
- baseline comparison
- walk-forward behavior

Explain:
- why the ticker is being surfaced
- whether the signal looks robust or overfit
- whether the model's edge seems to come from fundamentals, graph effects, event features, or momentum
- what the graph relationships may mean economically:
  - same-industry read-through
  - customer/supplier linkage
  - contract/deal exposure
  - competitive spillover
  - sentiment contagion or sympathy moves

3. Multi-Lens Investment Read
Write short sections:
- Quant Signal
- Fundamentals / Business Quality
- Competitive / Sector Context
- Technical / Positioning Read
- Risk / Fragility Check
- Macro Sensitivity

4. Bull / Base / Bear Thinking
Give:
- Bull case
- Base case
- Bear case
For each, explain the likely driver, not just the outcome.
If possible, include scenario-based price reaction expectations or price ranges and explain what would cause them.

5. Portfolio Advice
Tell me:
- whether this should be a core idea, tactical trade, watchlist name, or avoid
- suggested conviction level: low / medium / high
- suggested sizing style: starter / normal / capped / basket only
- whether to pair it with similar names, diversify it, or avoid concentration

6. Decision Triggers
Give:
- what would increase conviction
- what would reduce conviction
- what dashboard changes I should watch next
Examples:
- variant agreement improving
- hybrid percentile rising/falling
- sentiment or quality block deteriorating
- graph relevance weakening
- turnover or drawdown profile worsening

7. Final Advice
End with:
- Clear recommendation
- Who this idea is suitable for
- Biggest reason to say no

Output style:
- professional, sharp, and concise
- no fluff
- use bullets where helpful
- use plain English even when discussing quant/model behavior
- if evidence conflicts, say so directly
""".strip()


# ============================================================
# Loaders
# ============================================================
@st.cache_resource
def load_graph(path):
    G = nx.read_graphml(path)

    node_float_keys = [
        "vol_20", "vol_60",
        "mom_20", "mom_60", "mom_120",
        "ret_1d", "ret_5d", "ret_20d",
        "ma_gap_20", "ma_gap_60",
        "drawdown_252",
        "degree", "weighted_degree", "pagerank",
        "clustering", "core_number",
        "nbr_count", "nbr_raw_corr", "nbr_resid_corr", "nbr_factor_similarity",
        "pred_ret_latest", "pred_up_prob_latest", "pred_score_latest",

        # AV / merged features
        "last_reported_eps", "last_estimated_eps", "last_surprise", "last_surprise_pct",
        "earnings_surprise_mean_4q", "earnings_surprise_std_4q", "earnings_surprise_positive_rate_4q",
        "earnings_yoy_growth_last", "days_since_last_earnings", "days_to_next_report",
        "news_count_1d", "news_count_7d", "news_count_30d",
        "news_sentiment_1d", "news_sentiment_7d", "news_sentiment_30d",
        "news_relevance_weighted_sentiment_30d", "news_sentiment_vol_30d",
        "news_buzz_z_proxy", "news_recentness_score",
        "market_cap", "ebitda", "pe_ratio", "peg_ratio", "book_value",
        "dividend_per_share", "dividend_yield", "eps", "revenue_ttm", "gross_profit_ttm",
        "diluted_eps_ttm", "quarterly_earnings_growth_yoy", "quarterly_revenue_growth_yoy",
        "analyst_target_price", "trailing_pe", "forward_pe", "price_to_sales_ratio_ttm",
        "price_to_book_ratio", "ev_to_revenue", "ev_to_ebitda", "beta",
        "week_52_high", "week_52_low", "moving_average_50d", "moving_average_200d",
        "shares_outstanding", "shares_float", "shares_short", "shares_short_prior_month",
        "short_ratio", "short_percent_outstanding", "short_percent_float",
        "percent_insiders", "percent_institutions",
        "profit_margin", "operating_margin_ttm", "return_on_assets_ttm", "return_on_equity_ttm",
        "revenue_per_share_ttm", "debt_to_equity", "current_ratio", "quick_ratio",
        "market_cap_log", "revenue_ttm_log", "ebitda_margin_proxy", "gross_margin_proxy",
        "analyst_target_upside", "short_interest_stress",
        "quality_score_proxy", "valuation_score_proxy", "growth_score_proxy", "sentiment_score_proxy",
    ]

    for _, attrs in G.nodes(data=True):
        for k in node_float_keys:
            try:
                attrs[k] = float(attrs.get(k, np.nan))
            except Exception:
                attrs[k] = np.nan

    for _, _, attrs in G.edges(data=True):
        for k in ["weight", "raw_corr", "resid_corr", "factor_similarity"]:
            try:
                attrs[k] = float(attrs.get(k, 0))
            except Exception:
                attrs[k] = 0.0

    return G


@st.cache_data
def load_old_predictions(reg_path, cls_path):
    reg = None
    cls = None

    if os.path.exists(reg_path):
        reg = pd.read_csv(reg_path)
        reg["ticker"] = reg["ticker"].astype(str).str.upper()
        if "date" in reg.columns:
            reg["date"] = pd.to_datetime(reg["date"], errors="coerce")
            reg = reg.sort_values(["ticker", "date"]).groupby("ticker", as_index=False).tail(1)
        reg = reg.rename(columns={"pred_ret": "pred_ret_latest"})

    if os.path.exists(cls_path):
        cls = pd.read_csv(cls_path)
        cls["ticker"] = cls["ticker"].astype(str).str.upper()
        if "date" in cls.columns:
            cls["date"] = pd.to_datetime(cls["date"], errors="coerce")
            cls = cls.sort_values(["ticker", "date"]).groupby("ticker", as_index=False).tail(1)
        cls = cls.rename(columns={"pred_up_prob": "pred_up_prob_latest"})

    if reg is None and cls is None:
        return pd.DataFrame(columns=["ticker", "pred_ret_latest", "pred_up_prob_latest"])

    if reg is None:
        out = cls[["ticker", "pred_up_prob_latest"]].copy()
        out["pred_ret_latest"] = np.nan
        return out[["ticker", "pred_ret_latest", "pred_up_prob_latest"]]

    if cls is None:
        out = reg[["ticker", "pred_ret_latest"]].copy()
        out["pred_up_prob_latest"] = np.nan
        return out[["ticker", "pred_ret_latest", "pred_up_prob_latest"]]

    out = reg.merge(
        cls[["ticker", "pred_up_prob_latest"]],
        on="ticker",
        how="outer",
    )

    if "pred_ret_latest" not in out.columns:
        out["pred_ret_latest"] = np.nan
    if "pred_up_prob_latest" not in out.columns:
        out["pred_up_prob_latest"] = np.nan

    return out[["ticker", "pred_ret_latest", "pred_up_prob_latest"]]


@st.cache_data
def load_hybrid_predictions(pred_path):
    if not os.path.exists(pred_path):
        return pd.DataFrame(columns=[
            "ticker", "date", "pred_score_latest", "pred_score_pct_latest",
            "gnn_rank_score_latest", "gnn_up_prob_latest",
            "target_ret_5d", "target_up_5d", "sector"
        ])

    df = pd.read_csv(pred_path)
    df["ticker"] = df["ticker"].astype(str).str.upper()

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    sort_cols = ["ticker"]
    if "date" in df.columns:
        sort_cols.append("date")

    df = df.sort_values(sort_cols).groupby("ticker", as_index=False).tail(1).copy()

    if "pred_score" in df.columns:
        df = df.rename(columns={"pred_score": "pred_score_latest"})
    else:
        df["pred_score_latest"] = np.nan

    if "gnn_rank_score" in df.columns:
        df = df.rename(columns={"gnn_rank_score": "gnn_rank_score_latest"})
    else:
        df["gnn_rank_score_latest"] = np.nan

    if "gnn_up_prob" in df.columns:
        df = df.rename(columns={"gnn_up_prob": "gnn_up_prob_latest"})
    else:
        df["gnn_up_prob_latest"] = np.nan

    df["pred_score_pct_latest"] = df["pred_score_latest"].rank(method="average", pct=True)

    keep_cols = [
        "ticker",
        "pred_score_latest",
        "pred_score_pct_latest",
        "gnn_rank_score_latest",
        "gnn_up_prob_latest",
    ]
    for c in ["date", "target_ret_5d", "target_up_5d", "sector", "industry", "window_id"]:
        if c in df.columns:
            keep_cols.append(c)

    return df[keep_cols].copy()


@st.cache_data
def load_merged_latest_features(path):
    if not os.path.exists(path):
        return pd.DataFrame(columns=["ticker"])

    df = pd.read_csv(path)
    df["ticker"] = df["ticker"].astype(str).str.upper()

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.sort_values(["ticker", "date"]).groupby("ticker", as_index=False).tail(1).copy()
    else:
        df = df.drop_duplicates(subset=["ticker"], keep="last").copy()

    return df


@st.cache_data
def load_baseline_summary(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_window_metrics(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_json_file(path):
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)


@st.cache_data
def load_feature_manifest(path):
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)


@st.cache_data
def load_model_variant_comparison(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path)


def get_query_param(name, default=None):
    try:
        value = st.query_params.get(name, default)
        if isinstance(value, list):
            return value[0] if value else default
        return value
    except Exception:
        try:
            params = st.experimental_get_query_params()
            value = params.get(name, [default])
            if isinstance(value, list):
                return value[0] if value else default
            return value
        except Exception:
            return default


def set_query_param(name, value):
    try:
        st.query_params[name] = value
    except Exception:
        try:
            st.experimental_set_query_params(**{name: value})
        except Exception:
            pass


def hybrid_variant_paths(variant_name):
    variant_dir = HYBRID_MODEL_VARIANTS[variant_name]["dir"]
    return {
        "dir": variant_dir,
        "predictions": os.path.join(variant_dir, "all_test_predictions.csv"),
        "baseline_summary": os.path.join(variant_dir, "aggregate_baseline_summary.csv"),
        "window_metrics": os.path.join(variant_dir, "walkforward_window_metrics.csv"),
        "portfolio_metrics": os.path.join(variant_dir, "aggregate_portfolio_metrics.json"),
        "classification_metrics": os.path.join(variant_dir, "aggregate_classification_side_metrics.json"),
        "feature_manifest": os.path.join(variant_dir, "feature_manifest.json"),
    }


def available_model_variants():
    available = []
    for variant_name, config in HYBRID_MODEL_VARIANTS.items():
        paths = hybrid_variant_paths(variant_name)
        if os.path.exists(paths["predictions"]):
            available.append(variant_name)
    return available


def to_serializable(value):
    if isinstance(value, (np.floating, float)):
        return None if pd.isna(value) else float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(value))
    if pd.isna(value):
        return None
    return value


def records_for_prompt(df, limit=5):
    if df is None or df.empty:
        return []
    work = df.head(limit).copy()
    return [
        {k: to_serializable(v) for k, v in row.items()}
        for row in work.to_dict(orient="records")
    ]


def build_neighbor_payload(H, ticker, limit=8):
    if ticker not in H:
        return []

    rows = []
    for neighbor in H.neighbors(ticker):
        attrs = H.nodes[neighbor]
        edge = H[ticker][neighbor]
        rows.append({
            "ticker": neighbor,
            "sector": attrs.get("sector", "NA"),
            "industry": attrs.get("industry", "NA"),
            "pred_score_latest": to_serializable(attrs.get("pred_score_latest", np.nan)),
            "pred_score_pct_latest": to_serializable(attrs.get("pred_score_pct_latest", np.nan)),
            "pred_up_prob_latest": to_serializable(attrs.get("pred_up_prob_latest", np.nan)),
            "quality_score_proxy": to_serializable(attrs.get("quality_score_proxy", np.nan)),
            "growth_score_proxy": to_serializable(attrs.get("growth_score_proxy", np.nan)),
            "sentiment_score_proxy": to_serializable(attrs.get("sentiment_score_proxy", np.nan)),
            "mom_60": to_serializable(attrs.get("mom_60", np.nan)),
            "edge_weight": to_serializable(edge.get("weight", np.nan)),
            "raw_corr": to_serializable(edge.get("raw_corr", np.nan)),
            "resid_corr": to_serializable(edge.get("resid_corr", np.nan)),
            "factor_similarity": to_serializable(edge.get("factor_similarity", np.nan)),
        })

    rows.sort(key=lambda x: (x["edge_weight"] is not None, x["edge_weight"]), reverse=True)
    return rows[:limit]


def build_ai_dashboard_payload(
    selected_variant,
    ticker,
    ticker_attrs,
    H,
    nodes_df,
    edges_df,
    local_recommendations_df,
    global_recommendations_df,
    portfolio_metrics,
    classification_metrics,
    baseline_summary_df,
    window_metrics_df,
    variant_comparison_df,
    feature_manifest,
    sector_filter,
    top_k,
    second_hop,
):
    selected_variant_row = (
        variant_comparison_df[variant_comparison_df["model_variant"] == selected_variant].head(1)
        if not variant_comparison_df.empty and "model_variant" in variant_comparison_df.columns
        else pd.DataFrame()
    )
    return {
        "selected_variant": {
            "id": selected_variant,
            "label": HYBRID_MODEL_VARIANTS.get(selected_variant, {}).get("label", selected_variant),
            "comparison_row": records_for_prompt(selected_variant_row, limit=1),
            "feature_manifest_summary": {
                "feature_count": to_serializable(feature_manifest.get("feature_count")),
                "candidate_feature_count": to_serializable(feature_manifest.get("candidate_feature_count")),
                "use_gnn": feature_manifest.get("use_gnn"),
                "gnn_cls_loss_weight": to_serializable(feature_manifest.get("gnn_cls_loss_weight")),
                "sample_features": feature_manifest.get("features", [])[:25],
            },
        },
        "current_view": {
            "ticker": ticker,
            "sector_filter": sector_filter,
            "top_neighbors": top_k,
            "include_second_hop": second_hop,
            "ticker_snapshot": {
                "pred_score_latest": to_serializable(ticker_attrs.get("pred_score_latest", np.nan)),
                "pred_score_pct_latest": to_serializable(ticker_attrs.get("pred_score_pct_latest", np.nan)),
                "pred_up_prob_latest": to_serializable(ticker_attrs.get("pred_up_prob_latest", np.nan)),
                "gnn_rank_score_latest": to_serializable(ticker_attrs.get("gnn_rank_score_latest", np.nan)),
                "mom_60": to_serializable(ticker_attrs.get("mom_60", np.nan)),
                "quality_score_proxy": to_serializable(ticker_attrs.get("quality_score_proxy", np.nan)),
                "growth_score_proxy": to_serializable(ticker_attrs.get("growth_score_proxy", np.nan)),
                "sentiment_score_proxy": to_serializable(ticker_attrs.get("sentiment_score_proxy", np.nan)),
                "last_surprise_pct": to_serializable(ticker_attrs.get("last_surprise_pct", np.nan)),
                "degree": to_serializable(G.degree(ticker) if ticker in G else np.nan),
                "weighted_degree": to_serializable(ticker_attrs.get("weighted_degree", np.nan)),
                "pagerank": to_serializable(ticker_attrs.get("pagerank", np.nan)),
                "sector": ticker_attrs.get("sector", "NA"),
                "industry": ticker_attrs.get("industry", "NA"),
            },
            "connected_neighbors": build_neighbor_payload(H, ticker, limit=8),
            "local_graph_nodes_top": records_for_prompt(
                nodes_df.sort_values("pred_score_latest", ascending=False),
                limit=10,
            ) if not nodes_df.empty and "pred_score_latest" in nodes_df.columns else records_for_prompt(nodes_df, limit=10),
            "local_graph_edges_top": records_for_prompt(edges_df, limit=12),
        },
        "recommendations": {
            "local": records_for_prompt(local_recommendations_df, limit=5),
            "global": records_for_prompt(global_recommendations_df, limit=8),
        },
        "model_summary": {
            "portfolio_metrics": {k: to_serializable(v) for k, v in portfolio_metrics.items()},
            "classification_metrics": {k: to_serializable(v) for k, v in classification_metrics.items()},
        },
        "model_variant_comparison_top": records_for_prompt(variant_comparison_df, limit=8),
        "baseline_summary_top": records_for_prompt(baseline_summary_df, limit=8),
        "recent_walkforward_windows": records_for_prompt(window_metrics_df.sort_values(window_metrics_df.columns[0]).tail(8), limit=8) if not window_metrics_df.empty else [],
    }


def call_openai_chat_completion(api_key, model, prompt_text, dashboard_payload, investor_context=""):
    user_text = (
        "Analyze this Stock Graph Explorer dashboard output and advise the investor.\n\n"
        f"Investor context:\n{investor_context or 'No extra investor context provided.'}\n\n"
        "Dashboard output JSON:\n"
        f"{json.dumps(dashboard_payload, indent=2)}"
    )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt_text},
            {"role": "user", "content": user_text},
        ],
        "temperature": 0.3,
    }

    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=90) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI API error ({err.code}): {body}") from err
    except urllib.error.URLError as err:
        raise RuntimeError(f"Network error calling OpenAI API: {err}") from err

    choices = data.get("choices", [])
    if not choices:
        raise RuntimeError("OpenAI API returned no choices.")

    message = choices[0].get("message", {})
    content = message.get("content", "")
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        content = "\n".join(parts)
    return content


# ============================================================
# Graph enrichment
# ============================================================
def attach_predictions_to_graph(G, old_pred_df, hybrid_pred_df, merged_latest_df):
    old_map = old_pred_df.set_index("ticker").to_dict(orient="index") if len(old_pred_df) else {}
    hybrid_map = hybrid_pred_df.set_index("ticker").to_dict(orient="index") if len(hybrid_pred_df) else {}
    merged_map = merged_latest_df.set_index("ticker").to_dict(orient="index") if len(merged_latest_df) else {}

    feature_cols_to_attach = [
        "sector", "industry", "sector_final", "industry_final", "av_sector", "av_industry",
        "quality_score_proxy", "valuation_score_proxy", "growth_score_proxy", "sentiment_score_proxy",
        "last_surprise_pct", "last_surprise", "last_reported_eps", "last_estimated_eps",
        "earnings_surprise_mean_4q", "earnings_surprise_std_4q", "earnings_surprise_positive_rate_4q",
        "earnings_yoy_growth_last", "days_since_last_earnings", "days_to_next_report",
        "news_count_1d", "news_count_7d", "news_count_30d",
        "news_sentiment_1d", "news_sentiment_7d", "news_sentiment_30d",
        "news_relevance_weighted_sentiment_30d", "news_sentiment_vol_30d",
        "news_buzz_z_proxy", "news_recentness_score",
        "market_cap", "market_cap_log", "ebitda", "pe_ratio", "peg_ratio", "book_value",
        "dividend_yield", "eps", "revenue_ttm", "revenue_ttm_log", "gross_profit_ttm",
        "quarterly_earnings_growth_yoy", "quarterly_revenue_growth_yoy", "analyst_target_price",
        "trailing_pe", "forward_pe", "price_to_sales_ratio_ttm", "price_to_book_ratio",
        "ev_to_revenue", "ev_to_ebitda", "beta", "week_52_high", "week_52_low",
        "moving_average_50d", "moving_average_200d",
        "shares_outstanding", "shares_float", "short_ratio", "short_percent_float",
        "percent_insiders", "percent_institutions", "profit_margin", "operating_margin_ttm",
        "return_on_assets_ttm", "return_on_equity_ttm",
        "debt_to_equity", "current_ratio", "quick_ratio",
        "ebitda_margin_proxy", "gross_margin_proxy", "analyst_target_upside", "short_interest_stress",
    ]

    for n, attrs in G.nodes(data=True):
        old_row = old_map.get(n, {})
        hyb_row = hybrid_map.get(n, {})
        mrg_row = merged_map.get(n, {})

        attrs["pred_ret_latest"] = (
            float(old_row.get("pred_ret_latest", np.nan))
            if pd.notna(old_row.get("pred_ret_latest", np.nan))
            else np.nan
        )
        attrs["pred_up_prob_latest"] = (
            float(hyb_row.get("gnn_up_prob_latest", np.nan))
            if pd.notna(hyb_row.get("gnn_up_prob_latest", np.nan))
            else (
                float(old_row.get("pred_up_prob_latest", np.nan))
                if pd.notna(old_row.get("pred_up_prob_latest", np.nan))
                else np.nan
            )
        )
        attrs["pred_score_pct_latest"] = (
            float(hyb_row.get("pred_score_pct_latest", np.nan))
            if pd.notna(hyb_row.get("pred_score_pct_latest", np.nan))
            else np.nan
        )
        attrs["gnn_rank_score_latest"] = (
            float(hyb_row.get("gnn_rank_score_latest", np.nan))
            if pd.notna(hyb_row.get("gnn_rank_score_latest", np.nan))
            else np.nan
        )
        attrs["pred_score_latest"] = (
            float(hyb_row.get("pred_score_latest", np.nan))
            if pd.notna(hyb_row.get("pred_score_latest", np.nan))
            else np.nan
        )

        for c in feature_cols_to_attach:
            if c in mrg_row:
                val = mrg_row.get(c)
                if c in ["sector", "industry", "sector_final", "industry_final", "av_sector", "av_industry"]:
                    if pd.notna(val):
                        attrs[c] = str(val)
                else:
                    try:
                        attrs[c] = float(val) if pd.notna(val) else np.nan
                    except Exception:
                        attrs[c] = np.nan

        # sector / industry preference order
        if pd.notna(mrg_row.get("sector", np.nan)):
            attrs["sector"] = str(mrg_row["sector"])
        elif pd.notna(mrg_row.get("sector_final", np.nan)):
            attrs["sector"] = str(mrg_row["sector_final"])
        elif pd.notna(hyb_row.get("sector", np.nan)):
            attrs["sector"] = str(hyb_row["sector"])
        elif pd.notna(mrg_row.get("av_sector", np.nan)):
            attrs["sector"] = str(mrg_row["av_sector"])
        else:
            attrs["sector"] = attrs.get("sector", "Unknown")

        if pd.notna(mrg_row.get("industry", np.nan)):
            attrs["industry"] = str(mrg_row["industry"])
        elif pd.notna(mrg_row.get("industry_final", np.nan)):
            attrs["industry"] = str(mrg_row["industry_final"])
        elif pd.notna(hyb_row.get("industry", np.nan)):
            attrs["industry"] = str(hyb_row["industry"])
        elif pd.notna(mrg_row.get("av_industry", np.nan)):
            attrs["industry"] = str(mrg_row["av_industry"])
        else:
            attrs["industry"] = attrs.get("industry", "Unknown")

    return G


# ============================================================
# Coloring
# ============================================================
def color_from_momentum(m):
    if pd.isna(m):
        return "#9e9e9e"
    if m >= 0.30:
        return "#00c853"
    if m >= 0.15:
        return "#43a047"
    if m >= 0.05:
        return "#7cb342"
    if m >= -0.05:
        return "#9e9e9e"
    if m >= -0.15:
        return "#fb8c00"
    return "#e53935"


def color_from_pred_ret(x):
    if pd.isna(x):
        return "#9e9e9e"
    if x >= 0.05:
        return "#00c853"
    if x >= 0.02:
        return "#43a047"
    if x >= 0.00:
        return "#7cb342"
    if x >= -0.02:
        return "#9e9e9e"
    if x >= -0.05:
        return "#fb8c00"
    return "#e53935"


def color_from_prob(p):
    if pd.isna(p):
        return "#9e9e9e"
    if p >= 0.70:
        return "#00c853"
    if p >= 0.60:
        return "#43a047"
    if p >= 0.52:
        return "#7cb342"
    if p >= 0.48:
        return "#9e9e9e"
    if p >= 0.40:
        return "#fb8c00"
    return "#e53935"


def color_from_pred_score(x):
    if pd.isna(x):
        return "#9e9e9e"
    if x >= 3.0:
        return "#00c853"
    if x >= 1.5:
        return "#43a047"
    if x >= 0.5:
        return "#7cb342"
    if x >= -0.5:
        return "#9e9e9e"
    if x >= -1.5:
        return "#fb8c00"
    return "#e53935"


def color_from_quality(x):
    if pd.isna(x):
        return "#9e9e9e"
    if x >= 0.20:
        return "#00c853"
    if x >= 0.08:
        return "#43a047"
    if x >= 0.00:
        return "#7cb342"
    if x >= -0.05:
        return "#9e9e9e"
    if x >= -0.15:
        return "#fb8c00"
    return "#e53935"


def color_from_sentiment(x):
    if pd.isna(x):
        return "#9e9e9e"
    if x >= 0.25:
        return "#00c853"
    if x >= 0.10:
        return "#43a047"
    if x >= 0.02:
        return "#7cb342"
    if x >= -0.02:
        return "#9e9e9e"
    if x >= -0.10:
        return "#fb8c00"
    return "#e53935"


def color_from_surprise(x):
    if pd.isna(x):
        return "#9e9e9e"
    if x >= 20:
        return "#00c853"
    if x >= 5:
        return "#43a047"
    if x >= 0:
        return "#7cb342"
    if x >= -5:
        return "#9e9e9e"
    if x >= -20:
        return "#fb8c00"
    return "#e53935"


def get_node_color(attrs, color_mode):
    if color_mode == "pred_ret":
        return color_from_pred_ret(attrs.get("pred_ret_latest", np.nan))
    if color_mode == "pred_up_prob":
        return color_from_prob(attrs.get("pred_up_prob_latest", np.nan))
    if color_mode == "pred_score":
        return color_from_pred_score(attrs.get("pred_score_latest", np.nan))
    if color_mode == "quality_score":
        return color_from_quality(attrs.get("quality_score_proxy", np.nan))
    if color_mode == "growth_score":
        return color_from_quality(attrs.get("growth_score_proxy", np.nan))
    if color_mode == "sentiment_score":
        return color_from_sentiment(attrs.get("sentiment_score_proxy", np.nan))
    if color_mode == "last_surprise_pct":
        return color_from_surprise(attrs.get("last_surprise_pct", np.nan))
    return color_from_momentum(attrs.get("mom_60", np.nan))


# ============================================================
# Subgraph
# ============================================================
def get_local_subgraph(G, ticker, top_k=80, second_hop=False, sort_mode="weight", sector_filter=None):
    if ticker not in G:
        return nx.Graph()

    keep = {ticker}

    def rank_key(base_node, nbr, sort_mode):
        attrs = G.nodes[nbr]
        w = float(G[base_node][nbr].get("weight", 0))
        pred_ret = float(attrs.get("pred_ret_latest", np.nan)) if pd.notna(attrs.get("pred_ret_latest", np.nan)) else -1e9
        pred_prob = float(attrs.get("pred_up_prob_latest", np.nan)) if pd.notna(attrs.get("pred_up_prob_latest", np.nan)) else -1e9
        pred_score = float(attrs.get("pred_score_latest", np.nan)) if pd.notna(attrs.get("pred_score_latest", np.nan)) else -1e9
        quality = float(attrs.get("quality_score_proxy", np.nan)) if pd.notna(attrs.get("quality_score_proxy", np.nan)) else -1e9
        sentiment = float(attrs.get("sentiment_score_proxy", np.nan)) if pd.notna(attrs.get("sentiment_score_proxy", np.nan)) else -1e9

        if sort_mode == "pred_ret":
            return pred_ret
        if sort_mode == "pred_up_prob":
            return pred_prob
        if sort_mode == "pred_score":
            return pred_score
        if sort_mode == "quality_score":
            return quality
        if sort_mode == "sentiment_score":
            return sentiment
        return w

    nbrs = []
    for nbr in G.neighbors(ticker):
        if sector_filter not in [None, "All"]:
            n_sector = G.nodes[nbr].get("sector", "Unknown")
            if n_sector != sector_filter:
                continue
        nbrs.append((nbr, rank_key(ticker, nbr, sort_mode)))

    nbrs.sort(key=lambda x: x[1], reverse=True)
    first_hop = [n for n, _ in nbrs[:top_k]]
    keep.update(first_hop)

    if second_hop:
        for n in first_hop:
            nbrs2 = []
            for nbr in G.neighbors(n):
                if nbr == ticker:
                    continue
                if sector_filter not in [None, "All"]:
                    n_sector = G.nodes[nbr].get("sector", "Unknown")
                    if n_sector != sector_filter:
                        continue
                nbrs2.append((nbr, rank_key(n, nbr, sort_mode)))

            nbrs2.sort(key=lambda x: x[1], reverse=True)
            keep.update([x for x, _ in nbrs2[:10]])

    H = G.subgraph(keep).copy()
    H.remove_nodes_from(list(nx.isolates(H)))
    return H


# ============================================================
# Tables
# ============================================================
def graph_tables(H):
    node_rows = []
    for n, attrs in H.nodes(data=True):
        node_rows.append({
            "ticker": n,
            "sector": attrs.get("sector", "NA"),
            "industry": attrs.get("industry", "NA"),
            "degree": H.degree(n),
            "weighted_degree": attrs.get("weighted_degree", np.nan),
            "pagerank": attrs.get("pagerank", np.nan),
            "vol_60": attrs.get("vol_60", np.nan),
            "mom_60": attrs.get("mom_60", np.nan),
            "mom_120": attrs.get("mom_120", np.nan),
            "nbr_resid_corr": attrs.get("nbr_resid_corr", np.nan),
            "nbr_factor_similarity": attrs.get("nbr_factor_similarity", np.nan),
            "pred_ret_latest": attrs.get("pred_ret_latest", np.nan),
            "pred_up_prob_latest": attrs.get("pred_up_prob_latest", np.nan),
            "pred_score_latest": attrs.get("pred_score_latest", np.nan),
            "pred_score_pct_latest": attrs.get("pred_score_pct_latest", np.nan),
            "gnn_rank_score_latest": attrs.get("gnn_rank_score_latest", np.nan),

            "quality_score_proxy": attrs.get("quality_score_proxy", np.nan),
            "growth_score_proxy": attrs.get("growth_score_proxy", np.nan),
            "sentiment_score_proxy": attrs.get("sentiment_score_proxy", np.nan),
            "last_surprise_pct": attrs.get("last_surprise_pct", np.nan),
            "news_buzz_z_proxy": attrs.get("news_buzz_z_proxy", np.nan),

            "market_cap": attrs.get("market_cap", np.nan),
            "pe_ratio": attrs.get("pe_ratio", np.nan),
            "forward_pe": attrs.get("forward_pe", np.nan),
            "ev_to_ebitda": attrs.get("ev_to_ebitda", np.nan),
            "profit_margin": attrs.get("profit_margin", np.nan),
            "return_on_equity_ttm": attrs.get("return_on_equity_ttm", np.nan),
            "debt_to_equity": attrs.get("debt_to_equity", np.nan),
            "current_ratio": attrs.get("current_ratio", np.nan),
            "quarterly_revenue_growth_yoy": attrs.get("quarterly_revenue_growth_yoy", np.nan),
            "quarterly_earnings_growth_yoy": attrs.get("quarterly_earnings_growth_yoy", np.nan),
        })

    edge_rows = []
    for u, v, attrs in H.edges(data=True):
        edge_rows.append({
            "source": u,
            "target": v,
            "weight": attrs.get("weight", np.nan),
            "raw_corr": attrs.get("raw_corr", np.nan),
            "resid_corr": attrs.get("resid_corr", np.nan),
            "factor_similarity": attrs.get("factor_similarity", np.nan),
        })

    nodes_df = pd.DataFrame(node_rows)

    edges_df = pd.DataFrame(edge_rows)
    if not edges_df.empty:
        edges_df = edges_df.sort_values("weight", ascending=False)

    return nodes_df, edges_df


def full_graph_node_table(G):
    rows = []
    for n, attrs in G.nodes(data=True):
        rows.append({
            "ticker": n,
            "sector": attrs.get("sector", "NA"),
            "industry": attrs.get("industry", "NA"),
            "degree": G.degree(n),
            "weighted_degree": attrs.get("weighted_degree", np.nan),
            "pagerank": attrs.get("pagerank", np.nan),
            "vol_60": attrs.get("vol_60", np.nan),
            "mom_60": attrs.get("mom_60", np.nan),
            "mom_120": attrs.get("mom_120", np.nan),

            "pred_ret_latest": attrs.get("pred_ret_latest", np.nan),
            "pred_up_prob_latest": attrs.get("pred_up_prob_latest", np.nan),
            "pred_score_latest": attrs.get("pred_score_latest", np.nan),
            "pred_score_pct_latest": attrs.get("pred_score_pct_latest", np.nan),
            "gnn_rank_score_latest": attrs.get("gnn_rank_score_latest", np.nan),

            "quality_score_proxy": attrs.get("quality_score_proxy", np.nan),
            "growth_score_proxy": attrs.get("growth_score_proxy", np.nan),
            "sentiment_score_proxy": attrs.get("sentiment_score_proxy", np.nan),
            "last_surprise_pct": attrs.get("last_surprise_pct", np.nan),
            "news_buzz_z_proxy": attrs.get("news_buzz_z_proxy", np.nan),

            "market_cap": attrs.get("market_cap", np.nan),
            "pe_ratio": attrs.get("pe_ratio", np.nan),
            "forward_pe": attrs.get("forward_pe", np.nan),
            "ev_to_ebitda": attrs.get("ev_to_ebitda", np.nan),
            "profit_margin": attrs.get("profit_margin", np.nan),
            "return_on_equity_ttm": attrs.get("return_on_equity_ttm", np.nan),
            "debt_to_equity": attrs.get("debt_to_equity", np.nan),
            "current_ratio": attrs.get("current_ratio", np.nan),
        })
    return pd.DataFrame(rows)


def build_screen_table(
    nodes_df,
    rank_by="pred_score_latest",
    min_degree=0,
    require_predictions=True,
    top_n=20,
    sector_filter="All",
    min_pred_score=None,
    min_up_prob=None,
):
    if nodes_df.empty:
        return nodes_df.copy()

    df = nodes_df.copy()
    df = df[df["degree"] >= min_degree].copy()

    if sector_filter not in [None, "All"] and "sector" in df.columns:
        df = df[df["sector"] == sector_filter].copy()

    if require_predictions:
        pred_cols = [c for c in ["pred_score_latest", "pred_up_prob_latest", "pred_ret_latest"] if c in df.columns]
        if pred_cols:
            df = df[df[pred_cols].notna().any(axis=1)].copy()

    if min_pred_score is not None and "pred_score_latest" in df.columns:
        df = df[df["pred_score_latest"] >= min_pred_score].copy()

    if min_up_prob is not None and "pred_up_prob_latest" in df.columns:
        df = df[df["pred_up_prob_latest"] >= min_up_prob].copy()

    if rank_by in df.columns:
        df[rank_by] = pd.to_numeric(df[rank_by], errors="coerce")
        df = df[df[rank_by].notna()].copy()
        df = df.sort_values(
            by=[rank_by, "degree", "ticker"],
            ascending=[False, False, True],
        )
    else:
        df = df.sort_values(
            by=["degree", "ticker"],
            ascending=[False, True],
        )

    return df.head(top_n).reset_index(drop=True)


def build_recommendations(screen_df, anchor_ticker=None, top_n=5):
    if screen_df.empty:
        return pd.DataFrame(columns=[
            "rank",
            "ticker",
            "sector",
            "pred_score_latest",
            "pred_score_pct_latest",
            "pred_up_prob_latest",
            "quality_score_proxy",
            "mom_60",
            "why_it_is_showing_up",
        ])

    df = screen_df.copy()
    if anchor_ticker is not None and "ticker" in df.columns:
        df = df[df["ticker"] != anchor_ticker].copy()

    if df.empty:
        return pd.DataFrame(columns=[
            "rank",
            "ticker",
            "sector",
            "pred_score_latest",
            "pred_score_pct_latest",
            "pred_up_prob_latest",
            "quality_score_proxy",
            "mom_60",
            "why_it_is_showing_up",
        ])

    df = df.head(top_n).copy().reset_index(drop=True)

    def _reason(row):
        reasons = []
        pct = pd.to_numeric(row.get("pred_score_pct_latest", np.nan), errors="coerce")
        up_prob = pd.to_numeric(row.get("pred_up_prob_latest", np.nan), errors="coerce")
        quality = pd.to_numeric(row.get("quality_score_proxy", np.nan), errors="coerce")
        growth = pd.to_numeric(row.get("growth_score_proxy", np.nan), errors="coerce")
        sentiment = pd.to_numeric(row.get("sentiment_score_proxy", np.nan), errors="coerce")
        momentum = pd.to_numeric(row.get("mom_60", np.nan), errors="coerce")
        degree = pd.to_numeric(row.get("degree", np.nan), errors="coerce")

        if pd.notna(pct):
            if pct >= 0.9:
                reasons.append("top-decile hybrid score")
            elif pct >= 0.75:
                reasons.append("strong hybrid rank")

        if pd.notna(up_prob) and up_prob >= 0.55:
            reasons.append("positive GNN up-probability")
        if pd.notna(quality) and quality > 0:
            reasons.append("positive quality profile")
        if pd.notna(growth) and growth > 0:
            reasons.append("positive growth profile")
        if pd.notna(sentiment) and sentiment > 0:
            reasons.append("supportive sentiment")
        if pd.notna(momentum):
            if momentum >= 0.15:
                reasons.append("strong 60d momentum")
            elif momentum >= 0.0:
                reasons.append("non-negative momentum")
        if pd.notna(degree) and degree >= 10:
            reasons.append("well-connected in graph")

        if not reasons:
            reasons.append("ranks highly on the selected screener settings")

        return ", ".join(reasons[:3])

    df["rank"] = np.arange(1, len(df) + 1)
    df["why_it_is_showing_up"] = df.apply(_reason, axis=1)

    return df[[
        "rank",
        "ticker",
        "sector",
        "pred_score_latest",
        "pred_score_pct_latest",
        "pred_up_prob_latest",
        "quality_score_proxy",
        "mom_60",
        "why_it_is_showing_up",
    ]]


# ============================================================
# Visualization
# ============================================================
def fmt_val(x, digits=4):
    return "NA" if pd.isna(x) else f"{x:.{digits}f}"


def fmt_big(x):
    if pd.isna(x):
        return "NA"
    x = float(x)
    if abs(x) >= 1e12:
        return f"{x/1e12:.2f}T"
    if abs(x) >= 1e9:
        return f"{x/1e9:.2f}B"
    if abs(x) >= 1e6:
        return f"{x/1e6:.2f}M"
    if abs(x) >= 1e3:
        return f"{x/1e3:.2f}K"
    return f"{x:.2f}"


def render_pyvis(H, show_labels=True, color_mode="mom_60"):
    net = Network(
        height="850px",
        width="100%",
        bgcolor="#111111",
        font_color="white",
        notebook=False,
        cdn_resources="in_line",
    )

    for n, attrs in H.nodes(data=True):
        degree = H.degree(n)

        node_color = get_node_color(attrs, color_mode)

        title = (
            f"<b>{n}</b><br>"
            f"sector: {attrs.get('sector', 'NA')}<br>"
            f"industry: {attrs.get('industry', 'NA')}<br>"
            f"degree: {degree}<br>"
            f"weighted_degree: {fmt_val(attrs.get('weighted_degree', np.nan))}<br>"
            f"pagerank: {fmt_val(attrs.get('pagerank', np.nan))}<br>"
            f"<hr>"
            f"mom_60: {fmt_val(attrs.get('mom_60', np.nan))}<br>"
            f"mom_120: {fmt_val(attrs.get('mom_120', np.nan))}<br>"
            f"vol_60: {fmt_val(attrs.get('vol_60', np.nan))}<br>"
            f"<hr>"
            f"pred_score_latest: {fmt_val(attrs.get('pred_score_latest', np.nan))}<br>"
            f"pred_score_pct_latest: {fmt_val(attrs.get('pred_score_pct_latest', np.nan))}<br>"
            f"gnn_rank_score_latest: {fmt_val(attrs.get('gnn_rank_score_latest', np.nan))}<br>"
            f"pred_up_prob_latest: {fmt_val(attrs.get('pred_up_prob_latest', np.nan))}<br>"
            f"<hr>"
            f"quality_score_proxy: {fmt_val(attrs.get('quality_score_proxy', np.nan))}<br>"
            f"growth_score_proxy: {fmt_val(attrs.get('growth_score_proxy', np.nan))}<br>"
            f"sentiment_score_proxy: {fmt_val(attrs.get('sentiment_score_proxy', np.nan))}<br>"
            f"last_surprise_pct: {fmt_val(attrs.get('last_surprise_pct', np.nan))}<br>"
            f"news_buzz_z_proxy: {fmt_val(attrs.get('news_buzz_z_proxy', np.nan))}<br>"
            f"<hr>"
            f"market_cap: {fmt_big(attrs.get('market_cap', np.nan))}<br>"
            f"pe_ratio: {fmt_val(attrs.get('pe_ratio', np.nan))}<br>"
            f"forward_pe: {fmt_val(attrs.get('forward_pe', np.nan))}<br>"
            f"ev_to_ebitda: {fmt_val(attrs.get('ev_to_ebitda', np.nan))}<br>"
            f"profit_margin: {fmt_val(attrs.get('profit_margin', np.nan))}<br>"
            f"roe_ttm: {fmt_val(attrs.get('return_on_equity_ttm', np.nan))}<br>"
            f"debt_to_equity: {fmt_val(attrs.get('debt_to_equity', np.nan))}<br>"
            f"current_ratio: {fmt_val(attrs.get('current_ratio', np.nan))}"
        )

        net.add_node(
            n,
            label=n if show_labels else "",
            title=title,
            color=node_color,
            value=max(10, min(40, 8 + degree)),
        )

    for u, v, attrs in H.edges(data=True):
        w = float(attrs.get("weight", 0))
        raw_c = float(attrs.get("raw_corr", 0))
        resid_c = float(attrs.get("resid_corr", 0))
        s = float(attrs.get("factor_similarity", 0))

        net.add_edge(
            u,
            v,
            value=max(1, 8 * w),
            title=(
                f"<b>{u} ↔ {v}</b><br>"
                f"weight: {w:.4f}<br>"
                f"raw_corr: {raw_c:.4f}<br>"
                f"resid_corr: {resid_c:.4f}<br>"
                f"factor_similarity: {s:.4f}"
            ),
        )

    net.set_options("""
    const options = {
      "physics": { "enabled": false },
      "interaction": {
        "hover": true,
        "navigationButtons": true,
        "keyboard": true
      },
      "nodes": {
        "shape": "dot",
        "font": { "size": 16 }
      },
      "edges": {
        "smooth": false
      }
    }
    """)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as tmp:
        net.save_graph(tmp.name)
        tmp_path = tmp.name

    with open(tmp_path, "r", encoding="utf-8") as f:
        html = f.read()

    os.unlink(tmp_path)
    click_script = """
    <script type="text/javascript">
    (function () {
      function redirectToTicker(ticker) {
        if (!ticker) return;
        try {
          const parentUrl = new URL(window.parent.location.href);
          parentUrl.searchParams.set("ticker", ticker);
          window.parent.location.href = parentUrl.toString();
        } catch (err) {
          console.log("ticker redirect failed", err);
        }
      }

      function bindNodeClicks() {
        if (typeof network === "undefined" || !network) {
          window.setTimeout(bindNodeClicks, 150);
          return;
        }
        if (window.__tickerClickBound) {
          return;
        }
        window.__tickerClickBound = true;
        network.on("click", function(params) {
          if (params && params.nodes && params.nodes.length > 0) {
            redirectToTicker(params.nodes[0]);
          }
        });
      }

      bindNodeClicks();
    })();
    </script>
    """
    html = html.replace("</body>", f"{click_script}</body>")
    return html


# ============================================================
# Load everything
# ============================================================
base_graph = load_graph(GRAPH_PATH)
old_pred_df = load_old_predictions(REG_PRED_PATH, CLS_PRED_PATH)
merged_latest_df = load_merged_latest_features(MERGED_DATASET_PATH)
variant_comparison_df = load_model_variant_comparison(HYBRID_VARIANT_COMPARISON_PATH)
available_variants = available_model_variants()

default_variant = "all_features_no_raw_av" if "all_features_no_raw_av" in available_variants else (
    "relative_av_only" if "relative_av_only" in available_variants else (
        available_variants[0] if available_variants else "all_features_no_raw_av"
    )
)


# ============================================================
# Sidebar
# ============================================================
st.sidebar.header("Controls")
selected_variant = st.sidebar.selectbox(
    "Hybrid model variant",
    options=available_variants or list(HYBRID_MODEL_VARIANTS.keys()),
    index=(available_variants or list(HYBRID_MODEL_VARIANTS.keys())).index(default_variant),
    format_func=lambda x: HYBRID_MODEL_VARIANTS.get(x, {}).get("label", x),
)

variant_paths = hybrid_variant_paths(selected_variant)
hybrid_pred_df = load_hybrid_predictions(variant_paths["predictions"])
baseline_summary_df = load_baseline_summary(variant_paths["baseline_summary"])
window_metrics_df = load_window_metrics(variant_paths["window_metrics"])
portfolio_metrics = load_json_file(variant_paths["portfolio_metrics"])
classification_metrics = load_json_file(variant_paths["classification_metrics"])
feature_manifest = load_feature_manifest(variant_paths["feature_manifest"])

G = attach_predictions_to_graph(base_graph.copy(), old_pred_df, hybrid_pred_df, merged_latest_df)
all_tickers = sorted(G.nodes())
sector_values = sorted(set(G.nodes[n].get("sector", "Unknown") for n in G.nodes()))
sector_values = ["All"] + [s for s in sector_values if pd.notna(s)]

query_ticker = get_query_param("ticker")
default_ticker = query_ticker if query_ticker in all_tickers else all_tickers[0]
ticker = st.sidebar.selectbox(
    "Ticker",
    all_tickers,
    index=all_tickers.index(default_ticker),
)
set_query_param("ticker", ticker)
max_neighbors = int(G.degree(ticker)) if ticker in G else 0
default_top_k = min(80, max_neighbors)
top_k = st.sidebar.slider("Top neighbors", 0, max_neighbors, default_top_k, 1)
second_hop = st.sidebar.checkbox("Include second hop", False)
show_labels = st.sidebar.checkbox("Show labels", True)

sector_filter = st.sidebar.selectbox("Sector filter", sector_values)

color_mode = st.sidebar.radio(
    "Node color",
    options=[
        "mom_60",
        "pred_score",
        "pred_ret",
        "pred_up_prob",
        "quality_score",
        "growth_score",
        "sentiment_score",
        "last_surprise_pct",
    ],
    format_func=lambda x: {
        "mom_60": "Momentum (60d)",
        "pred_score": "Hybrid model score",
        "pred_ret": "Predicted return",
        "pred_up_prob": "Predicted up probability",
        "quality_score": "Quality score",
        "growth_score": "Growth score",
        "sentiment_score": "Sentiment score",
        "last_surprise_pct": "Last earnings surprise %",
    }[x],
)

sort_mode = st.sidebar.radio(
    "Neighbor ranking",
    options=["weight", "pred_score", "pred_ret", "pred_up_prob", "quality_score", "sentiment_score"],
    format_func=lambda x: {
        "weight": "Edge weight",
        "pred_score": "Hybrid model score",
        "pred_ret": "Predicted return",
        "pred_up_prob": "Up probability",
        "quality_score": "Quality score",
        "sentiment_score": "Sentiment score",
    }[x],
)

st.sidebar.header("Local Screening")
screen_rank_by = st.sidebar.radio(
    "Local rank by",
    options=[
        "pred_score_latest",
        "pred_score_pct_latest",
        "pred_up_prob_latest",
        "pred_ret_latest",
        "quality_score_proxy",
        "growth_score_proxy",
        "sentiment_score_proxy",
        "last_surprise_pct",
        "degree",
    ],
    format_func=lambda x: {
        "pred_score_latest": "Hybrid model score",
        "pred_score_pct_latest": "Hybrid score percentile",
        "pred_up_prob_latest": "Up probability",
        "pred_ret_latest": "Predicted return",
        "quality_score_proxy": "Quality score",
        "growth_score_proxy": "Growth score",
        "sentiment_score_proxy": "Sentiment score",
        "last_surprise_pct": "Last surprise %",
        "degree": "Degree",
    }[x],
)
screen_top_n = st.sidebar.slider("Local top N", 5, 50, 20, 5)
screen_min_degree = st.sidebar.slider("Local minimum degree", 0, 50, 0, 1)
screen_require_predictions = st.sidebar.checkbox("Local: only names with predictions", True)

st.sidebar.header("Global Screening")
global_rank_by = st.sidebar.radio(
    "Global rank by",
    options=[
        "pred_score_latest",
        "pred_score_pct_latest",
        "pred_up_prob_latest",
        "pred_ret_latest",
        "quality_score_proxy",
        "growth_score_proxy",
        "sentiment_score_proxy",
        "last_surprise_pct",
        "degree",
    ],
    format_func=lambda x: {
        "pred_score_latest": "Hybrid model score",
        "pred_score_pct_latest": "Hybrid score percentile",
        "pred_up_prob_latest": "Up probability",
        "pred_ret_latest": "Predicted return",
        "quality_score_proxy": "Quality score",
        "growth_score_proxy": "Growth score",
        "sentiment_score_proxy": "Sentiment score",
        "last_surprise_pct": "Last surprise %",
        "degree": "Degree",
    }[x],
)
global_top_n = st.sidebar.slider("Global top N", 10, 200, 50, 10)
global_min_degree = st.sidebar.slider("Global minimum degree", 0, 100, 0, 1)
global_require_predictions = st.sidebar.checkbox("Global: only names with predictions", True)

st.sidebar.header("Prediction Filters")
min_pred_score_enabled = st.sidebar.checkbox("Apply min hybrid score filter", False)
min_pred_score = st.sidebar.number_input("Min hybrid score", value=0.0, step=0.25) if min_pred_score_enabled else None

min_up_prob_enabled = st.sidebar.checkbox("Apply min up-probability filter", False)
min_up_prob = st.sidebar.slider("Min up probability", 0.0, 1.0, 0.5, 0.01) if min_up_prob_enabled else None


# ============================================================
# Main graph
# ============================================================
H = get_local_subgraph(
    G,
    ticker,
    top_k=top_k,
    second_hop=second_hop,
    sort_mode=sort_mode,
    sector_filter=sector_filter,
)

ticker_attrs = G.nodes[ticker]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Nodes shown", H.number_of_nodes())
c2.metric("Edges shown", H.number_of_edges())
c3.metric(f"{ticker} hybrid score", fmt_val(ticker_attrs.get("pred_score_latest", np.nan)))
c4.metric(
    f"{ticker} hybrid up prob",
    "NA" if pd.isna(ticker_attrs.get("pred_up_prob_latest", np.nan)) else f"{ticker_attrs.get('pred_up_prob_latest', np.nan):.2%}"
)

sub1, sub2, sub3, sub4 = st.columns(4)
with sub1:
    pct = ticker_attrs.get("pred_score_pct_latest", np.nan)
    pct_text = "NA" if pd.isna(pct) else f"{pct:.1%}"
    st.write(f"**{ticker} hybrid percentile:** {pct_text}")
with sub2:
    st.write(f"**{ticker} 60d momentum:** {fmt_val(ticker_attrs.get('mom_60', np.nan))}")
with sub3:
    st.write(f"**{ticker} sector:** {ticker_attrs.get('sector', 'NA')}")
with sub4:
    st.write(f"**{ticker} quality score:** {fmt_val(ticker_attrs.get('quality_score_proxy', np.nan))}")

html = render_pyvis(H, show_labels=show_labels, color_mode=color_mode)
components.html(html, height=900, scrolling=True)

nodes_df, edges_df = graph_tables(H)
screen_df = build_screen_table(
    nodes_df,
    rank_by=screen_rank_by,
    min_degree=screen_min_degree,
    require_predictions=screen_require_predictions,
    top_n=screen_top_n,
    sector_filter=sector_filter,
    min_pred_score=min_pred_score,
    min_up_prob=min_up_prob,
)

global_nodes_df = full_graph_node_table(G)
global_screen_df = build_screen_table(
    global_nodes_df,
    rank_by=global_rank_by,
    min_degree=global_min_degree,
    require_predictions=global_require_predictions,
    top_n=global_top_n,
    sector_filter=sector_filter,
    min_pred_score=min_pred_score,
    min_up_prob=min_up_prob,
)
local_recommendations_df = build_recommendations(screen_df, anchor_ticker=ticker, top_n=5)
global_recommendations_df = build_recommendations(global_screen_df, anchor_ticker=None, top_n=8)
ai_dashboard_payload = build_ai_dashboard_payload(
    selected_variant=selected_variant,
    ticker=ticker,
    ticker_attrs=ticker_attrs,
    H=H,
    nodes_df=nodes_df,
    edges_df=edges_df,
    local_recommendations_df=local_recommendations_df,
    global_recommendations_df=global_recommendations_df,
    portfolio_metrics=portfolio_metrics,
    classification_metrics=classification_metrics,
    baseline_summary_df=baseline_summary_df,
    window_metrics_df=window_metrics_df,
    variant_comparison_df=variant_comparison_df,
    feature_manifest=feature_manifest,
    sector_filter=sector_filter,
    top_k=top_k,
    second_hop=second_hop,
)


# ============================================================
# Tabs
# ============================================================
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9, tab10 = st.tabs([
    "AI Analyst",
    "Recommendations",
    "Top Opportunities",
    "Global Screener",
    "Model Summary",
    "Model Variants",
    "Baselines",
    "Walk-Forward Windows",
    "Nodes",
    "Edges",
])

with tab1:
    st.subheader("AI Analyst")
    st.caption("Use your own OpenAI API key to analyze the current dashboard state and get an investment-style recommendation memo.")

    api_key_input = st.text_input("OpenAI API key", type="password", key="openai_api_key_input")
    model_input = st.text_input("OpenAI model", value="gpt-4.1-mini", key="openai_model_input")
    investor_context = st.text_area(
        "Investor context",
        placeholder="Example: Moderate risk tolerance, 3-5 year horizon, taxable account, prefers industrials and quality compounders.",
        key="openai_investor_context",
        height=100,
    )

    run_ai_analysis = st.button("Analyze current dashboard", key="run_ai_dashboard_analysis")

    with st.expander("Prompt used"):
        st.code(AI_ANALYST_PROMPT, language="text")

    with st.expander("Dashboard payload sent to the model"):
        st.json(ai_dashboard_payload)

    if run_ai_analysis:
        if not api_key_input.strip():
            st.warning("Enter an OpenAI API key to run the AI analysis.")
        elif not model_input.strip():
            st.warning("Enter a model name.")
        else:
            with st.spinner("Requesting AI analysis..."):
                try:
                    analysis_text = call_openai_chat_completion(
                        api_key=api_key_input.strip(),
                        model=model_input.strip(),
                        prompt_text=AI_ANALYST_PROMPT,
                        dashboard_payload=ai_dashboard_payload,
                        investor_context=investor_context.strip(),
                    )
                    st.session_state["ai_dashboard_analysis_output"] = analysis_text
                except Exception as exc:
                    st.error(str(exc))

    ai_output = st.session_state.get("ai_dashboard_analysis_output")
    if ai_output:
        st.markdown(ai_output)

with tab2:
    st.subheader("Recommendations")
    st.caption(
        f"Selected variant: {HYBRID_MODEL_VARIANTS.get(selected_variant, {}).get('label', selected_variant)}"
    )

    rec1, rec2 = st.columns(2)
    with rec1:
        st.write(f"**Closest names around {ticker}**")
        if local_recommendations_df.empty:
            st.info("No local recommendations available for the current graph and filters.")
        else:
            st.dataframe(local_recommendations_df, use_container_width=True)

    with rec2:
        st.write("**Best names in the full graph**")
        if global_recommendations_df.empty:
            st.info("No global recommendations available for the current filters.")
        else:
            st.dataframe(global_recommendations_df, use_container_width=True)

    top_pick = global_recommendations_df.iloc[0] if not global_recommendations_df.empty else None
    if top_pick is not None:
        st.write(
            f"**Current top global pick:** `{top_pick['ticker']}` in `{top_pick['sector']}`"
            f" because it has a hybrid score of `{fmt_val(top_pick['pred_score_latest'])}`,"
            f" a universe percentile of `{top_pick['pred_score_pct_latest']:.1%}`,"
            f" and shows `{top_pick['why_it_is_showing_up']}`."
        )

with tab3:
    st.subheader("Top opportunities in visible subgraph")
    st.dataframe(screen_df, use_container_width=True)
    st.download_button(
        "Download local top opportunities CSV",
        data=screen_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{ticker}_top_opportunities.csv",
        mime="text/csv",
    )

with tab4:
    st.subheader("Top opportunities in full graph")
    st.dataframe(global_screen_df, use_container_width=True)
    st.download_button(
        "Download global screener CSV",
        data=global_screen_df.to_csv(index=False).encode("utf-8"),
        file_name="global_top_opportunities.csv",
        mime="text/csv",
    )

with tab5:
    st.subheader("Hybrid model summary")
    st.caption(f"Selected variant: {HYBRID_MODEL_VARIANTS.get(selected_variant, {}).get('label', selected_variant)}")

    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Avg net return", fmt_val(portfolio_metrics.get("avg_net_return", np.nan)))
    a2.metric("Net Sharpe", fmt_val(portfolio_metrics.get("net_sharpe", np.nan)))
    a3.metric("Hit rate", fmt_val(portfolio_metrics.get("hit_rate", np.nan)))
    a4.metric("Max drawdown", fmt_val(portfolio_metrics.get("max_drawdown_net", np.nan)))

    b1, b2, b3 = st.columns(3)
    b1.metric("Classification accuracy", fmt_val(classification_metrics.get("accuracy_at_0.5", np.nan)))
    b2.metric("ROC AUC", fmt_val(classification_metrics.get("roc_auc", np.nan)))
    b3.metric("Avg turnover", fmt_val(portfolio_metrics.get("avg_turnover", np.nan)))

    st.write("**Portfolio metrics JSON**")
    st.json(portfolio_metrics)

    st.write("**Classification metrics JSON**")
    st.json(classification_metrics)

with tab6:
    st.subheader("Model variant comparison")
    if variant_comparison_df.empty:
        st.info("No model variant comparison found.")
    else:
        st.dataframe(variant_comparison_df, use_container_width=True)
        selected_variant_row = variant_comparison_df[
            variant_comparison_df["model_variant"] == selected_variant
        ]
        best_variant_row = variant_comparison_df.iloc[0]

        v1, v2, v3 = st.columns(3)
        v1.metric("Selected variant", HYBRID_MODEL_VARIANTS.get(selected_variant, {}).get("label", selected_variant))
        v2.metric("Selected avg net return", fmt_val(
            selected_variant_row.iloc[0]["avg_net_return"] if not selected_variant_row.empty else np.nan
        ))
        v3.metric("Best variant", best_variant_row.get("display_name", best_variant_row.get("model_variant", "NA")))

        st.download_button(
            "Download model variant comparison CSV",
            data=variant_comparison_df.to_csv(index=False).encode("utf-8"),
            file_name="model_variant_comparison.csv",
            mime="text/csv",
        )

    st.write("**Selected variant feature manifest**")
    if feature_manifest:
        manifest_cols = st.columns(4)
        manifest_cols[0].metric("Feature count", feature_manifest.get("feature_count", "NA"))
        manifest_cols[1].metric("Candidate features", feature_manifest.get("candidate_feature_count", "NA"))
        manifest_cols[2].metric("Variant", feature_manifest.get("display_name", "NA"))
        manifest_cols[3].metric("Variant id", feature_manifest.get("model_variant", "NA"))

        feature_list = feature_manifest.get("features", [])
        st.dataframe(pd.DataFrame({"feature": feature_list}), use_container_width=True)
        st.caption(f"Variant outputs: `{variant_paths['dir']}`")
        st.download_button(
            "Download selected feature list CSV",
            data=pd.DataFrame({"feature": feature_list}).to_csv(index=False).encode("utf-8"),
            file_name=f"{selected_variant}_features.csv",
            mime="text/csv",
        )
    else:
        st.info("No feature manifest found for the selected variant.")

with tab7:
    st.subheader("Hybrid model vs baselines")
    if baseline_summary_df.empty:
        st.info("No aggregate baseline summary found.")
    else:
        st.dataframe(baseline_summary_df, use_container_width=True)

        best_row = baseline_summary_df.iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("Best score", best_row.get("score_col", "NA"))
        m2.metric(
            "Best avg net return",
            fmt_val(best_row.get("avg_net_return", np.nan))
        )
        m3.metric(
            "Best net Sharpe",
            fmt_val(best_row.get("net_sharpe", np.nan))
        )

        st.download_button(
            "Download baseline summary CSV",
            data=baseline_summary_df.to_csv(index=False).encode("utf-8"),
            file_name="aggregate_baseline_summary.csv",
            mime="text/csv",
        )

with tab8:
    st.subheader("Walk-forward window metrics")
    if window_metrics_df.empty:
        st.info("No walk-forward window metrics found.")
    else:
        st.dataframe(window_metrics_df, use_container_width=True)
        st.download_button(
            "Download walk-forward metrics CSV",
            data=window_metrics_df.to_csv(index=False).encode("utf-8"),
            file_name="walkforward_window_metrics.csv",
            mime="text/csv",
        )

with tab9:
    st.dataframe(nodes_df, use_container_width=True)
    st.download_button(
        "Download visible nodes CSV",
        data=nodes_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{ticker}_visible_nodes.csv",
        mime="text/csv",
    )

with tab10:
    st.dataframe(edges_df, use_container_width=True)
    st.download_button(
        "Download visible edges CSV",
        data=edges_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{ticker}_visible_edges.csv",
        mime="text/csv",
    )
