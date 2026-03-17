# fetch_alpha_vantage_features.py
#
# Purpose:
#   Fetch Alpha Vantage features for a stock universe and merge them into a
#   node-feature table that can be used by your graph builder.
#
# What it pulls:
#   1) Company overview / valuation / quality metrics
#   2) Earnings surprise features
#   3) Lightweight news sentiment features
#
# Output:
#   alpha_vantage_features_latest.csv
#
# Usage:
#   export ALPHAVANTAGE_API_KEY="YOUR_KEY"
#   python fetch_alpha_vantage_features.py
#
# Or:
#   python fetch_alpha_vantage_features.py --tickers tickers.csv --out alpha_vantage_features_latest.csv
#
# Notes:
#   - Alpha Vantage free tier is rate-limited. This script has a rate limiter + local cache.
#   - For large universes, run incrementally and reuse cache.
#   - Expects tickers.csv with at least a `ticker` column.
#
# Optional integration:
#   Merge output into your `latest_meta` or training dataset on `ticker`.

import os
import re
import json
import math
import time
import argparse
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import requests


# =========================
# Config
# =========================
DEFAULT_TICKERS_CSV = "tickers.csv"
DEFAULT_OUT_CSV = "alpha_vantage_features_latest.csv"

CACHE_DIR = ".av_cache"
BASE_URL = "https://www.alphavantage.co/query"

# Free-tier-safe defaults. Adjust if you have premium access.
CALLS_PER_MINUTE = 70
REQUEST_TIMEOUT = 30
MAX_RETRIES = 4
RETRY_SLEEP_SEC = 5

# What to fetch
FETCH_OVERVIEW = True
FETCH_EARNINGS = True
FETCH_NEWS_SENTIMENT = True

# News window
NEWS_LOOKBACK_DAYS = 30
NEWS_LIMIT = 200

# Staleness control
CACHE_TTL_HOURS = 24


# =========================
# Helpers
# =========================
def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def parse_float(x: Any, default=np.nan) -> float:
    if x is None:
        return default
    if isinstance(x, (int, float, np.number)):
        return float(x)
    s = str(x).strip()
    if s == "" or s.lower() in {"none", "null", "nan", "n/a", "-"}:
        return default
    s = s.replace(",", "")
    try:
        return float(s)
    except Exception:
        return default


def parse_int(x: Any, default=np.nan) -> float:
    val = parse_float(x, default=default)
    if pd.isna(val):
        return default
    return int(val)


def safe_div(a: float, b: float, default=np.nan) -> float:
    try:
        if pd.isna(a) or pd.isna(b) or b == 0:
            return default
        return a / b
    except Exception:
        return default


def sigmoid_clip(x: float, scale: float = 1.0) -> float:
    if pd.isna(x):
        return np.nan
    z = np.clip(x / max(scale, 1e-8), -20, 20)
    return 1.0 / (1.0 + np.exp(-z))


def load_ticker_meta(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "ticker" not in df.columns:
        raise ValueError(f"{csv_path} must contain a 'ticker' column")

    df["ticker"] = (
        df["ticker"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    if "sector" not in df.columns:
        df["sector"] = "Unknown"
    if "industry" not in df.columns:
        df["industry"] = "Unknown"

    df["sector"] = df["sector"].fillna("Unknown").astype(str).str.strip()
    df["industry"] = df["industry"].fillna("Unknown").astype(str).str.strip()

    df = df.dropna(subset=["ticker"]).drop_duplicates(subset=["ticker"]).reset_index(drop=True)
    return df[["ticker", "sector", "industry"]]


def quarter_label_to_date(s: Any) -> Optional[pd.Timestamp]:
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None

    # Examples Alpha Vantage often uses:
    # "2025-12-31"
    # "2025-09-30"
    try:
        return pd.to_datetime(s, errors="coerce")
    except Exception:
        return None


def iso_compact(dt: datetime) -> str:
    return dt.strftime("%Y%m%dT%H%M")


def clean_filename(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)


# =========================
# Rate limiter
# =========================
class SimpleRateLimiter:
    def __init__(self, calls_per_minute: int):
        self.min_interval = 60.0 / max(calls_per_minute, 1)
        self.last_call_ts = 0.0

    def wait(self) -> None:
        now = time.time()
        elapsed = now - self.last_call_ts
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self.last_call_ts = time.time()


# =========================
# Alpha Vantage client
# =========================
class AlphaVantageClient:
    def __init__(
        self,
        api_key: str,
        cache_dir: str = CACHE_DIR,
        calls_per_minute: int = CALLS_PER_MINUTE,
        cache_ttl_hours: int = CACHE_TTL_HOURS,
    ):
        self.api_key = api_key
        self.cache_dir = cache_dir
        self.cache_ttl = timedelta(hours=cache_ttl_hours)
        self.rate_limiter = SimpleRateLimiter(calls_per_minute)
        ensure_dir(self.cache_dir)
        self.session = requests.Session()

    def _cache_path(self, function: str, params: Dict[str, Any]) -> str:
        payload = {"function": function, **params}
        key = clean_filename(json.dumps(payload, sort_keys=True))
        return os.path.join(self.cache_dir, f"{key}.json")

    def _read_cache(self, path: str) -> Optional[Dict[str, Any]]:
        if not os.path.exists(path):
            return None
        try:
            mtime = datetime.fromtimestamp(os.path.getmtime(path), tz=timezone.utc)
            if now_utc() - mtime > self.cache_ttl:
                return None
            with open(path, "r") as f:
                return json.load(f)
        except Exception:
            return None

    def _write_cache(self, path: str, data: Dict[str, Any]) -> None:
        tmp = f"{path}.tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, path)

    def query(self, function: str, **params) -> Dict[str, Any]:
        cache_path = self._cache_path(function, params)
        cached = self._read_cache(cache_path)
        if cached is not None:
            return cached

        query_params = {"function": function, "apikey": self.api_key, **params}

        last_err = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                self.rate_limiter.wait()
                r = self.session.get(BASE_URL, params=query_params, timeout=REQUEST_TIMEOUT)
                r.raise_for_status()
                data = r.json()

                # Alpha Vantage throttling / errors often appear as "Note" / "Information" / "Error Message"
                if isinstance(data, dict):
                    if "Error Message" in data:
                        raise RuntimeError(f"Alpha Vantage error: {data['Error Message']}")
                    if "Information" in data and "rate limit" in str(data["Information"]).lower():
                        raise RuntimeError(f"Alpha Vantage rate limit: {data['Information']}")
                    if "Note" in data and "call frequency" in str(data["Note"]).lower():
                        raise RuntimeError(f"Alpha Vantage throttle note: {data['Note']}")

                self._write_cache(cache_path, data)
                return data

            except Exception as e:
                last_err = e
                sleep_sec = RETRY_SLEEP_SEC * attempt
                print(f"[WARN] {function} {params} failed on attempt {attempt}/{MAX_RETRIES}: {e}")
                time.sleep(sleep_sec)

        raise RuntimeError(f"Failed Alpha Vantage call after retries: {function} {params} :: {last_err}")

    def get_overview(self, symbol: str) -> Dict[str, Any]:
        return self.query("OVERVIEW", symbol=symbol)

    def get_earnings(self, symbol: str) -> Dict[str, Any]:
        return self.query("EARNINGS", symbol=symbol)

    def get_news_sentiment(
        self,
        symbol: str,
        time_from: Optional[str] = None,
        time_to: Optional[str] = None,
        limit: int = NEWS_LIMIT,
    ) -> Dict[str, Any]:
        params = {"tickers": symbol, "limit": limit, "sort": "LATEST"}
        if time_from:
            params["time_from"] = time_from
        if time_to:
            params["time_to"] = time_to
        return self.query("NEWS_SENTIMENT", **params)


# =========================
# Feature extraction
# =========================
def extract_overview_features(symbol: str, data: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(data, dict) or len(data) == 0:
        return {"ticker": symbol}

    out = {"ticker": symbol}

    # Common overview fields from Alpha Vantage
    out["av_sector"] = str(data.get("Sector", "")).strip() or None
    out["av_industry"] = str(data.get("Industry", "")).strip() or None
    out["asset_type"] = str(data.get("AssetType", "")).strip() or None
    out["exchange"] = str(data.get("Exchange", "")).strip() or None
    out["currency"] = str(data.get("Currency", "")).strip() or None
    out["country"] = str(data.get("Country", "")).strip() or None

    out["market_cap"] = parse_float(data.get("MarketCapitalization"))
    out["ebitda"] = parse_float(data.get("EBITDA"))
    out["pe_ratio"] = parse_float(data.get("PERatio"))
    out["peg_ratio"] = parse_float(data.get("PEGRatio"))
    out["book_value"] = parse_float(data.get("BookValue"))
    out["dividend_per_share"] = parse_float(data.get("DividendPerShare"))
    out["dividend_yield"] = parse_float(data.get("DividendYield"))
    out["eps"] = parse_float(data.get("EPS"))
    out["revenue_ttm"] = parse_float(data.get("RevenueTTM"))
    out["gross_profit_ttm"] = parse_float(data.get("GrossProfitTTM"))
    out["diluted_eps_ttm"] = parse_float(data.get("DilutedEPSTTM"))
    out["quarterly_earnings_growth_yoy"] = parse_float(data.get("QuarterlyEarningsGrowthYOY"))
    out["quarterly_revenue_growth_yoy"] = parse_float(data.get("QuarterlyRevenueGrowthYOY"))
    out["analyst_target_price"] = parse_float(data.get("AnalystTargetPrice"))
    out["trailing_pe"] = parse_float(data.get("TrailingPE"))
    out["forward_pe"] = parse_float(data.get("ForwardPE"))
    out["price_to_sales_ratio_ttm"] = parse_float(data.get("PriceToSalesRatioTTM"))
    out["price_to_book_ratio"] = parse_float(data.get("PriceToBookRatio"))
    out["ev_to_revenue"] = parse_float(data.get("EVToRevenue"))
    out["ev_to_ebitda"] = parse_float(data.get("EVToEBITDA"))
    out["beta"] = parse_float(data.get("Beta"))
    out["week_52_high"] = parse_float(data.get("52WeekHigh"))
    out["week_52_low"] = parse_float(data.get("52WeekLow"))
    out["moving_average_50d"] = parse_float(data.get("50DayMovingAverage"))
    out["moving_average_200d"] = parse_float(data.get("200DayMovingAverage"))
    out["shares_outstanding"] = parse_float(data.get("SharesOutstanding"))
    out["shares_float"] = parse_float(data.get("SharesFloat"))
    out["shares_short"] = parse_float(data.get("SharesShort"))
    out["shares_short_prior_month"] = parse_float(data.get("SharesShortPriorMonth"))
    out["short_ratio"] = parse_float(data.get("ShortRatio"))
    out["short_percent_outstanding"] = parse_float(data.get("ShortPercentOutstanding"))
    out["short_percent_float"] = parse_float(data.get("ShortPercentFloat"))
    out["percent_insiders"] = parse_float(data.get("PercentInsiders"))
    out["percent_institutions"] = parse_float(data.get("PercentInstitutions"))
    out["profit_margin"] = parse_float(data.get("ProfitMargin"))
    out["operating_margin_ttm"] = parse_float(data.get("OperatingMarginTTM"))
    out["return_on_assets_ttm"] = parse_float(data.get("ReturnOnAssetsTTM"))
    out["return_on_equity_ttm"] = parse_float(data.get("ReturnOnEquityTTM"))
    out["revenue_per_share_ttm"] = parse_float(data.get("RevenuePerShareTTM"))
    out["debt_to_equity"] = parse_float(data.get("DebtToEquity"))
    out["current_ratio"] = parse_float(data.get("CurrentRatio"))
    out["quick_ratio"] = parse_float(data.get("QuickRatio"))

    # Derived fields
    out["market_cap_log"] = np.log1p(max(out["market_cap"], 0)) if not pd.isna(out["market_cap"]) else np.nan
    out["revenue_ttm_log"] = np.log1p(max(out["revenue_ttm"], 0)) if not pd.isna(out["revenue_ttm"]) else np.nan
    out["ebitda_margin_proxy"] = safe_div(out["ebitda"], out["revenue_ttm"])
    out["gross_margin_proxy"] = safe_div(out["gross_profit_ttm"], out["revenue_ttm"])
    out["analyst_target_upside"] = safe_div(out["analyst_target_price"], np.nan)  # placeholder until merged with market price
    out["short_interest_stress"] = out["short_percent_float"]

    return out


def extract_earnings_features(symbol: str, data: Dict[str, Any]) -> Dict[str, Any]:
    out = {
        "ticker": symbol,
        "last_reported_eps": np.nan,
        "last_estimated_eps": np.nan,
        "last_surprise": np.nan,
        "last_surprise_pct": np.nan,
        "earnings_surprise_mean_4q": np.nan,
        "earnings_surprise_std_4q": np.nan,
        "earnings_surprise_positive_rate_4q": np.nan,
        "earnings_yoy_growth_last": np.nan,
        "days_since_last_earnings": np.nan,
        "days_to_next_report": np.nan,
    }

    if not isinstance(data, dict):
        return out

    quarterly = data.get("quarterlyEarnings", [])
    if not isinstance(quarterly, list) or len(quarterly) == 0:
        return out

    df = pd.DataFrame(quarterly).copy()
    if df.empty:
        return out

    date_col = None
    for candidate in ["reportedDate", "fiscalDateEnding"]:
        if candidate in df.columns:
            date_col = candidate
            break

    if date_col is None:
        return out

    df["report_date"] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.sort_values("report_date").reset_index(drop=True)

    for col in ["reportedEPS", "estimatedEPS", "surprise", "surprisePercentage"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    latest = df.dropna(subset=["report_date"]).iloc[-1]

    out["last_reported_eps"] = parse_float(latest.get("reportedEPS"))
    out["last_estimated_eps"] = parse_float(latest.get("estimatedEPS"))
    out["last_surprise"] = parse_float(latest.get("surprise"))
    out["last_surprise_pct"] = parse_float(latest.get("surprisePercentage"))
    out["days_since_last_earnings"] = (now_utc().date() - latest["report_date"].date()).days

    tail = df.tail(4).copy()
    if "surprisePercentage" in tail.columns:
        sp = pd.to_numeric(tail["surprisePercentage"], errors="coerce")
        out["earnings_surprise_mean_4q"] = sp.mean()
        out["earnings_surprise_std_4q"] = sp.std(ddof=0)
        out["earnings_surprise_positive_rate_4q"] = (sp > 0).mean()

    # YoY EPS growth from latest vs 4 quarters back if possible
    if len(df) >= 5:
        prev_y = df.iloc[-5]
        latest_eps = parse_float(latest.get("reportedEPS"))
        prev_eps = parse_float(prev_y.get("reportedEPS"))
        if not pd.isna(latest_eps) and not pd.isna(prev_eps) and abs(prev_eps) > 1e-8:
            out["earnings_yoy_growth_last"] = (latest_eps / prev_eps) - 1.0

    # Try annual earnings / future dates if present
    # Alpha Vantage earnings endpoint is not a formal calendar endpoint, so next-report may be unavailable.
    # We leave it NaN unless later extended with an earnings calendar source.

    return out


def _parse_sentiment_value(x: Any) -> float:
    val = parse_float(x, default=np.nan)
    if not pd.isna(val):
        return val

    # Fallback if API returns labels
    s = str(x).strip().lower()
    mapping = {
        "bearish": -1.0,
        "somewhat-bearish": -0.5,
        "neutral": 0.0,
        "somewhat-bullish": 0.5,
        "bullish": 1.0,
    }
    return mapping.get(s, np.nan)


def extract_news_features(symbol: str, data: Dict[str, Any]) -> Dict[str, Any]:
    out = {
        "ticker": symbol,
        "news_count_1d": 0.0,
        "news_count_7d": 0.0,
        "news_count_30d": 0.0,
        "news_sentiment_1d": np.nan,
        "news_sentiment_7d": np.nan,
        "news_sentiment_30d": np.nan,
        "news_relevance_weighted_sentiment_30d": np.nan,
        "news_sentiment_vol_30d": np.nan,
        "news_buzz_z_proxy": np.nan,
        "news_recentness_score": np.nan,
    }

    if not isinstance(data, dict):
        return out

    feed = data.get("feed", [])
    if not isinstance(feed, list) or len(feed) == 0:
        return out

    rows: List[Dict[str, Any]] = []
    now = now_utc()

    for article in feed:
        published = article.get("time_published")
        published_dt = pd.to_datetime(published, format="%Y%m%dT%H%M%S", errors="coerce", utc=True)

        overall_sent = _parse_sentiment_value(article.get("overall_sentiment_score"))
        ticker_sent = np.nan
        ticker_rel = np.nan

        ticker_items = article.get("ticker_sentiment", [])
        if isinstance(ticker_items, list):
            for item in ticker_items:
                if str(item.get("ticker", "")).upper() == symbol.upper():
                    ticker_sent = _parse_sentiment_value(item.get("ticker_sentiment_score"))
                    ticker_rel = parse_float(item.get("relevance_score"))
                    break

        sent = ticker_sent if not pd.isna(ticker_sent) else overall_sent
        rel = ticker_rel if not pd.isna(ticker_rel) else 1.0

        rows.append(
            {
                "published_dt": published_dt,
                "sentiment": sent,
                "relevance": rel,
            }
        )

    df = pd.DataFrame(rows)
    df = df.dropna(subset=["published_dt"]).sort_values("published_dt")
    if df.empty:
        return out

    df["days_ago"] = (now - df["published_dt"]).dt.total_seconds() / 86400.0

    def summarize(window_days: int) -> Dict[str, float]:
        x = df[df["days_ago"] <= window_days].copy()
        if x.empty:
            return {
                "count": 0.0,
                "sent_mean": np.nan,
                "sent_rel_weighted": np.nan,
            }
        weights = x["relevance"].fillna(1.0).clip(lower=1e-6).values
        sent = x["sentiment"].astype(float).values
        return {
            "count": float(len(x)),
            "sent_mean": float(np.nanmean(sent)) if len(sent) > 0 else np.nan,
            "sent_rel_weighted": float(np.average(sent, weights=weights)) if len(sent) > 0 else np.nan,
        }

    s1 = summarize(1)
    s7 = summarize(7)
    s30 = summarize(30)

    out["news_count_1d"] = s1["count"]
    out["news_count_7d"] = s7["count"]
    out["news_count_30d"] = s30["count"]
    out["news_sentiment_1d"] = s1["sent_mean"]
    out["news_sentiment_7d"] = s7["sent_mean"]
    out["news_sentiment_30d"] = s30["sent_mean"]
    out["news_relevance_weighted_sentiment_30d"] = s30["sent_rel_weighted"]
    out["news_sentiment_vol_30d"] = df[df["days_ago"] <= 30]["sentiment"].std(ddof=0)

    # Very lightweight buzz proxy
    out["news_buzz_z_proxy"] = (
        (out["news_count_1d"] - out["news_count_30d"] / 30.0)
        / max(math.sqrt(max(out["news_count_30d"] / 30.0, 1e-6)), 1e-6)
        if out["news_count_30d"] > 0
        else np.nan
    )

    # Recency score: exponential decay weighted count
    recent = df[df["days_ago"] <= 30].copy()
    if not recent.empty:
        decay = np.exp(-recent["days_ago"].values / 7.0)
        out["news_recentness_score"] = float(np.sum(decay))

    return out


# =========================
# Main build
# =========================
def build_alpha_vantage_feature_table(
    tickers_df: pd.DataFrame,
    api_key: str,
    out_csv: str = DEFAULT_OUT_CSV,
) -> pd.DataFrame:
    client = AlphaVantageClient(api_key=api_key)

    time_to = now_utc()
    time_from = time_to - timedelta(days=NEWS_LOOKBACK_DAYS)
    time_from_str = iso_compact(time_from)
    time_to_str = iso_compact(time_to)

    rows = []
    n = len(tickers_df)

    for i, row in tickers_df.iterrows():
        symbol = str(row["ticker"]).upper()
        print(f"[{i+1}/{n}] {symbol}")

        merged: Dict[str, Any] = {
            "ticker": symbol,
            "sector_input": row.get("sector", "Unknown"),
            "industry_input": row.get("industry", "Unknown"),
        }

        try:
            if FETCH_OVERVIEW:
                overview = client.get_overview(symbol)
                merged.update(extract_overview_features(symbol, overview))
        except Exception as e:
            print(f"[WARN] overview failed for {symbol}: {e}")

        try:
            if FETCH_EARNINGS:
                earnings = client.get_earnings(symbol)
                merged.update(extract_earnings_features(symbol, earnings))
        except Exception as e:
            print(f"[WARN] earnings failed for {symbol}: {e}")

        try:
            if FETCH_NEWS_SENTIMENT:
                news = client.get_news_sentiment(
                    symbol=symbol,
                    time_from=time_from_str,
                    time_to=time_to_str,
                    limit=NEWS_LIMIT,
                )
                merged.update(extract_news_features(symbol, news))
        except Exception as e:
            print(f"[WARN] news sentiment failed for {symbol}: {e}")

        rows.append(merged)

    df = pd.DataFrame(rows)

    # Fill / normalize selected columns for downstream graph use
    numeric_cols = [c for c in df.columns if c not in {
        "ticker", "av_sector", "av_industry", "asset_type", "exchange",
        "currency", "country", "sector_input", "industry_input"
    }]

    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Derive a compact fundamental quality block
    df["quality_score_proxy"] = np.nanmean(
        np.vstack([
            df.get("return_on_equity_ttm", pd.Series(np.nan, index=df.index)),
            df.get("return_on_assets_ttm", pd.Series(np.nan, index=df.index)),
            df.get("profit_margin", pd.Series(np.nan, index=df.index)),
            df.get("operating_margin_ttm", pd.Series(np.nan, index=df.index)),
        ]),
        axis=0,
    )

    df["valuation_score_proxy"] = np.nanmean(
        np.vstack([
            -df.get("trailing_pe", pd.Series(np.nan, index=df.index)),
            -df.get("forward_pe", pd.Series(np.nan, index=df.index)),
            -df.get("price_to_book_ratio", pd.Series(np.nan, index=df.index)),
            -df.get("ev_to_ebitda", pd.Series(np.nan, index=df.index)),
        ]),
        axis=0,
    )

    df["growth_score_proxy"] = np.nanmean(
        np.vstack([
            df.get("quarterly_revenue_growth_yoy", pd.Series(np.nan, index=df.index)),
            df.get("quarterly_earnings_growth_yoy", pd.Series(np.nan, index=df.index)),
            df.get("earnings_yoy_growth_last", pd.Series(np.nan, index=df.index)),
        ]),
        axis=0,
    )

    df["sentiment_score_proxy"] = np.nanmean(
        np.vstack([
            df.get("news_sentiment_1d", pd.Series(np.nan, index=df.index)),
            df.get("news_sentiment_7d", pd.Series(np.nan, index=df.index)),
            df.get("news_relevance_weighted_sentiment_30d", pd.Series(np.nan, index=df.index)),
        ]),
        axis=0,
    )

    # Missing-value fill for graph consumption
    for c in numeric_cols + [
        "quality_score_proxy",
        "valuation_score_proxy",
        "growth_score_proxy",
        "sentiment_score_proxy",
    ]:
        if c not in df.columns:
            continue
        med = df[c].median(skipna=True)
        if pd.isna(med):
            med = 0.0
        df[c] = df[c].fillna(med)

    # Prefer Alpha Vantage sector/industry if available
    df["sector_final"] = df["av_sector"].fillna(df["sector_input"])
    df["industry_final"] = df["av_industry"].fillna(df["industry_input"])

    df.to_csv(out_csv, index=False)
    print(f"Saved Alpha Vantage features to {out_csv}")
    return df


# =========================
# Optional integration helpers
# =========================
def merge_into_existing_meta(existing_meta_csv: str, av_features_csv: str, out_csv: str) -> pd.DataFrame:
    meta = pd.read_csv(existing_meta_csv)
    av = pd.read_csv(av_features_csv)

    if "ticker" not in meta.columns:
        raise ValueError("existing_meta_csv must contain ticker column")
    if "ticker" not in av.columns:
        raise ValueError("av_features_csv must contain ticker column")

    merged = meta.merge(av, on="ticker", how="left", suffixes=("", "_av"))
    merged.to_csv(out_csv, index=False)
    print(f"Saved merged meta to {out_csv}")
    return merged


def compute_extended_factor_similarity(meta: pd.DataFrame) -> pd.DataFrame:
    """
    Optional replacement for your current compute_factor_similarity(meta).
    Uses technical + fundamental + event/sentiment blocks separately.
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics.pairwise import cosine_similarity

    def sim_block(cols: List[str]) -> pd.DataFrame:
        cols = [c for c in cols if c in meta.columns]
        if not cols:
            return pd.DataFrame(
                np.eye(len(meta)),
                index=meta["ticker"],
                columns=meta["ticker"],
            )
        X = meta[cols].copy().apply(pd.to_numeric, errors="coerce")
        for c in X.columns:
            med = X[c].median()
            if pd.isna(med):
                med = 0.0
            X[c] = X[c].fillna(med)
        Xs = StandardScaler().fit_transform(X)
        sim = cosine_similarity(Xs)
        return pd.DataFrame(sim, index=meta["ticker"], columns=meta["ticker"])

    technical_cols = [
        "ret_1d", "ret_5d", "ret_20d",
        "vol_20", "vol_60",
        "mom_20", "mom_60", "mom_120",
        "ma_gap_20", "ma_gap_60",
        "drawdown_252",
        "avg_volume_20", "dollar_volume_20", "volume_z_20",
        "beta_spy_60",
    ]

    fundamental_cols = [
        "market_cap_log", "trailing_pe", "forward_pe", "peg_ratio",
        "price_to_book_ratio", "ev_to_ebitda",
        "profit_margin", "operating_margin_ttm",
        "return_on_assets_ttm", "return_on_equity_ttm",
        "debt_to_equity", "current_ratio", "quick_ratio",
        "quarterly_revenue_growth_yoy", "quarterly_earnings_growth_yoy",
        "growth_score_proxy", "quality_score_proxy", "valuation_score_proxy",
    ]

    event_cols = [
        "last_surprise_pct",
        "earnings_surprise_mean_4q",
        "earnings_surprise_std_4q",
        "earnings_surprise_positive_rate_4q",
        "days_since_last_earnings",
        "news_count_1d", "news_count_7d", "news_count_30d",
        "news_sentiment_1d", "news_sentiment_7d",
        "news_relevance_weighted_sentiment_30d",
        "news_buzz_z_proxy", "news_recentness_score",
        "sentiment_score_proxy",
    ]

    tech_sim = sim_block(technical_cols)
    fund_sim = sim_block(fundamental_cols)
    event_sim = sim_block(event_cols)

    sim_total = 0.50 * tech_sim + 0.35 * fund_sim + 0.15 * event_sim
    return sim_total


# =========================
# CLI
# =========================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tickers", default=DEFAULT_TICKERS_CSV, help="CSV containing ticker column")
    p.add_argument("--out", default=DEFAULT_OUT_CSV, help="Output CSV path")
    p.add_argument("--api-key", default=os.getenv("ALPHAVANTAGE_API_KEY"), help="Alpha Vantage API key")
    p.add_argument("--merge-meta", default=None, help="Optional: existing meta CSV to merge into")
    p.add_argument("--merge-out", default="meta_with_alpha_vantage.csv", help="Output path for merged meta")
    return p.parse_args()


def main():
    args = parse_args()

    if not args.api_key:
        raise ValueError("Missing API key. Set ALPHAVANTAGE_API_KEY or pass --api-key.")

    tickers_df = load_ticker_meta(args.tickers)
    build_alpha_vantage_feature_table(
        tickers_df=tickers_df,
        api_key=args.api_key,
        out_csv=args.out,
    )

    if args.merge_meta:
        merge_into_existing_meta(
            existing_meta_csv=args.merge_meta,
            av_features_csv=args.out,
            out_csv=args.merge_out,
        )


if __name__ == "__main__":
    main()