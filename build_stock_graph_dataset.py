import os
import time
import math
import pandas as pd
import numpy as np
import networkx as nx
import yfinance as yf

from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity


# =========================
# Config
# =========================
TICKERS_CSV = "tickers.csv"
OUT_GRAPHML = "stock_graph_sparse.graphml"
OUT_EDGES_CSV = "stock_graph_sparse_edges.csv"
OUT_DATASET_CSV = "stock_graph_training_dataset.csv"

PRICE_PERIOD = "2y"
CHUNK_SIZE = 100
PAUSE_SEC = 1.0
MIN_HISTORY = 252
TARGET_HORIZON = 5

TOP_K = 10

# Candidate-pool graph construction
FACTOR_TOP_M = 40                 # top factor-sim candidates per ticker
INCLUDE_SAME_SECTOR_ALL = False   # if True, include all same-sector names in candidate pool
MAX_SAME_SECTOR_CANDIDATES = 60   # if not include-all, cap same-sector candidates

# Score weights
RAW_CORR_WEIGHT = 0.20
RESID_CORR_WEIGHT = 0.50
FACTOR_SIM_WEIGHT = 0.30

# Fast residualization
SECTOR_WEIGHT = 1.0

# Training dataset cadence
REBALANCE_EVERY_N_DAYS = 5        # use every 5th trading day for dataset rows

# Liquidity / price filtering
MIN_LAST_PRICE = 5.0
MIN_DOLLAR_VOLUME_20 = 1_000_000.0

# Corr settings
RAW_CORR_MIN_PERIODS = 60
RESID_CORR_MIN_PERIODS = 40


# =========================
# Helpers
# =========================
def load_ticker_meta(csv_path=TICKERS_CSV):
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


def load_tickers(csv_path=TICKERS_CSV):
    return load_ticker_meta(csv_path)["ticker"].tolist()


def chunked(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def _extract_close_volume_from_download(data, batch):
    """
    Returns:
        close_df: columns=tickers
        volume_df: columns=tickers
    """
    if data is None or len(data) == 0:
        return pd.DataFrame(), pd.DataFrame()

    if len(batch) == 1:
        t = batch[0]
        close = pd.DataFrame()
        volume = pd.DataFrame()

        if "Close" in data.columns:
            close = data["Close"].to_frame(name=t)
        if "Volume" in data.columns:
            volume = data["Volume"].to_frame(name=t)

        return close, volume

    close_cols = []
    volume_cols = []

    for t in batch:
        try:
            if t in data.columns.levels[0]:
                if "Close" in data[t]:
                    close_cols.append(data[t]["Close"].rename(t))
                if "Volume" in data[t]:
                    volume_cols.append(data[t]["Volume"].rename(t))
        except Exception:
            pass

    close = pd.concat(close_cols, axis=1) if close_cols else pd.DataFrame()
    volume = pd.concat(volume_cols, axis=1) if volume_cols else pd.DataFrame()
    return close, volume


def download_prices_and_volume_chunked(
    tickers,
    period=PRICE_PERIOD,
    chunk_size=CHUNK_SIZE,
    pause_sec=PAUSE_SEC,
    min_history=MIN_HISTORY,
):
    close_frames = []
    volume_frames = []
    failed_chunks = []

    total = len(tickers)
    n_chunks = math.ceil(total / chunk_size)

    for idx, batch in enumerate(chunked(tickers, chunk_size), start=1):
        print(f"[{idx}/{n_chunks}] Downloading {len(batch)} tickers...")

        try:
            data = yf.download(
                tickers=batch,
                period=period,
                auto_adjust=True,
                progress=False,
                threads=False,
                group_by="ticker",
            )

            close, volume = _extract_close_volume_from_download(data, batch)

            if close.empty:
                failed_chunks.append(batch)
                time.sleep(pause_sec)
                continue

            valid = close.count() >= min_history
            valid_tickers = valid[valid].index.tolist()

            close = close.loc[:, valid_tickers]
            volume = volume.reindex(columns=valid_tickers)

            if not close.empty:
                close_frames.append(close)
                volume_frames.append(volume)

        except Exception as e:
            print(f"Chunk failed: {e}")
            failed_chunks.append(batch)

        time.sleep(pause_sec)

    if not close_frames:
        raise RuntimeError("No price data downloaded successfully.")

    close_all = pd.concat(close_frames, axis=1)
    close_all = close_all.loc[:, ~close_all.columns.duplicated()]
    close_all = close_all.sort_index(axis=1)

    volume_all = pd.concat(volume_frames, axis=1)
    volume_all = volume_all.loc[:, ~volume_all.columns.duplicated()]
    volume_all = volume_all.reindex(columns=close_all.columns)

    print(f"Usable tickers after history filter: {close_all.shape[1]}")
    print(f"Failed chunks: {len(failed_chunks)}")

    return close_all, volume_all, failed_chunks


def universe_filter(close, volume, min_last_price=MIN_LAST_PRICE, min_dollar_volume_20=MIN_DOLLAR_VOLUME_20):
    """
    Remove illiquid / low-price names.
    """
    last_price = close.iloc[-1]
    dollar_vol_20 = (close * volume).rolling(20).mean().iloc[-1]

    keep = (
        last_price.fillna(0) >= min_last_price
    ) & (
        dollar_vol_20.fillna(0) >= min_dollar_volume_20
    )

    keep_tickers = keep[keep].index.tolist()

    close_f = close[keep_tickers].copy()
    volume_f = volume[keep_tickers].copy()

    print(f"Usable tickers after liquidity/price filter: {len(keep_tickers)}")
    return close_f, volume_f, keep_tickers


def compute_returns(close):
    return close.pct_change().replace([np.inf, -np.inf], np.nan)


def rolling_beta(asset_ret, market_ret, window=60):
    cov = asset_ret.rolling(window).cov(market_ret)
    var = market_ret.rolling(window).var()
    return cov / var


def make_market_proxy_from_returns(returns):
    return returns.mean(axis=1, skipna=True)


def make_market_proxy(close):
    returns = compute_returns(close)
    return make_market_proxy_from_returns(returns)


def make_sector_proxies_from_returns(returns, ticker_meta):
    meta = ticker_meta.copy()
    meta = meta[meta["ticker"].isin(returns.columns)].drop_duplicates(subset=["ticker"])
    sector_map = meta.set_index("ticker")["sector"].to_dict()

    sectors = sorted(set(sector_map.get(t, "Unknown") for t in returns.columns))
    out = {}

    for sector in sectors:
        members = [t for t in returns.columns if sector_map.get(t, "Unknown") == sector]
        if len(members) == 0:
            continue
        out[sector] = returns[members].mean(axis=1, skipna=True)

    if not out:
        return pd.DataFrame(index=returns.index)

    return pd.DataFrame(out, index=returns.index)


def make_sector_proxies(close, ticker_meta):
    returns = compute_returns(close)
    return make_sector_proxies_from_returns(returns, ticker_meta)


def compute_residual_returns_fast_from_precomputed(
    returns,
    ticker_meta,
    market_ret,
    sector_rets,
    sector_weight=SECTOR_WEIGHT,
):
    """
    Fast residualization:
        resid = stock_ret - market_ret - sector_weight * (sector_ret - market_ret)

    If sector missing:
        resid = stock_ret - market_ret
    """
    meta = ticker_meta.copy()
    meta = meta[meta["ticker"].isin(returns.columns)].drop_duplicates(subset=["ticker"])
    sector_map = meta.set_index("ticker")["sector"].to_dict()

    resid = pd.DataFrame(index=returns.index, columns=returns.columns, dtype=float)

    for t in returns.columns:
        sec = sector_map.get(t, "Unknown")
        base = returns[t] - market_ret

        if sec in sector_rets.columns:
            sec_excess = sector_rets[sec] - market_ret
            resid[t] = returns[t] - market_ret - sector_weight * sec_excess
        else:
            resid[t] = base

    return resid


def compute_residual_returns_fast(close, ticker_meta, sector_weight=SECTOR_WEIGHT):
    returns = compute_returns(close)
    market_ret = make_market_proxy_from_returns(returns)
    sector_rets = make_sector_proxies_from_returns(returns, ticker_meta)
    return compute_residual_returns_fast_from_precomputed(
        returns=returns,
        ticker_meta=ticker_meta,
        market_ret=market_ret,
        sector_rets=sector_rets,
        sector_weight=sector_weight,
    )


def build_latest_node_meta_from_precomputed(
    close,
    volume,
    returns,
    market_ret,
    ticker_meta=None,
):
    ret_1d = close.pct_change(1).iloc[-1]
    ret_5d = close.pct_change(5).iloc[-1]
    ret_20d = close.pct_change(20).iloc[-1]

    vol_20 = returns.rolling(20).std().iloc[-1]
    vol_60 = returns.rolling(60).std().iloc[-1]

    mom_20 = (close / close.shift(20) - 1).iloc[-1]
    mom_60 = (close / close.shift(60) - 1).iloc[-1]
    mom_120 = (close / close.shift(120) - 1).iloc[-1]

    ma_20 = close.rolling(20).mean().iloc[-1]
    ma_60 = close.rolling(60).mean().iloc[-1]
    price_last = close.iloc[-1]

    ma_gap_20 = price_last / ma_20 - 1
    ma_gap_60 = price_last / ma_60 - 1

    roll_max_252 = close.rolling(252).max().iloc[-1]
    drawdown_252 = price_last / roll_max_252 - 1

    avg_volume_20 = volume.rolling(20).mean().iloc[-1]
    dollar_volume_20 = (close * volume).rolling(20).mean().iloc[-1]

    vol_mean_20 = volume.rolling(20).mean()
    vol_std_20 = volume.rolling(20).std()
    volume_z_20 = ((volume - vol_mean_20) / vol_std_20).iloc[-1]

    beta_spy_60 = pd.Series(index=close.columns, dtype=float)
    for t in close.columns:
        try:
            beta_spy_60[t] = rolling_beta(returns[t], market_ret, window=60).iloc[-1]
        except Exception:
            beta_spy_60[t] = np.nan

    meta = pd.DataFrame({
        "ticker": close.columns,
        "ret_1d": ret_1d.reindex(close.columns).values,
        "ret_5d": ret_5d.reindex(close.columns).values,
        "ret_20d": ret_20d.reindex(close.columns).values,
        "vol_20": vol_20.reindex(close.columns).values,
        "vol_60": vol_60.reindex(close.columns).values,
        "mom_20": mom_20.reindex(close.columns).values,
        "mom_60": mom_60.reindex(close.columns).values,
        "mom_120": mom_120.reindex(close.columns).values,
        "ma_gap_20": ma_gap_20.reindex(close.columns).values,
        "ma_gap_60": ma_gap_60.reindex(close.columns).values,
        "drawdown_252": drawdown_252.reindex(close.columns).values,
        "avg_volume_20": avg_volume_20.reindex(close.columns).values,
        "dollar_volume_20": dollar_volume_20.reindex(close.columns).values,
        "volume_z_20": volume_z_20.reindex(close.columns).values,
        "beta_spy_60": beta_spy_60.reindex(close.columns).values,
    })

    if ticker_meta is not None:
        meta = meta.merge(
            ticker_meta[["ticker", "sector", "industry"]].drop_duplicates(subset=["ticker"]),
            on="ticker",
            how="left",
        )
        meta["sector"] = meta["sector"].fillna("Unknown")
        meta["industry"] = meta["industry"].fillna("Unknown")

    numeric_cols = [c for c in meta.columns if c not in ["ticker", "sector", "industry"]]
    for c in numeric_cols:
        meta[c] = pd.to_numeric(meta[c], errors="coerce")
        med = meta[c].median()
        if pd.isna(med):
            med = 0.0
        meta[c] = meta[c].fillna(med)

    meta["avg_volume_20"] = np.log1p(meta["avg_volume_20"].clip(lower=0))
    meta["dollar_volume_20"] = np.log1p(meta["dollar_volume_20"].clip(lower=0))

    return meta


def build_latest_node_meta(close, volume, ticker_meta=None):
    returns = compute_returns(close)
    market_ret = make_market_proxy_from_returns(returns)
    return build_latest_node_meta_from_precomputed(
        close=close,
        volume=volume,
        returns=returns,
        market_ret=market_ret,
        ticker_meta=ticker_meta,
    )


def compute_factor_similarity(meta):
    feature_cols = [
        "ret_1d", "ret_5d", "ret_20d",
        "vol_20", "vol_60",
        "mom_20", "mom_60", "mom_120",
        "ma_gap_20", "ma_gap_60",
        "drawdown_252",
        "avg_volume_20", "dollar_volume_20", "volume_z_20",
        "beta_spy_60",
    ]
    feats = meta[feature_cols].copy()
    scaler = StandardScaler()
    X = scaler.fit_transform(feats)
    sim = cosine_similarity(X)
    return pd.DataFrame(sim, index=meta["ticker"], columns=meta["ticker"])


def build_candidate_map(meta, factor_sim, top_m=FACTOR_TOP_M,
                        include_same_sector_all=INCLUDE_SAME_SECTOR_ALL,
                        max_same_sector_candidates=MAX_SAME_SECTOR_CANDIDATES):
    """
    Candidate pool per ticker:
      - top M by factor similarity
      - plus same-sector names
    """
    tickers = meta["ticker"].tolist()
    sector_map = meta.set_index("ticker")["sector"].to_dict()

    sim_clean = factor_sim.reindex(index=tickers, columns=tickers).fillna(0.0).clip(lower=0.0)
    candidate_map = {}

    sector_groups = {}
    for t in tickers:
        sec = sector_map.get(t, "Unknown")
        sector_groups.setdefault(sec, []).append(t)

    for t in tickers:
        s = sim_clean.loc[t].drop(labels=[t], errors="ignore").sort_values(ascending=False)
        factor_candidates = list(s.head(top_m).index)

        sec = sector_map.get(t, "Unknown")
        same_sector = [x for x in sector_groups.get(sec, []) if x != t]

        if not include_same_sector_all and len(same_sector) > max_same_sector_candidates:
            same_sector_sims = sim_clean.loc[t, same_sector].sort_values(ascending=False)
            same_sector = list(same_sector_sims.head(max_same_sector_candidates).index)

        candidate_map[t] = list(dict.fromkeys(factor_candidates + same_sector))

    return candidate_map


def build_sparse_topk_graph_candidate(
    meta,
    raw_corr,
    resid_corr,
    factor_sim,
    candidate_map,
    k=TOP_K,
    raw_corr_weight=RAW_CORR_WEIGHT,
    resid_corr_weight=RESID_CORR_WEIGHT,
    factor_sim_weight=FACTOR_SIM_WEIGHT,
):
    G = nx.Graph()
    tickers = meta["ticker"].tolist()
    node_non_numeric = {"ticker", "sector", "industry"}

    for _, row in meta.iterrows():
        attrs = row.to_dict()
        ticker = attrs.pop("ticker")
        clean_attrs = {}
        for kk, vv in attrs.items():
            if kk in node_non_numeric:
                clean_attrs[kk] = str(vv)
            else:
                try:
                    clean_attrs[kk] = float(vv)
                except Exception:
                    clean_attrs[kk] = 0.0
        G.add_node(ticker, **clean_attrs)

    raw_corr_clean = raw_corr.reindex(index=tickers, columns=tickers).fillna(0.0).clip(lower=0.0)
    resid_corr_clean = resid_corr.reindex(index=tickers, columns=tickers).fillna(0.0).clip(lower=0.0)
    sim_clean = factor_sim.reindex(index=tickers, columns=tickers).fillna(0.0).clip(lower=0.0)

    for t in tickers:
        candidates = [x for x in candidate_map.get(t, []) if x != t]
        if not candidates:
            continue

        sub_raw = raw_corr_clean.loc[t, candidates]
        sub_resid = resid_corr_clean.loc[t, candidates]
        sub_sim = sim_clean.loc[t, candidates]

        score = (
            raw_corr_weight * sub_raw
            + resid_corr_weight * sub_resid
            + factor_sim_weight * sub_sim
        ).sort_values(ascending=False)

        top_neighbors = score.head(k)

        for nbr, val in top_neighbors.items():
            G.add_edge(
                t,
                nbr,
                weight=float(val),
                raw_corr=float(raw_corr_clean.loc[t, nbr]),
                resid_corr=float(resid_corr_clean.loc[t, nbr]),
                factor_similarity=float(sim_clean.loc[t, nbr]),
            )

    return nx.Graph(G)


def add_graph_features_to_meta(G, meta):
    meta = meta.copy()

    degree = dict(G.degree())
    weighted_degree = dict(G.degree(weight="weight"))
    pagerank = nx.pagerank(G, weight="weight")

    clustering = nx.clustering(G, weight="weight")
    core_number = nx.core_number(G) if G.number_of_edges() > 0 else {n: 0 for n in G.nodes()}

    meta["degree"] = meta["ticker"].map(degree).fillna(0)
    meta["weighted_degree"] = meta["ticker"].map(weighted_degree).fillna(0)
    meta["pagerank"] = meta["ticker"].map(pagerank).fillna(0)
    meta["clustering"] = meta["ticker"].map(clustering).fillna(0)
    meta["core_number"] = meta["ticker"].map(core_number).fillna(0)

    return meta


def add_neighbor_aggregates(G, meta):
    meta_idx = meta.set_index("ticker").copy()

    feat_cols = [
        "ret_5d", "ret_20d", "vol_20", "vol_60",
        "mom_20", "mom_60", "mom_120",
        "ma_gap_20", "ma_gap_60",
        "drawdown_252",
        "volume_z_20", "beta_spy_60",
    ]

    out = {}

    for t in G.nodes():
        row = {}
        nbrs = list(G.neighbors(t))

        if not nbrs:
            for c in feat_cols:
                row[f"nbr_{c}"] = np.nan
            row["nbr_count"] = 0
            row["nbr_raw_corr"] = np.nan
            row["nbr_resid_corr"] = np.nan
            row["nbr_factor_similarity"] = np.nan
            out[t] = row
            continue

        weights = []
        values = {c: [] for c in feat_cols}
        raw_corrs = []
        resid_corrs = []
        factor_sims = []

        for nbr in nbrs:
            w = float(G[t][nbr].get("weight", 0.0))
            weights.append(max(w, 1e-8))

            raw_corrs.append(float(G[t][nbr].get("raw_corr", 0.0)))
            resid_corrs.append(float(G[t][nbr].get("resid_corr", 0.0)))
            factor_sims.append(float(G[t][nbr].get("factor_similarity", 0.0)))

            for c in feat_cols:
                values[c].append(float(meta_idx.loc[nbr, c]))

        weights = np.array(weights, dtype=float)
        row["nbr_count"] = len(nbrs)
        row["nbr_raw_corr"] = float(np.average(raw_corrs, weights=weights))
        row["nbr_resid_corr"] = float(np.average(resid_corrs, weights=weights))
        row["nbr_factor_similarity"] = float(np.average(factor_sims, weights=weights))

        for c in feat_cols:
            row[f"nbr_{c}"] = float(np.average(values[c], weights=weights))

        out[t] = row

    nbr_df = pd.DataFrame.from_dict(out, orient="index").reset_index().rename(columns={"index": "ticker"})
    meta = meta.merge(nbr_df, on="ticker", how="left")

    for c in meta.columns:
        if c in ["ticker", "sector", "industry"]:
            continue
        meta[c] = pd.to_numeric(meta[c], errors="coerce")
        med = meta[c].median()
        if pd.isna(med):
            med = 0.0
        meta[c] = meta[c].fillna(med)

    return meta


def make_targets_latest(close, horizon=TARGET_HORIZON):
    fwd = close.shift(-horizon) / close - 1.0
    latest = fwd.iloc[-(horizon + 1)]
    return pd.DataFrame({
        "ticker": latest.index,
        f"target_ret_{horizon}d": latest.values
    })


def build_rebalance_dates(close_index, horizon=TARGET_HORIZON, step=REBALANCE_EVERY_N_DAYS):
    valid_dates = close_index[252:-horizon]
    if step <= 1:
        return valid_dates
    return valid_dates[::step]


def build_time_series_training_dataset_fast(
    close,
    volume,
    ticker_meta,
    returns_all,
    market_ret_all,
    resid_all,
    horizon=TARGET_HORIZON,
    rebalance_every_n_days=REBALANCE_EVERY_N_DAYS,
):
    dataset_parts = []

    valid_dates = build_rebalance_dates(close.index, horizon=horizon, step=rebalance_every_n_days)
    n_dates = len(valid_dates)

    for i, dt in enumerate(valid_dates, start=1):
        if i % 10 == 0 or i == 1 or i == n_dates:
            print(f"[dataset] {i}/{n_dates} date={dt.date()}")

        close_hist = close.loc[:dt]
        volume_hist = volume.loc[:dt]
        returns_hist = returns_all.loc[:dt]
        market_ret_hist = market_ret_all.loc[:dt]
        resid_hist = resid_all.loc[:dt]

        meta = build_latest_node_meta_from_precomputed(
            close=close_hist,
            volume=volume_hist,
            returns=returns_hist,
            market_ret=market_ret_hist,
            ticker_meta=ticker_meta,
        )

        raw_corr = returns_hist.corr(min_periods=RAW_CORR_MIN_PERIODS)
        resid_corr = resid_hist.corr(min_periods=RESID_CORR_MIN_PERIODS)
        factor_sim = compute_factor_similarity(meta)

        candidate_map = build_candidate_map(
            meta=meta,
            factor_sim=factor_sim,
            top_m=FACTOR_TOP_M,
            include_same_sector_all=INCLUDE_SAME_SECTOR_ALL,
            max_same_sector_candidates=MAX_SAME_SECTOR_CANDIDATES,
        )

        G = build_sparse_topk_graph_candidate(
            meta=meta,
            raw_corr=raw_corr,
            resid_corr=resid_corr,
            factor_sim=factor_sim,
            candidate_map=candidate_map,
            k=TOP_K,
            raw_corr_weight=RAW_CORR_WEIGHT,
            resid_corr_weight=RESID_CORR_WEIGHT,
            factor_sim_weight=FACTOR_SIM_WEIGHT,
        )

        meta = add_graph_features_to_meta(G, meta)
        meta = add_neighbor_aggregates(G, meta)

        tgt = (close.shift(-horizon).loc[dt] / close.loc[dt] - 1.0)
        target_df = pd.DataFrame({
            "ticker": tgt.index,
            f"target_ret_{horizon}d": tgt.values,
        })

        chunk = meta.merge(target_df, on="ticker", how="inner")
        chunk["date"] = dt
        dataset_parts.append(chunk)

    df = pd.concat(dataset_parts, ignore_index=True)
    df[f"target_up_{horizon}d"] = (df[f"target_ret_{horizon}d"] > 0).astype(int)

    cols = ["date", "ticker"] + [c for c in df.columns if c not in ["date", "ticker"]]
    return df[cols]


def save_graph(G, path_graphml=OUT_GRAPHML, path_edges=OUT_EDGES_CSV):
    edges = []
    for u, v, d in G.edges(data=True):
        edges.append({
            "source": u,
            "target": v,
            "weight": d.get("weight", 0),
            "raw_corr": d.get("raw_corr", 0),
            "resid_corr": d.get("resid_corr", 0),
            "factor_similarity": d.get("factor_similarity", 0),
        })

    pd.DataFrame(edges).to_csv(path_edges, index=False)
    nx.write_graphml(G, path_graphml)


# =========================
# Main
# =========================
if __name__ == "__main__":
    ticker_meta = load_ticker_meta(TICKERS_CSV)
    tickers = ticker_meta["ticker"].tolist()
    print(f"Loaded {len(tickers)} tickers from CSV")

    close, volume, failed_chunks = download_prices_and_volume_chunked(
        tickers=tickers,
        period=PRICE_PERIOD,
        chunk_size=CHUNK_SIZE,
        pause_sec=PAUSE_SEC,
        min_history=MIN_HISTORY,
    )

    close, volume, keep_tickers = universe_filter(
        close=close,
        volume=volume,
        min_last_price=MIN_LAST_PRICE,
        min_dollar_volume_20=MIN_DOLLAR_VOLUME_20,
    )

    ticker_meta = ticker_meta[ticker_meta["ticker"].isin(keep_tickers)].reset_index(drop=True)
    usable_tickers = close.columns.tolist()

    print(f"Final usable tickers: {len(usable_tickers)}")

    print("Precomputing returns/residuals...")
    returns_all = compute_returns(close)
    market_ret_all = make_market_proxy_from_returns(returns_all)
    sector_rets_all = make_sector_proxies_from_returns(returns_all, ticker_meta)
    resid_all = compute_residual_returns_fast_from_precomputed(
        returns=returns_all,
        ticker_meta=ticker_meta,
        market_ret=market_ret_all,
        sector_rets=sector_rets_all,
        sector_weight=SECTOR_WEIGHT,
    )

    # ---- latest graph snapshot ----
    latest_meta = build_latest_node_meta_from_precomputed(
        close=close,
        volume=volume,
        returns=returns_all,
        market_ret=market_ret_all,
        ticker_meta=ticker_meta,
    )
    latest_raw_corr = returns_all.corr(min_periods=RAW_CORR_MIN_PERIODS)
    latest_resid_corr = resid_all.corr(min_periods=RESID_CORR_MIN_PERIODS)
    latest_factor_sim = compute_factor_similarity(latest_meta)

    latest_candidate_map = build_candidate_map(
        meta=latest_meta,
        factor_sim=latest_factor_sim,
        top_m=FACTOR_TOP_M,
        include_same_sector_all=INCLUDE_SAME_SECTOR_ALL,
        max_same_sector_candidates=MAX_SAME_SECTOR_CANDIDATES,
    )

    G = build_sparse_topk_graph_candidate(
        meta=latest_meta,
        raw_corr=latest_raw_corr,
        resid_corr=latest_resid_corr,
        factor_sim=latest_factor_sim,
        candidate_map=latest_candidate_map,
        k=TOP_K,
        raw_corr_weight=RAW_CORR_WEIGHT,
        resid_corr_weight=RESID_CORR_WEIGHT,
        factor_sim_weight=FACTOR_SIM_WEIGHT,
    )

    latest_meta = add_graph_features_to_meta(G, latest_meta)
    latest_meta = add_neighbor_aggregates(G, latest_meta)

    print(f"Graph nodes: {G.number_of_nodes()}")
    print(f"Graph edges: {G.number_of_edges()}")

    save_graph(G, OUT_GRAPHML, OUT_EDGES_CSV)
    print(f"Saved graph to {OUT_GRAPHML} and edges to {OUT_EDGES_CSV}")

    # ---- time-series supervised dataset ----
    dataset = build_time_series_training_dataset_fast(
        close=close,
        volume=volume,
        ticker_meta=ticker_meta,
        returns_all=returns_all,
        market_ret_all=market_ret_all,
        resid_all=resid_all,
        horizon=TARGET_HORIZON,
        rebalance_every_n_days=REBALANCE_EVERY_N_DAYS,
    )

    dataset.to_csv(OUT_DATASET_CSV, index=False)
    print(f"Saved training dataset to {OUT_DATASET_CSV}")
    print(dataset.head())