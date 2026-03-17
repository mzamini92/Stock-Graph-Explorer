# build_stock_graph.py
import os
import time
import math
import pandas as pd
import numpy as np
import networkx as nx
import yfinance as yf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity


def load_tickers(csv_path="tickers.csv"):
    df = pd.read_csv(csv_path)
    return (
        df["ticker"]
        .dropna()
        .astype(str)
        .str.strip()
        .str.upper()
        .drop_duplicates()
        .tolist()
    )


def chunked(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def download_prices_chunked(
    tickers,
    period="1y",
    chunk_size=100,
    pause_sec=1.0,
    min_history=120,
):
    """
    Download adjusted close prices in chunks to reduce Yahoo/curl failures.
    """
    frames = []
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
                threads=False,   # critical for stability here
                group_by="ticker",
            )

            if data is None or len(data) == 0:
                failed_chunks.append(batch)
                time.sleep(pause_sec)
                continue

            if len(batch) == 1:
                t = batch[0]
                if "Close" in data.columns:
                    close = data["Close"].to_frame(name=t)
                else:
                    close = pd.DataFrame()
            else:
                close_cols = []
                for t in batch:
                    try:
                        if t in data.columns.levels[0] and "Close" in data[t]:
                            s = data[t]["Close"].rename(t)
                            close_cols.append(s)
                    except Exception:
                        pass

                close = pd.concat(close_cols, axis=1) if close_cols else pd.DataFrame()

            if not close.empty:
                # keep only tickers with enough data
                valid = close.count() >= min_history
                close = close.loc[:, valid]
                if not close.empty:
                    frames.append(close)

        except Exception as e:
            print(f"Chunk failed: {e}")
            failed_chunks.append(batch)

        time.sleep(pause_sec)

    if not frames:
        raise RuntimeError("No price data downloaded successfully.")

    close_all = pd.concat(frames, axis=1)
    close_all = close_all.loc[:, ~close_all.columns.duplicated()]
    close_all = close_all.sort_index(axis=1)

    print(f"Usable tickers after price filter: {close_all.shape[1]}")
    print(f"Failed chunks: {len(failed_chunks)}")

    return close_all, failed_chunks


def compute_returns(close):
    return close.pct_change().replace([np.inf, -np.inf], np.nan).dropna(how="all")


def compute_corr(returns):
    return returns.corr(min_periods=60)


def make_simple_meta(tickers, close, returns):
    """
    Avoid yfinance .info for 5000+ tickers.
    Build graph features from price behavior only.
    """
    vol_60 = returns.rolling(60).std().iloc[-1]
    mom_60 = close.iloc[-1] / close.shift(60).iloc[-1] - 1
    mom_120 = close.iloc[-1] / close.shift(120).iloc[-1] - 1

    meta = pd.DataFrame({
        "ticker": tickers,
        "vol_60": vol_60.reindex(tickers).values,
        "mom_60": mom_60.reindex(tickers).values,
        "mom_120": mom_120.reindex(tickers).values,
    })

    for c in ["vol_60", "mom_60", "mom_120"]:
        meta[c] = pd.to_numeric(meta[c], errors="coerce")
        meta[c] = meta[c].fillna(meta[c].median())

    return meta


def compute_factor_similarity(meta):
    feats = meta[["vol_60", "mom_60", "mom_120"]].copy()
    scaler = StandardScaler()
    X = scaler.fit_transform(feats)
    sim = cosine_similarity(X)
    return pd.DataFrame(sim, index=meta["ticker"], columns=meta["ticker"])


def build_graph(meta, corr, factor_sim, corr_threshold=0.75, sim_threshold=0.80):
    G = nx.Graph()

    tickers = meta["ticker"].tolist()
    for _, row in meta.iterrows():
        G.add_node(
            row["ticker"],
            vol_60=float(row["vol_60"]),
            mom_60=float(row["mom_60"]),
            mom_120=float(row["mom_120"]),
        )

    for i in range(len(tickers)):
        t1 = tickers[i]
        for j in range(i + 1, len(tickers)):
            t2 = tickers[j]

            c = corr.loc[t1, t2] if (t1 in corr.index and t2 in corr.columns) else np.nan
            s = factor_sim.loc[t1, t2] if (t1 in factor_sim.index and t2 in factor_sim.columns) else np.nan

            if pd.isna(c):
                c = 0.0
            if pd.isna(s):
                s = 0.0

            c = max(0.0, float(c))
            s = float(s)

            if c >= corr_threshold or s >= sim_threshold:
                weight = 0.7 * c + 0.3 * s
                G.add_edge(
                    t1,
                    t2,
                    weight=weight,
                    corr=c,
                    factor_similarity=s,
                )

    return G


def save_graph(G):
    edges = []
    for u, v, d in G.edges(data=True):
        edges.append({
            "source": u,
            "target": v,
            "weight": d["weight"],
            "corr": d["corr"],
            "factor_similarity": d["factor_similarity"],
        })

    pd.DataFrame(edges).to_csv("stock_graph_edges.csv", index=False)
    nx.write_graphml(G, "stock_graph.graphml")


if __name__ == "__main__":
    tickers = load_tickers("tickers.csv")
    print(f"Loaded {len(tickers)} tickers")

    close, failed_chunks = download_prices_chunked(
        tickers,
        period="1y",
        chunk_size=100,
        pause_sec=1.0,
        min_history=120,
    )

    usable_tickers = close.columns.tolist()
    returns = compute_returns(close)
    corr = compute_corr(returns)
    meta = make_simple_meta(usable_tickers, close, returns)
    factor_sim = compute_factor_similarity(meta)

    G = build_graph(meta, corr, factor_sim)

    print(f"Graph nodes: {G.number_of_nodes()}")
    print(f"Graph edges: {G.number_of_edges()}")

    save_graph(G)
    print("Saved stock_graph_edges.csv and stock_graph.graphml")