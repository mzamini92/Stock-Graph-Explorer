from typing import Dict, List, Tuple

import torch


def build_static_graph(
    edges_df,
    all_tickers: List[str],
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, int], Dict[int, str]]:
    ticker_to_idx = {ticker: index for index, ticker in enumerate(sorted(all_tickers))}
    idx_to_ticker = {index: ticker for ticker, index in ticker_to_idx.items()}

    src = []
    dst = []
    weights = []

    for _, row in edges_df.iterrows():
        source = row["source"]
        target = row["target"]
        if source not in ticker_to_idx or target not in ticker_to_idx:
            continue

        src_idx = ticker_to_idx[source]
        dst_idx = ticker_to_idx[target]
        weight = float(row.get("weight", 1.0))

        src.extend([src_idx, dst_idx])
        dst.extend([dst_idx, src_idx])
        weights.extend([weight, weight])

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_weight = torch.tensor(weights, dtype=torch.float32).view(-1, 1)
    return edge_index, edge_weight, ticker_to_idx, idx_to_ticker
