from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import SAGEConv

from .config import (
    CLS_TARGET,
    DATE_COL,
    GNN_CLS_LOSS_WEIGHT,
    GNN_DROPOUT,
    GNN_EARLY_STOP,
    GNN_EMBED,
    GNN_EPOCHS,
    GNN_HIDDEN,
    GNN_LAYERS,
    GNN_LR,
    GNN_WEIGHT_DECAY,
    REG_TARGET,
    TICKER_COL,
)
from .preprocessing import transform_features


class GraphSageRanker(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        embed_dim: int = 32,
        num_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.dropout = dropout

        self.convs = nn.ModuleList()
        if num_layers == 1:
            self.convs.append(SAGEConv(in_dim, embed_dim))
            last_dim = embed_dim
        else:
            self.convs.append(SAGEConv(in_dim, hidden_dim))
            for _ in range(num_layers - 2):
                self.convs.append(SAGEConv(hidden_dim, hidden_dim))
            self.convs.append(SAGEConv(hidden_dim, embed_dim))
            last_dim = embed_dim

        self.rank_head = nn.Sequential(
            nn.Linear(last_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(last_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor):
        hidden = x
        for layer_idx, conv in enumerate(self.convs):
            hidden = conv(hidden, edge_index)
            if layer_idx != len(self.convs) - 1:
                hidden = F.relu(hidden)
                hidden = F.dropout(hidden, p=self.dropout, training=self.training)

        rank_score = self.rank_head(hidden).squeeze(-1)
        cls_logit = self.cls_head(hidden).squeeze(-1)
        return hidden, rank_score, cls_logit


def pairwise_rank_loss(scores: torch.Tensor, y: torch.Tensor, group_ids: torch.Tensor) -> torch.Tensor:
    losses = []
    for group in torch.unique(group_ids):
        idx = torch.where(group_ids == group)[0]
        if idx.numel() < 2:
            continue

        group_scores = scores[idx]
        group_targets = y[idx]

        diff_targets = group_targets.unsqueeze(1) - group_targets.unsqueeze(0)
        diff_scores = group_scores.unsqueeze(1) - group_scores.unsqueeze(0)

        valid_pairs = diff_targets > 0
        if valid_pairs.sum() == 0:
            continue

        losses.append(F.softplus(-diff_scores[valid_pairs]).mean())

    if not losses:
        return torch.tensor(0.0, device=scores.device, requires_grad=True)
    return torch.stack(losses).mean()


def build_graph_snapshot_for_dates(
    df_slice: pd.DataFrame,
    feature_cols: List[str],
    ticker_to_idx: Dict[str, int],
    keep_cols: List[str],
    imputer: SimpleImputer,
    scaler: StandardScaler,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[pd.Timestamp]]:
    dates = sorted(df_slice[DATE_COL].dropna().unique())
    num_tickers = len(ticker_to_idx)
    feat_dim = len(keep_cols)

    x_blocks = []
    y_reg_blocks = []
    y_cls_blocks = []
    mask_blocks = []
    group_ids = []

    for group_id, current_date in enumerate(dates):
        day = df_slice[df_slice[DATE_COL] == current_date].copy()
        x_day_frame = transform_features(day, feature_cols, keep_cols, imputer, scaler)

        x_day = np.zeros((num_tickers, feat_dim), dtype=np.float32)
        y_reg = np.full(num_tickers, np.nan, dtype=np.float32)
        y_cls = np.full(num_tickers, np.nan, dtype=np.float32)
        mask = np.zeros(num_tickers, dtype=np.float32)

        for row_idx, row in day.iterrows():
            ticker = row[TICKER_COL]
            if ticker not in ticker_to_idx:
                continue

            ticker_idx = ticker_to_idx[ticker]
            x_day[ticker_idx] = x_day_frame.loc[row_idx].values.astype(np.float32)
            y_reg[ticker_idx] = float(row[REG_TARGET]) if pd.notna(row[REG_TARGET]) else np.nan
            y_cls[ticker_idx] = float(row[CLS_TARGET]) if pd.notna(row[CLS_TARGET]) else np.nan
            mask[ticker_idx] = 1.0

        x_blocks.append(x_day)
        y_reg_blocks.append(y_reg)
        y_cls_blocks.append(y_cls)
        mask_blocks.append(mask)
        group_ids.extend([group_id] * num_tickers)

    x = torch.tensor(np.concatenate(x_blocks, axis=0), dtype=torch.float32)
    y_reg = torch.tensor(np.concatenate(y_reg_blocks, axis=0), dtype=torch.float32)
    y_cls = torch.tensor(np.concatenate(y_cls_blocks, axis=0), dtype=torch.float32)
    mask = torch.tensor(np.concatenate(mask_blocks, axis=0), dtype=torch.bool)
    group_ids = torch.tensor(group_ids, dtype=torch.long)
    return x, y_reg, y_cls, mask, group_ids, dates


def repeat_edge_index_for_dates(
    static_edge_index: torch.Tensor,
    num_tickers: int,
    num_dates: int,
) -> torch.Tensor:
    expanded = []
    for date_idx in range(num_dates):
        offset = date_idx * num_tickers
        expanded.append(static_edge_index + offset)
    return torch.cat(expanded, dim=1)


def train_gnn_window(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    feature_cols: List[str],
    keep_cols: List[str],
    imputer: SimpleImputer,
    scaler: StandardScaler,
    ticker_to_idx: Dict[str, int],
    static_edge_index: torch.Tensor,
    device: str = "cpu",
    cls_loss_weight: float = GNN_CLS_LOSS_WEIGHT,
) -> nn.Module:
    num_tickers = len(ticker_to_idx)

    x_tr, yreg_tr, ycls_tr, mask_tr, gid_tr, train_dates = build_graph_snapshot_for_dates(
        train_df,
        feature_cols,
        ticker_to_idx,
        keep_cols,
        imputer,
        scaler,
    )
    x_va, yreg_va, ycls_va, mask_va, gid_va, valid_dates = build_graph_snapshot_for_dates(
        valid_df,
        feature_cols,
        ticker_to_idx,
        keep_cols,
        imputer,
        scaler,
    )

    edge_tr = repeat_edge_index_for_dates(static_edge_index, num_tickers, len(train_dates))
    edge_va = repeat_edge_index_for_dates(static_edge_index, num_tickers, len(valid_dates))

    model = GraphSageRanker(
        in_dim=len(keep_cols),
        hidden_dim=GNN_HIDDEN,
        embed_dim=GNN_EMBED,
        num_layers=GNN_LAYERS,
        dropout=GNN_DROPOUT,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=GNN_LR,
        weight_decay=GNN_WEIGHT_DECAY,
    )

    positives = max(1, int(torch.nan_to_num(ycls_tr[mask_tr], nan=0).sum().item()))
    negatives = max(1, int(mask_tr.sum().item() - positives))
    pos_weight = torch.tensor([negatives / positives], dtype=torch.float32, device=device)
    cls_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_state = None
    best_valid_loss = np.inf
    patience = 0

    x_tr = x_tr.to(device)
    yreg_tr = yreg_tr.to(device)
    ycls_tr = ycls_tr.to(device)
    mask_tr = mask_tr.to(device)
    gid_tr = gid_tr.to(device)
    edge_tr = edge_tr.to(device)

    x_va = x_va.to(device)
    yreg_va = yreg_va.to(device)
    ycls_va = ycls_va.to(device)
    mask_va = mask_va.to(device)
    gid_va = gid_va.to(device)
    edge_va = edge_va.to(device)

    for _ in range(1, GNN_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()

        _, score_tr, logit_tr = model(x_tr, edge_tr)
        rank_loss_tr = pairwise_rank_loss(score_tr[mask_tr], yreg_tr[mask_tr], gid_tr[mask_tr])
        cls_loss_tr = cls_criterion(logit_tr[mask_tr], ycls_tr[mask_tr])
        total_train_loss = rank_loss_tr + cls_loss_weight * cls_loss_tr
        total_train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            _, score_va, logit_va = model(x_va, edge_va)
            rank_loss_va = pairwise_rank_loss(score_va[mask_va], yreg_va[mask_va], gid_va[mask_va])
            cls_loss_va = cls_criterion(logit_va[mask_va], ycls_va[mask_va])
            total_valid_loss = rank_loss_va + cls_loss_weight * cls_loss_va

        valid_value = float(total_valid_loss.item())
        if valid_value < best_valid_loss:
            best_valid_loss = valid_value
            best_state = {key: value.cpu().clone() for key, value in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= GNN_EARLY_STOP:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def infer_gnn_embeddings(
    model: nn.Module,
    df_slice: pd.DataFrame,
    feature_cols: List[str],
    keep_cols: List[str],
    imputer: SimpleImputer,
    scaler: StandardScaler,
    ticker_to_idx: Dict[str, int],
    static_edge_index: torch.Tensor,
    device: str = "cpu",
) -> pd.DataFrame:
    model.eval()

    num_tickers = len(ticker_to_idx)
    x, _, _, _, _, dates = build_graph_snapshot_for_dates(
        df_slice,
        feature_cols,
        ticker_to_idx,
        keep_cols,
        imputer,
        scaler,
    )
    edge_index = repeat_edge_index_for_dates(static_edge_index, num_tickers, len(dates))

    with torch.no_grad():
        embeddings, scores, logits = model(x.to(device), edge_index.to(device))
        embeddings = embeddings.cpu().numpy()
        scores = scores.cpu().numpy()
        probabilities = torch.sigmoid(logits).cpu().numpy()

    rows = []
    sorted_tickers = sorted(ticker_to_idx.keys())
    pointer = 0

    for current_date in dates:
        day = df_slice[df_slice[DATE_COL] == current_date].copy()
        day_tickers = set(day[TICKER_COL].tolist())

        for local_idx, ticker in enumerate(sorted_tickers):
            global_idx = pointer + local_idx
            if ticker not in day_tickers:
                continue

            row = {
                DATE_COL: pd.Timestamp(current_date),
                TICKER_COL: ticker,
                "gnn_rank_score": float(scores[global_idx]),
                "gnn_up_prob": float(probabilities[global_idx]),
            }
            for emb_idx in range(embeddings.shape[1]):
                row[f"gnn_emb_{emb_idx}"] = float(embeddings[global_idx, emb_idx])
            rows.append(row)

        pointer += num_tickers

    return pd.DataFrame(rows)
