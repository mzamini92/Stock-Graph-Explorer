# Stock Graph Explorer

Research-oriented stock graph modeling and visualization project that combines:

- price / momentum / liquidity features
- graph and neighborhood features
- Alpha Vantage fundamentals, earnings, and news-derived features
- hybrid GNN + XGBoost ranking models
- a Streamlit dashboard for graph exploration, model comparison, recommendations, and AI-assisted interpretation

This repository is designed for experimentation, signal research, and model comparison. It is not a production brokerage system.

## What This Repo Does

The project builds a stock relationship graph, engineers technical and fundamental features, trains multiple ranking-model variants, and visualizes the outputs in an interactive dashboard.

Main capabilities:

- Pull historical market data from `yfinance`
- Pull fundamentals / earnings / news data from Alpha Vantage
- Build a stock graph from historical price behavior and factor similarity
- Merge Alpha Vantage features into the historical training set
- Engineer relative fundamental features such as `date_rel_*` and `sector_rel_*`
- Train multiple hybrid and ablation model variants
- Compare walk-forward performance across variants
- Explore nodes, edges, recommendations, and model outputs in Streamlit
- Run an optional AI analyst memo inside the app using a user-supplied OpenAI API key

## Main Files

- [app.py](/Users/uw-user/Desktop/graph_2/app.py)
  Streamlit dashboard for graph exploration, recommendations, model comparison, and AI analysis.

- [hybrid_stock_ranker.py](/Users/uw-user/Desktop/graph_2/hybrid_stock_ranker.py)
  Thin entrypoint for the hybrid ranking pipeline.

- [hybrid_stock_ranker_lib/pipeline.py](/Users/uw-user/Desktop/graph_2/hybrid_stock_ranker_lib/pipeline.py)
  Core training / evaluation pipeline for all model variants.

- [merge_stock_features.py](/Users/uw-user/Desktop/graph_2/merge_stock_features.py)
  Merges Alpha Vantage features into the base training dataset and adds relative / composite AV features.

- [fetch_alpha_vantage_features.py](/Users/uw-user/Desktop/graph_2/fetch_alpha_vantage_features.py)
  Pulls Alpha Vantage overview, earnings, and news features.

- [build_stock_graph_dataset.py](/Users/uw-user/Desktop/graph_2/build_stock_graph_dataset.py)
  Builds the historical price-based modeling dataset from `yfinance`.

- [build_stock_graph.py](/Users/uw-user/Desktop/graph_2/build_stock_graph.py)
  Builds the stock graph and edge files.

## Data Sources

This project uses two main market-data sources:

- `yfinance`
  Used for historical market data such as prices, returns, momentum, liquidity, and graph-building inputs.
  This part is fetched by running the included scripts in this repo; no separate paid market-data integration is wired here.

- Alpha Vantage
  Used for company overview, valuation, balance-sheet metrics, earnings fields, and news-derived features.
  This part requires an Alpha Vantage API key before you run the included fetch script.

The scripts needed to grab, refresh, and process this data are already included in the repository.

Relevant scripts:

- [build_stock_graph_dataset.py](/Users/uw-user/Desktop/graph_2/build_stock_graph_dataset.py)
- [build_stock_graph.py](/Users/uw-user/Desktop/graph_2/build_stock_graph.py)
- [fetch_alpha_vantage_features.py](/Users/uw-user/Desktop/graph_2/fetch_alpha_vantage_features.py)
- [merge_stock_features.py](/Users/uw-user/Desktop/graph_2/merge_stock_features.py)

## APIs And Setup

To refresh the full dataset, you typically run the included scripts yourself:

- `yfinance` data is pulled by the repo scripts directly.
- Alpha Vantage data requires an API key.
- The optional in-app AI Analyst requires an OpenAI API key entered by the user in the Streamlit UI.

If you do not run the fetch scripts, the app and models may be reading stale local CSV outputs from earlier runs.

## Project Flow

Typical workflow:

1. Create or refresh the stock universe.
2. Download price-based data from `yfinance` and build the graph dataset.
3. Fetch Alpha Vantage features using your Alpha Vantage API key.
4. Merge Alpha Vantage features into the historical training set.
5. Train model variants and generate outputs.
6. Open the Streamlit app and inspect results.

Alpha Vantage API note:

- You need an Alpha Vantage API key to run [fetch_alpha_vantage_features.py](/Users/uw-user/Desktop/graph_2/fetch_alpha_vantage_features.py).
- The script expects `ALPHAVANTAGE_API_KEY` to be set, or passed directly as an argument.

`yfinance` note:

- Historical price and graph inputs are refreshed by running [build_stock_graph_dataset.py](/Users/uw-user/Desktop/graph_2/build_stock_graph_dataset.py) and [build_stock_graph.py](/Users/uw-user/Desktop/graph_2/build_stock_graph.py).
- Those scripts are part of this repo and are the intended way to grab the `yfinance`-based data used by the models and dashboard.

Example:

```bash
export ALPHAVANTAGE_API_KEY="YOUR_KEY_HERE"
python fetch_alpha_vantage_features.py
```

Suggested sequence:

```bash
python download_nasdaq_tickers.py
python build_stock_graph_dataset.py
python build_stock_graph.py
python fetch_alpha_vantage_features.py
python merge_stock_features.py
python hybrid_stock_ranker.py
streamlit run app.py
```

## Key Data Files

- [stock_graph_training_dataset.csv](/Users/uw-user/Desktop/graph_2/stock_graph_training_dataset.csv)
  Base historical dataset from `yfinance`-driven price and graph features.

- [alpha_vantage_features_latest.csv](/Users/uw-user/Desktop/graph_2/alpha_vantage_features_latest.csv)
  Latest Alpha Vantage snapshot used for merged features. Requires the Alpha Vantage API workflow.

- [stock_graph_training_dataset_merged.csv](/Users/uw-user/Desktop/graph_2/stock_graph_training_dataset_merged.csv)
  Main merged modeling dataset used by the ranker.

- [stock_graph_sparse.graphml](/Users/uw-user/Desktop/graph_2/stock_graph_sparse.graphml)
  Graph used by the dashboard.

- [stock_graph_sparse_edges.csv](/Users/uw-user/Desktop/graph_2/stock_graph_sparse_edges.csv)
  Sparse edge file used by the ranking pipeline.

## Model Outputs

Model outputs are written to:

- [prod_hybrid_stock_ranker](/Users/uw-user/Desktop/graph_2/prod_hybrid_stock_ranker)

This includes:

- aggregate predictions
- walk-forward metrics
- baseline comparisons
- feature manifests
- per-window artifacts
- per-variant subdirectories

Primary current model:

- `all_features_no_raw_av`

Current benchmark / backup:

- `relative_av_only`

## Streamlit App Features

The dashboard includes:

- graph exploration by ticker
- click-to-select nodes
- dynamic top-neighbor controls
- local and global screeners
- recommendations tab
- model summary and variant comparison
- baseline and walk-forward tabs
- AI Analyst tab using a user-provided OpenAI API key

## AI Analyst Tab

The app can send the current dashboard state to an OpenAI model using a user-supplied API key.

Important notes:

- The key is entered by the user inside the app.
- The app sends the current dashboard payload and analyst prompt to the selected model.
- The AI Analyst is optional and separate from the market-data pipeline.
- Some model/runtime combinations may not have browsing support.
- If browsing is unavailable, the analysis should fall back to dashboard-only interpretation.

## Environment Notes

This repo does not currently include a pinned `requirements.txt` or `pyproject.toml`, so you may need to install dependencies manually.

Common Python packages used here include:

- `pandas`
- `numpy`
- `networkx`
- `streamlit`
- `pyvis`
- `requests`
- `yfinance`
- `scikit-learn`
- `xgboost`
- `torch`
- `torch-geometric`
- `joblib`

## Important Disclaimer

This repository is for research, experimentation, and educational use only.

Nothing in this project, including:

- model scores
- rankings
- recommendations
- AI-generated commentary
- dashboard outputs
- scenario estimates
- price-reaction discussions

should be treated as financial advice, investment advice, legal advice, tax advice, brokerage advice, or a solicitation to buy or sell any security.

Model outputs may be incomplete, noisy, stale, overfit, wrong, or misleading. The models are not guaranteed to be accurate, robust, or suitable for real-money decisions. Historical backtests and walk-forward results do not guarantee future performance.

You are solely responsible for any decisions made using this repository or its outputs.

By using this project, you acknowledge and agree that:

- all information is provided `as is` without warranties of any kind
- the authors and contributors assume no fiduciary duty to users
- the authors and contributors are not responsible or liable for any losses, damages, claims, legal consequences, trading losses, tax consequences, or other harms arising from use of this repository

Always do your own due diligence and consult a licensed financial, legal, and tax professional before making real investment decisions.

## Status

This is an active research codebase. Expect ongoing changes to:

- feature engineering
- model variants
- evaluation logic
- dashboard behavior
- AI prompt behavior

Use the outputs accordingly.
