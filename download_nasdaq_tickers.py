# download_nasdaq_tickers.py
import io
import requests
import pandas as pd

NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"


def is_plain_symbol(sym: str) -> bool:
    sym = str(sym).strip().upper()

    # remove obvious Yahoo-trouble / special issue patterns
    bad_chars = [".", "$", "^", "/"]
    if any(ch in sym for ch in bad_chars):
        return False

    # common special suffixes often used for units/warrants/rights/preferred variants
    bad_suffixes = (
        "W",   # warrant variants often end with W
        "R",   # rights
        "U",   # units
        "P",   # preferred variants
    )

    # Keep short base symbols like AAP, but remove longer suffix-style issues
    if len(sym) >= 5 and sym.endswith(bad_suffixes):
        return False

    return True


def download_nasdaq_tickers(save_path="tickers.csv"):
    r = requests.get(NASDAQ_LISTED_URL, timeout=30)
    r.raise_for_status()

    df = pd.read_csv(io.StringIO(r.text), sep="|")
    df = df[df["Symbol"].notna()]
    df = df[~df["Symbol"].astype(str).str.contains("File Creation Time", na=False)]

    # drop test issues if present
    if "Test Issue" in df.columns:
        df = df[df["Test Issue"] == "N"]

    # keep only non-ETF names if you want stocks only
    if "ETF" in df.columns:
        df = df[df["ETF"] == "N"]

    df["Symbol"] = df["Symbol"].astype(str).str.strip().str.upper()
    df = df[df["Symbol"].map(is_plain_symbol)]

    out = pd.DataFrame({"ticker": sorted(df["Symbol"].drop_duplicates().tolist())})
    out.to_csv(save_path, index=False)

    print(f"Saved {len(out)} cleaned NASDAQ tickers to {save_path}")


if __name__ == "__main__":
    download_nasdaq_tickers()