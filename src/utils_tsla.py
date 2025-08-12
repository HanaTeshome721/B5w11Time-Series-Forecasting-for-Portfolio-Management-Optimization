# src/utils_tsla.py
import os
import pandas as pd
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaned_financial_data.csv")

def load_tsla_series(data_path=DATA_PATH, price_col_preference=["Adj Close", "AdjClose", "Close"]):
    """Load TSLA price series from cleaned Task1 CSV and return a pd.Series indexed by Date."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Cleaned data not found at {data_path}. Run Task1 first.")
    df = pd.read_csv(data_path, parse_dates=["Date"])
    # Prefer "Ticker" long format
    if "Ticker" in df.columns:
        tsla = df[df["Ticker"] == "TSLA"].copy()
        for p in price_col_preference:
            if p in tsla.columns:
                series = tsla.set_index("Date")[p].sort_index().rename("AdjClose")
                return series.asfreq("B").interpolate(method="time")
    # fallback: flattened column names e.g. TSLA_Close or TSLA_Adj Close
    for col in df.columns:
        if "TSLA" in col and any(x in col for x in ["Adj", "AdjClose", "Adj Close", "Close"]):
            series = df.set_index("Date")[col].sort_index().rename("AdjClose")
            return series.asfreq("B").interpolate(method="time")
    # Last resort: try TSLA Close as '<Ticker>_Close'
    candidates = [c for c in df.columns if c.startswith("TSLA") and "Close" in c]
    if candidates:
        series = df.set_index("Date")[candidates[0]].sort_index().rename("AdjClose")
        return series.asfreq("B").interpolate(method="time")

    raise ValueError("Could not locate TSLA price column in cleaned data.")
