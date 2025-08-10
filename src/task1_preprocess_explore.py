"""
Task 1: Preprocess and Explore the Data
GMF Investments - Time Series Forecasting for Portfolio Management
"""

# =======================
# IMPORTS
# =======================
import os
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller
from scipy.stats import zscore
from sklearn.preprocessing import MinMaxScaler
import warnings

warnings.filterwarnings("ignore")
plt.style.use("seaborn-v0_8")

# =======================
# CONFIGURATION
# =======================
ASSETS = ["TSLA", "BND", "SPY"]
START_DATE = "2015-07-01"
END_DATE = "2025-07-31"

# Save path
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(DATA_DIR, exist_ok=True)

# =======================
# FUNCTIONS
# =======================
def fetch_data(ticker):
    """Fetch historical financial data from Yahoo Finance."""
    df = yf.download(ticker, start=START_DATE, end=END_DATE)
    df.reset_index(inplace=True)
    df["Ticker"] = ticker
    return df

def adf_test(series, title=""):
    """Perform Augmented Dickey-Fuller test."""
    result = adfuller(series.dropna(), autolag="AIC")
    print(f"\nADF Test: {title}")
    print(f"ADF Statistic: {result[0]}")
    print(f"p-value: {result[1]}")
    if result[1] <= 0.05:
        print("✅ The series is stationary.")
    else:
        print("❌ The series is NOT stationary.")

# =======================
# 1. DATA EXTRACTION
# =======================
dfs = [fetch_data(asset) for asset in ASSETS]
data = pd.concat(dfs, axis=0).reset_index(drop=True)
print("✅ Data downloaded successfully!")
print(data.head())

# =======================
# 2. DATA CLEANING
# =======================
print("\n🔍 Missing values before cleaning:")
print(data.isnull().sum())

data.interpolate(method="linear", inplace=True)
data["Date"] = pd.to_datetime(data["Date"])

# =======================
# 3. BASIC STATISTICS
# =======================
print("\n📊 Basic statistics:")
print(data.describe())

# =======================
# 4. NORMALIZATION (OPTIONAL)
# =======================

# Columns to scale - check if 'Adj Close' exists
scale_cols = ["Open", "High", "Low", "Close", "Volume"]
if "Adj Close" in data.columns:
    scale_cols.append("Adj Close")

scaler = MinMaxScaler()
scaled_data = data.copy()
scaled_data[scale_cols] = scaler.fit_transform(scaled_data[scale_cols])

# =======================
# 5. EDA VISUALIZATIONS
# =======================
for asset in ASSETS:
    asset_df = data[data["Ticker"] == asset]
    plt.figure(figsize=(10, 4))
    plt.plot(asset_df["Date"], asset_df["Close"], label=f"{asset} Close Price")
    plt.title(f"{asset} Closing Price Over Time")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.tight_layout()
    plt.show()

# =======================
# 6. DAILY RETURNS & VOLATILITY
# =======================

# Use 'Adj Close' if exists, else use 'Close'
price_col = "Adj Close" if "Adj Close" in data.columns else "Close"

data["Daily_Return"] = data.groupby("Ticker")[price_col].pct_change()
data["Rolling_Volatility"] = data.groupby("Ticker")["Daily_Return"].rolling(window=20).std().reset_index(level=0, drop=True)

# =======================
# 7. OUTLIER DETECTION
# =======================
for asset in ASSETS:
    asset_df = data[data["Ticker"] == asset].copy()
    asset_df = asset_df.dropna(subset=["Daily_Return"])
    asset_df["Zscore"] = zscore(asset_df["Daily_Return"])
    outliers = asset_df[abs(asset_df["Zscore"]) > 3]
    print(f"\n🚨 Outliers for {asset}:")
    print(outliers[["Date", "Daily_Return", "Zscore"]])

# =======================
# 8. STATIONARITY TEST
# =======================
for asset in ASSETS:
    asset_df = data[data["Ticker"] == asset]
    adf_test(asset_df[price_col], title=f"{asset} Price ({price_col})")
    adf_test(asset_df["Daily_Return"], title=f"{asset} Daily Returns")

# =======================
# 9. RISK METRICS
# =======================
risk_metrics = {}
for asset in ASSETS:
    asset_df = data[data["Ticker"] == asset].dropna(subset=["Daily_Return"])
    mean_return = asset_df["Daily_Return"].mean()
    std_dev = asset_df["Daily_Return"].std()
    var_95 = np.percentile(asset_df["Daily_Return"], 5)
    sharpe_ratio = mean_return / std_dev if std_dev != 0 else np.nan

    risk_metrics[asset] = {
        "Mean Daily Return": mean_return,
        "Volatility": std_dev,
        "VaR (95%)": var_95,
        "Sharpe Ratio": sharpe_ratio,
    }

risk_df = pd.DataFrame(risk_metrics).T
print("\n📊 Risk Metrics:")
print(risk_df)

# =======================
# 10. SAVE CLEAN DATA
# =======================
output_path = os.path.join(DATA_DIR, "cleaned_financial_data.csv")
data.to_csv(output_path, index=False)
print(f"\n💾 Cleaned data saved to: {output_path}")
