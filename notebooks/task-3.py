# src/task3_forecast.py
"""
Task 3 - Forecast Future Market Trends (TSLA)
Usage examples:
    python src/task3_forecast.py --months 6 --models arima lstm
    python src/task3_forecast.py --months 12 --models arima
Outputs:
 - models/task3/tsla_forecast_arima.csv
 - models/task3/tsla_forecast_lstm.csv
 - reports/figures/tsla_forecast_{arima|lstm}.png
"""

import os
import argparse
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from datetime import timedelta
from pathlib import Path

from statsmodels.tsa.statespace.sarimax import SARIMAXResults  # type: ignore
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

from src.utils_tsla import load_tsla_series

# Directories
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_TASK2_DIR = os.path.join(BASE_DIR, "models", "task2")
OUTPUT_DIR = os.path.join(BASE_DIR, "models", "task3")
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

def business_days_for_months(months):
    """Approximate trading days for months (21 trading days per month)."""
    return int(months * 21)

# ---------------- ARIMA forecasting ----------------
def arima_forecast(arima_model_path, series, horizon_days):
    """Load pmdarima/sarimax model and forecast horizon_days business days.
       Returns preds Series and conf_int dataframe with same index."""
    # try pmdarima joblib or statsmodels SARIMAXResults
    model = None
    try:
        model = joblib.load(arima_model_path)
    except Exception:
        # Try statsmodels model
        try:
            model = SARIMAXResults.load(arima_model_path)
        except Exception as e:
            raise ValueError(f"Could not load ARIMA model from {arima_model_path}: {e}")

    # Use model.predict with return_conf_int if pmdarima; handle statsmodels differently
    if hasattr(model, "predict") and "pmdarima" in type(model).__module__:
        preds, conf = model.predict(n_periods=horizon_days, return_conf_int=True)
        last_date = series.index.max()
        idx = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=horizon_days)
        preds_s = pd.Series(preds, index=idx, name="ARIMA_Forecast")
        conf_df = pd.DataFrame(conf, index=idx, columns=["Lower", "Upper"])
        return preds_s, conf_df
    else:
        # statsmodels SARIMAXResults: get_forecast
        last_date = series.index.max()
        idx = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=horizon_days)
        f = model.get_forecast(steps=horizon_days)
        preds = f.predicted_mean
        conf = f.conf_int(alpha=0.05)
        preds.index = idx
        conf.index = idx
        conf.columns = ["Lower", "Upper"]
        preds.name = "ARIMA_Forecast"
        return preds, conf

# ---------------- LSTM forecasting with uncertainty ----------------
def lstm_forecast_with_uncertainty(lstm_model_path, series, horizon_days, n_simulations=200, seq_len=60):
    """Generate point forecast and simulated prediction intervals for LSTM.
       Approach:
         - Fit MinMaxScaler on historical series (best-effort; ensure same scaling used at training).
         - Deterministic run to get point forecast.
         - Estimate residual std on the 'train-like' portion by running model over historical rolling windows.
         - Monte-Carlo: iteratively forecast horizon, at each step add noise sampled from residual distribution in scaled space.
    """
    # load model
    model = load_model(lstm_model_path)
    # scaler: fit on entire series (best effort)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series.values.reshape(-1,1)).flatten()

    # create function to iteratively predict given last_window (scaled)
    def predict_horizon_from_window(last_window_scaled):
        preds_scaled = []
        window = last_window_scaled.copy()
        for _ in range(horizon_days):
            x = np.array(window[-seq_len:]).reshape(1, seq_len, 1)
            yhat = model.predict(x, verbose=0)[0,0]
            preds_scaled.append(yhat)
            window = np.append(window, yhat)
        return np.array(preds_scaled)

    # point forecast
    last_window = scaled[-seq_len:]
    preds_scaled = predict_horizon_from_window(last_window)
    preds = scaler.inverse_transform(preds_scaled.reshape(-1,1)).flatten()
    last_date = series.index.max()
    idx = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=horizon_days)
    preds_series = pd.Series(preds, index=idx, name="LSTM_Forecast")

    # estimate residuals by running model on historical windows (in-sample one-step-ahead residuals)
    residuals = []
    for i in range(seq_len, len(scaled)):
        window = scaled[i-seq_len:i]
        x = window.reshape(1, seq_len, 1)
        y_pred = model.predict(x, verbose=0)[0,0]
        residuals.append(scaled[i] - y_pred)
    residuals = np.array(residuals)
    resid_std = residuals.std() if len(residuals)>0 else 0.0

    # Monte Carlo simulations
    sims = np.zeros((n_simulations, horizon_days))
    rng = np.random.default_rng(42)
    for s in range(n_simulations):
        window = last_window.copy().tolist()
        sim_preds = []
        for t in range(horizon_days):
            x = np.array(window[-seq_len:]).reshape(1, seq_len, 1)
            yhat = model.predict(x, verbose=0)[0,0]
            # add gaussian noise in scaled space using residual std
            yhat_noisy = yhat + rng.normal(0, resid_std)
            sim_preds.append(yhat_noisy)
            window.append(yhat_noisy)
        sims[s, :] = scaler.inverse_transform(np.array(sim_preds).reshape(-1,1)).flatten()

    lower = np.percentile(sims, 2.5, axis=0)
    upper = np.percentile(sims, 97.5, axis=0)
    conf_df = pd.DataFrame({"Lower": lower, "Upper": upper}, index=idx)
    return preds_series, conf_df, resid_std

# ---------------- plotting & saving ----------------
def plot_forecast(series, preds, conf_df, model_name):
    last_hist_to_plot = 252  # ~1 year
    plt.figure(figsize=(12,6))
    plt.plot(series.index[-last_hist_to_plot:], series.values[-last_hist_to_plot:], label="Historical")
    plt.plot(preds.index, preds.values, label=f"{model_name} Forecast")
    if conf_df is not None:
        plt.fill_between(conf_df.index, conf_df["Lower"], conf_df["Upper"], color="orange", alpha=0.2, label="95% CI")
    plt.title(f"TSLA Forecast ({model_name}) - next {len(preds)} business days")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    fig_path = os.path.join(FIG_DIR, f"tsla_forecast_{model_name}.png")
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.show()
    print(f"Saved figure: {fig_path}")

def save_forecast_csv(preds, conf_df, model_name):
    out = pd.DataFrame({"Forecast": preds})
    if conf_df is not None:
        out = out.join(conf_df)
    out_path = os.path.join(OUTPUT_DIR, f"tsla_forecast_{model_name}.csv")
    out.to_csv(out_path, index=True)
    print(f"Saved forecast CSV: {out_path}")

# ---------------- main ----------------
def main(months=6, use_models=("arima","lstm")):
    months = float(months)
    horizon_days = business_days_for_months(months)
    print(f"Forecast horizon: {months} months ≈ {horizon_days} trading days")

    series = load_tsla_series()
    print(f"Loaded TSLA series: {len(series)} records, last date {series.index.max().date()}")

    # ARIMA
    if "arima" in use_models:
        arima_path_candidate = os.path.join(MODELS_TASK2_DIR, "arima_model.joblib")
        if os.path.exists(arima_path_candidate):
            print("Running ARIMA forecast...")
            preds_arima, conf_arima = arima_forecast(arima_path_candidate, series, horizon_days)
            plot_forecast(series, preds_arima, conf_arima, "ARIMA")
            save_forecast_csv(preds_arima, conf_arima, "arima")
        else:
            print(f"ARIMA model not found at {arima_path_candidate}; skipping ARIMA.")

    # LSTM
    if "lstm" in use_models:
        lstm_path_candidate = os.path.join(MODELS_TASK2_DIR, "lstm_model.h5")
        if os.path.exists(lstm_path_candidate):
            print("Running LSTM forecast (with simulated CI)...")
            preds_lstm, conf_lstm, resid_std = lstm_forecast_with_uncertainty(lstm_path_candidate, series, horizon_days, n_simulations=200, seq_len=60)
            print(f"Estimated in-sample residual std (scaled space): {resid_std:.6f}")
            plot_forecast(series, preds_lstm, conf_lstm, "LSTM")
            save_forecast_csv(preds_lstm, conf_lstm, "lstm")
        else:
            print(f"LSTM model not found at {lstm_path_candidate}; skipping LSTM.")

    # Short textual summary (basic)
    print("\n--- Quick Interpretation Template ---")
    print("1) Long-term trend: inspect plotted forecast for upward/downward slope vs historical.")
    print("2) Volatility: examine CI width; widening CI implies greater uncertainty further out.")
    print("3) Market opportunities/risks: use forecast mean + CI to identify potential up/down scenarios.\n")
    print("Saved CSVs and figures under models/task3/ and reports/figures/. Review plots for detailed interpretation.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--months", type=float, default=6, help="Forecast horizon in months (6-12 recommended)")
    parser.add_argument("--models", nargs="+", default=["arima","lstm"], help="Which models to run: arima lstm")
    args = parser.parse_args()
    main(months=args.months, use_models=[m.lower() for m in args.models])
