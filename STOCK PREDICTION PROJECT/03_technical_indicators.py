"""
03_technical_indicators.py
----------------------------------------------------------------------
Trend-Based Feature Engineering & Signal Stabilization
----------------------------------------------------------------------
"""

import os
import sys
import pandas as pd
import numpy as np

OUTPUT_DIR = "output"
INPUT_FILE = os.path.join(OUTPUT_DIR, "multi_stock_intraday_price_data.csv")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "multi_stock_price_with_indicators.csv")

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / (avg_loss + 1e-8)
    return 100 - (100 / (1 + rs))

def calculate_advanced_features(df: pd.DataFrame) -> pd.DataFrame:
    df["Datetime"] = pd.to_datetime(df["Datetime"], utc=True)
    df = df.sort_values(["Ticker", "Datetime"]).reset_index(drop=True)

    processed_chunks = []

    for ticker, group in df.groupby("Ticker"):
        group = group.copy()

        # 1. Price Returns & Multi-lag Momentum
        group["Return_1"] = group["Close"].pct_change(1)
        group["Return_5"] = group["Close"].pct_change(5)
        group["ROC_10"] = (group["Close"] - group["Close"].shift(10)) / (group["Close"].shift(10) + 1e-8)

        # 2. Moving Averages & Trend Slopes
        ema10 = group["Close"].ewm(span=10, adjust=False).mean()
        ema30 = group["Close"].ewm(span=30, adjust=False).mean()
        group["EMA_Spread"] = (ema10 - ema30) / (ema30 + 1e-8)
        group["EMA_10_Slope"] = ema10.pct_change(3)

        # 3. Oscillators (RSI & Stochastic)
        group["RSI_14"] = compute_rsi(group["Close"], 14)
        low14 = group["Low"].rolling(14).min()
        high14 = group["High"].rolling(14).max()
        group["Stoch_K"] = 100 * (group["Close"] - low14) / (high14 - low14 + 1e-8)

        # 4. Volatility & Bollinger Band Width
        rolling_mean = group["Close"].rolling(20).mean()
        rolling_std = group["Close"].rolling(20).std()
        group["BB_Position"] = (group["Close"] - (rolling_mean - 2 * rolling_std)) / (4 * rolling_std + 1e-8)
        group["Volatility_20"] = rolling_std / (rolling_mean + 1e-8)

        # 5. Volume Trend
        vol_ma = group["Volume"].rolling(20).mean()
        group["Volume_Ratio"] = group["Volume"] / (vol_ma + 1e-8)

        # 6. HIGH-SIGNAL TREND TARGET (Predicts 10-bar forward Trend Direction)
        future_ema10 = ema10.shift(-10)
        future_ema30 = ema30.shift(-10)
        group["Target"] = (future_ema10 > future_ema30).astype(int)

        processed_chunks.append(group)

    final_df = pd.concat(processed_chunks, ignore_index=True)
    return final_df.dropna().reset_index(drop=True)

def main():
    print("=" * 70)
    print("STEP 3: ADVANCED TREND FEATURE ENGINEERING")
    print("=" * 70)

    if not os.path.exists(INPUT_FILE):
        print(f"[Error] Missing input file at '{INPUT_FILE}'")
        sys.exit(1)

    df = pd.read_csv(INPUT_FILE)
    df = calculate_advanced_features(df)
    df.to_csv(OUTPUT_FILE, index=False)
    
    target_counts = df["Target"].value_counts(normalize=True).to_dict()
    print(f"[INFO] Total Engineered Rows : {len(df):,}")
    print(f"[INFO] Target Class Balance  : {target_counts}")
    print(f"[SUCCESS] Saved engineered dataset to '{OUTPUT_FILE}'")

if __name__ == "__main__":
    main()