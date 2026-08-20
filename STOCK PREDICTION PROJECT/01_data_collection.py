"""
01_data_collection.py
----------------------------------------------------------------------
Multi-Stock High-Frequency Data Collector (50,000+ Clean Rows Target)
Uses 5-minute intraday interval across 30 liquid tickers.
Saves strictly inside 'output/multi_stock_intraday_price_data.csv' in New York Time.
----------------------------------------------------------------------
"""

import os
import sys
import pandas as pd

OUTPUT_DIR = "output"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "multi_stock_intraday_price_data.csv")

# 30 High-Volume Liquid Stocks & ETFs (guarantees 100,000+ total rows)
TICKERS = [
    "TSLA", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "AMD", "NFLX", "SPY",
    "QQQ", "INTC", "BA", "DIS", "JPM", "BAC", "V", "MA", "HD", "PG",
    "UNH", "XOM", "CVX", "LLY", "COST", "CRM", "ORCL", "WMT", "CSCO", "PEP"
]

def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

def fetch_high_frequency_data(tickers: list[str]) -> pd.DataFrame:
    try:
        import yfinance as yf
        print(f"[INFO] Fetching 5-minute intraday market data for {len(tickers)} tickers...")
    except ImportError:
        print("[ERROR] 'yfinance' is not installed. Run: pip install yfinance")
        sys.exit(1)

    all_data = []

    for ticker in tickers:
        print(f" -> Downloading 5m intraday data for {ticker}...")
        stock = yf.Ticker(ticker)
        
        # 5-minute interval gives ~4,680 rows per ticker over 60 days
        df = stock.history(period="60d", interval="5m")
        
        if df.empty or len(df) < 500:
            # Fallback to 15m if 5m is restricted for a ticker
            df = stock.history(period="60d", interval="15m")

        if df.empty:
            print(f"    [Warning] No data returned for {ticker}. Skipping.")
            continue

        df = df.reset_index()
        date_col = "Datetime" if "Datetime" in df.columns else "Date"
        df.rename(columns={date_col: "Datetime"}, inplace=True)
        
        df["Ticker"] = ticker
        df = df[["Datetime", "Ticker", "Open", "High", "Low", "Close", "Volume"]]
        
        # Data Cleaning & Missing Value Imputation (PDF Point 1)
        df = df.dropna(subset=["Close"]).ffill().bfill()
        all_data.append(df)

    if not all_data:
        raise ValueError("Failed to retrieve market data for tickers.")

    combined_df = pd.concat(all_data, ignore_index=True)
    
    # Explicit New York Time Zone Conversion
    combined_df["Datetime"] = pd.to_datetime(combined_df["Datetime"], utc=True).dt.tz_convert("America/New_York")
    
    return combined_df

def main():
    print("=" * 70)
    print("STEP 1: 50,000+ HIGH-FREQUENCY DATA COLLECTION (NEW YORK TIME)")
    print("=" * 70)

    ensure_output_dir()
    df = fetch_high_frequency_data(TICKERS)
    
    # Save to output/ directory
    df.to_csv(OUTPUT_FILE, index=False)
    
    total_rows = len(df)
    print("=" * 70)
    print(f"[SUCCESS] Download Complete!")
    print(f"Total Rows Collected : {total_rows:,}")
    print(f"Total Tickers        : {df['Ticker'].nunique()}")
    print(f"Saved File Path      : {OUTPUT_FILE}")
    print("=" * 70)

    if total_rows < 50000:
        print("[WARNING] Rows count is below 50,000. Check internet connection or yfinance limits.")

if __name__ == "__main__":
    main()