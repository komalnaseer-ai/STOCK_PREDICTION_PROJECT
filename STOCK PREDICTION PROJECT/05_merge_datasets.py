"""
05_merge_datasets.py
----------------------------------------------------------------------
Merge Indicators with News Sentiment (Fixed merge_asof Sorting)
----------------------------------------------------------------------
"""

import os
import sys
import pandas as pd

OUTPUT_DIR = "output"
PRICE_FILE = os.path.join(OUTPUT_DIR, "multi_stock_price_with_indicators.csv")
NEWS_FILE = os.path.join(OUTPUT_DIR, "multi_stock_news_with_sentiment.csv")
HYBRID_OUTPUT = os.path.join(OUTPUT_DIR, "multi_stock_hybrid_dataset.csv")

def main():
    print("=" * 70)
    print("STEP 5: HYBRID DATASET MERGING")
    print("=" * 70)

    if not os.path.exists(PRICE_FILE):
        print(f"[Error] Price indicators file missing at '{PRICE_FILE}'. Run Step 3 first.")
        sys.exit(1)

    price_df = pd.read_csv(PRICE_FILE)
    price_df["Datetime"] = pd.to_datetime(price_df["Datetime"], utc=True).dt.tz_convert("America/New_York")
    
    # FIX: Must be strictly sorted by 'Datetime' for merge_asof
    price_df = price_df.sort_values("Datetime").reset_index(drop=True)

    has_news = False
    if os.path.exists(NEWS_FILE):
        news_df = pd.read_csv(NEWS_FILE)
        if not news_df.empty and "published_dt" in news_df.columns:
            news_df["published_dt"] = pd.to_datetime(news_df["published_dt"], utc=True).dt.tz_convert("America/New_York")
            # FIX: Must also be strictly sorted by 'published_dt'
            news_df = news_df.sort_values("published_dt").reset_index(drop=True)
            has_news = True

    if has_news:
        merged_df = pd.merge_asof(
            price_df,
            news_df[["published_dt", "Ticker", "sentiment_score"]].dropna(),
            left_on="Datetime",
            right_on="published_dt",
            by="Ticker",
            direction="backward"
        )
        merged_df["sentiment_score"] = merged_df["sentiment_score"].fillna(0.0)
    else:
        merged_df = price_df.copy()
        merged_df["sentiment_score"] = 0.0

    merged_df.to_csv(HYBRID_OUTPUT, index=False)
    print(f"[SUCCESS] Hybrid dataset saved to '{HYBRID_OUTPUT}' ({len(merged_df):,} rows)")

if __name__ == "__main__":
    main()