import os
import sys
import pandas as pd
import numpy as np

OUTPUT_DIR = "output"
INPUT_FILE = os.path.join(OUTPUT_DIR, "multi_stock_news_data.csv")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "multi_stock_news_with_sentiment.csv")

def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

def analyze_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        analyzer = SentimentIntensityAnalyzer()
        use_vader = True
        print("[INFO] Using VADER Sentiment Intensity Analyzer.")
    except ImportError:
        use_vader = False
        print("[WARNING] vaderSentiment not installed. Applying fallback dictionary analyzer.")

    positive_words = set(["bullish", "growth", "surge", "gain", "profit", "upward", "record", "revenue", "buy", "outperform", "rally", "rise"])
    negative_words = set(["bearish", "drop", "decline", "loss", "crash", "downward", "risk", "sell", "underperform", "plunge", "fall", "warning"])

    sentiment_scores = []
    text_lengths = []

    for _, row in df.iterrows():
        title = str(row.get("title", ""))
        summary = str(row.get("summary", ""))
        text = f"{title} {summary}".strip()
        text_lengths.append(len(text.split()))

        if use_vader:
            vs = analyzer.polarity_scores(text)
            sentiment_scores.append(vs["compound"])
        else:
            words = text.lower().split()
            pos_count = sum(1 for w in words if w in positive_words)
            neg_count = sum(1 for w in words if w in negative_words)
            total = pos_count + neg_count
            score = (pos_count - neg_count) / float(total) if total > 0 else 0.0
            sentiment_scores.append(score)

    df["sentiment_score"] = sentiment_scores
    df["headline_word_count"] = text_lengths
    df["sentiment_category"] = pd.cut(
        df["sentiment_score"],
        bins=[-1.01, -0.05, 0.05, 1.01],
        labels=["Negative", "Neutral", "Positive"]
    )
    return df

def main():
    print("=" * 70)
    print("STEP 4: NEWS SENTIMENT SCORING & FEATURE EXTRACTION")
    print("=" * 70)

    ensure_output_dir()

    if not os.path.exists(INPUT_FILE):
        print(f"[Notice] Input file '{INPUT_FILE}' not found. Initializing empty dataset structure.")
        df = pd.DataFrame(columns=["Ticker", "published_dt", "title", "summary", "sentiment_score", "headline_word_count", "sentiment_category"])
    else:
        df = pd.read_csv(INPUT_FILE)
        df = analyze_sentiment(df)

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\n[SUCCESS] Saved sentiment features to '{OUTPUT_FILE}' ({len(df):,} rows)")

if __name__ == "__main__":
    main()