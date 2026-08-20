import os
import sys
import urllib.parse
import pandas as pd

OUTPUT_DIR = "output"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "multi_stock_news_data.csv")
TICKERS = ["TSLA", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "AMD", "NFLX", "SPY"]
API_KEY = os.environ.get("MASSIVE_NEWS_API_KEY", "d2gXyhYg_6Q6Yv0UT6lt0OwqISElYmpG")

def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

def fetch_rss_fallback(ticker: str) -> list[dict]:
    try:
        import feedparser
        query = urllib.parse.quote(f"{ticker} stock news financial market")
        rss_url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
        feed = feedparser.parse(rss_url)
        articles = []
        for entry in feed.entries:
            articles.append({
                "Ticker": ticker,
                "published_raw": entry.get("published", entry.get("updated", "")),
                "title": entry.get("title", ""),
                "summary": entry.get("summary", ""),
                "link": entry.get("link", ""),
                "source": "GoogleNewsRSS"
            })
        return articles
    except Exception:
        return []

def main():
    print("=" * 70)
    print("STEP 2: MULTI-STOCK NEWS SCRAPING")
    print("=" * 70)

    ensure_output_dir()
    all_articles = []

    try:
        import requests
        headers = {"Authorization": f"Bearer {API_KEY}"}
        for ticker in TICKERS:
            url = f"https://newsapi.org/v2/everything?q={ticker}&language=en&sortBy=publishedAt&apiKey={API_KEY}"
            res = requests.get(url, headers=headers, timeout=5)
            if res.status_code == 200:
                data = res.json()
                for item in data.get("articles", []):
                    all_articles.append({
                        "Ticker": ticker,
                        "published_raw": item.get("publishedAt"),
                        "title": item.get("title", ""),
                        "summary": item.get("description", ""),
                        "link": item.get("url", ""),
                        "source": "MassiveAPI"
                    })
            else:
                all_articles.extend(fetch_rss_fallback(ticker))
    except Exception:
        for ticker in TICKERS:
            all_articles.extend(fetch_rss_fallback(ticker))

    # Point 1: Data Cleaning & Reprocessing
    if not all_articles:
        df = pd.DataFrame(columns=["Ticker", "published_dt", "title", "summary", "link", "source"])
    else:
        df = pd.DataFrame(all_articles)
        df["published_dt"] = pd.to_datetime(df["published_raw"], errors="coerce", utc=True).dt.tz_convert("America/New_York")
        df = df.dropna(subset=["published_dt"]).drop_duplicates(subset=["Ticker", "title"])

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\n[SUCCESS] Saved {len(df):,} cleaned news headlines to '{OUTPUT_FILE}'")

if __name__ == "__main__":
    main()