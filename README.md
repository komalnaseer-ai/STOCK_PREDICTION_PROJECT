# 📈 AI-Powered Intraday Multi-Stock Trend Predictor

**Final Internship Project — AI/ML Pre-Internship Program, IT Simplera Institute**

An end-to-end machine learning system that predicts short-term stock **trend regimes (Uptrend vs. Downtrend)** by combining high-frequency intraday price data, technical indicator engineering, and financial news sentiment analysis. The project covers the complete ML lifecycle — data collection, feature engineering, preprocessing, model benchmarking, deep learning, evaluation, and deployment as an interactive Streamlit dashboard.

---

## 📑 Table of Contents

1. [Project Overview](#-project-overview)
2. [Dataset Information](#-dataset-information)
3. [Repository Structure](#-repository-structure)
4. [Environment Setup](#-environment-setup)
5. [Pipeline & Feature Engineering](#-pipeline--feature-engineering)
6. [EDA Findings](#-eda-findings)
7. [Model Training Process](#-model-training-process)
8. [Results & Conclusions](#-results--conclusions)
9. [Streamlit Dashboard](#-streamlit-dashboard)
10. [Screenshots](#-screenshots)
11. [Limitations & Future Work](#-limitations--future-work)

---

## 🧭 Project Overview

Retail and institutional traders alike rely on a mix of **price action** and **market sentiment** to gauge short-term direction. This project builds a supervised classification pipeline that predicts whether a stock's trend, 10 bars into the future, will be **bullish (1)** or **bearish (0)**, using:

- **Technical indicators** derived from 5-minute intraday OHLCV data (RSI, Stochastic %K, EMA/SMA spreads, Bollinger Band position, volatility, volume ratios, etc.)
- **News sentiment features** extracted from real financial headlines using VADER sentiment analysis
- A **time-aware (chronological) train/test split** per ticker to avoid lookahead bias

The final trained models are benchmarked against each other and deployed in a live, interactive **Streamlit dashboard** for real-time testing and simulation.

**Target variable:** `Target = 1` if the 10-bar-ahead EMA(10) is above the 10-bar-ahead EMA(30) (uptrend), else `0` (downtrend).

---

## 📊 Dataset Information

| Dataset | Description | Rows | Key Columns |
|---|---|---|---|
| `multi_stock_intraday_price_data.csv` | Raw 5-minute OHLCV intraday data pulled via `yfinance` for 30 liquid tickers | ~138,000 | Datetime, Ticker, Open, High, Low, Close, Volume |
| `multi_stock_news_data.csv` | Scraped financial news headlines/summaries per ticker (Google News RSS fallback) | ~550 | Ticker, title, summary, published_dt, source |
| `multi_stock_news_with_sentiment.csv` | News data enriched with VADER sentiment scores | ~550 | sentiment_score, sentiment_category, headline_word_count |
| `multi_stock_price_with_indicators.csv` | Price data enriched with technical indicators + target label | ~137,500 | RSI_14, Stoch_K, EMA_Spread, BB_Position, Target |
| `multi_stock_hybrid_dataset.csv` | Price indicators merged with time-aligned sentiment (via `merge_asof`) | ~137,500 | All price + sentiment features |
| `multi_stock_X_train.csv` / `multi_stock_X_test.csv` | Final scaled feature matrices (80/20 chronological split, per ticker) | 110,009 / 27,510 | 11 selected features |
| `multi_stock_y_train.csv` / `multi_stock_y_test.csv` | Target labels for train/test sets | 110,009 / 27,510 | Target |

**Tickers covered:** TSLA, AAPL, MSFT, NVDA, AMZN, GOOGL, META, AMD, NFLX, SPY, QQQ, INTC, BA, DIS, JPM, BAC, V, MA, HD, PG, UNH, XOM, CVX, LLY, COST, CRM, ORCL, WMT, CSCO, PEP.

**Source:** Yahoo Finance (`yfinance`) for price data; Google News RSS for headlines.

---

## 🗂 Repository Structure

```
stock-trend-predictor/
│
├── 01_data_collection.py            # Fetches 5-min intraday OHLCV data for 30 tickers
├── 02_news_scraping.py              # Scrapes financial news headlines per ticker
├── 03_technical_indicators.py       # Engineers technical indicators + trend target
├── 04_news_sentiment_embeddings.py  # VADER sentiment scoring on news headlines
├── 05_merge_datasets.py             # Time-aligned merge of price + sentiment (merge_asof)
├── 06_preprocessing.py              # Chronological train/test split + RobustScaler
├── 07_lazypredict_benchmark.py      # Benchmarks multiple classical ML classifiers
├── 08_neural_network_training.py    # Trains a deep MLP neural network
├── 09_model_evaluation.py           # Confusion matrix, ROC curve, classification report
├── app.py                           # Streamlit live dashboard (deployment)
│
├── output/                          # All generated datasets, models & results
│   ├── multi_stock_intraday_price_data.csv
│   ├── multi_stock_news_data.csv
│   ├── multi_stock_news_with_sentiment.csv
│   ├── multi_stock_price_with_indicators.csv
│   ├── multi_stock_hybrid_dataset.csv
│   ├── multi_stock_X_train.csv / X_test.csv
│   ├── multi_stock_y_train.csv / y_test.csv
│   ├── multi_stock_scaler.joblib
│   ├── multi_stock_benchmark_results.csv
│   ├── multi_stock_nn_model.joblib
│   ├── multi_stock_nn_results.csv
│   └── multi_stock_preprocessing_metadata.json
│
├── requirements.txt                 # All required Python libraries
└── README.md                        # Project documentation (this file)
```

> **Note:** This project follows a modular **numbered pipeline** (`01` → `09`) instead of separate week-wise notebooks, since it is a single end-to-end internship capstone. Each script can be run independently as long as its required input file (produced by the previous step) already exists in `output/`.

---

## ⚙️ Environment Setup

**1. Clone the repository**
```bash
git clone https://github.com/<your-username>/stock-trend-predictor.git
cd stock-trend-predictor
```

**2. Create and activate a virtual environment (recommended)**
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Run the pipeline in order**
```bash
python 01_data_collection.py
python 02_news_scraping.py
python 03_technical_indicators.py
python 04_news_sentiment_embeddings.py
python 05_merge_datasets.py
python 06_preprocessing.py
python 07_lazypredict_benchmark.py
python 08_neural_network_training.py
python 09_model_evaluation.py
```

**5. Launch the interactive dashboard**
```bash
python -m streamlit run app.py
```

---

## 🔧 Pipeline & Feature Engineering

| Step | Script | What it does |
|---|---|---|
| 1 | `01_data_collection.py` | Downloads 5-minute intraday OHLCV data for 30 liquid tickers via `yfinance`, saved in New York time |
| 2 | `02_news_scraping.py` | Collects ticker-specific financial news headlines and summaries (Google News RSS fallback) |
| 3 | `03_technical_indicators.py` | Engineers momentum, trend, oscillator, volatility & volume features per ticker; builds the forward-looking trend `Target` |
| 4 | `04_news_sentiment_embeddings.py` | Runs VADER sentiment analysis on headline + summary text, producing a compound `sentiment_score` |
| 5 | `05_merge_datasets.py` | Aligns news sentiment to the nearest prior price timestamp per ticker using `pandas.merge_asof` (strictly sorted to avoid lookahead leakage) |
| 6 | `06_preprocessing.py` | Splits each ticker's data chronologically (80% train / 20% test) and applies `RobustScaler` to handle outliers in financial data |
| 7 | `07_lazypredict_benchmark.py` | Benchmarks 5 classical classifiers (Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting, Logistic Regression) |
| 8 | `08_neural_network_training.py` | Trains a 3-layer deep MLP (128 → 64 → 32 neurons) with early stopping |
| 9 | `09_model_evaluation.py` | Produces confusion matrix, ROC curve and a full classification report for interpretability |

**Key engineered features:**
- **Momentum:** `Return_1`, `Return_5`, `ROC_10`
- **Trend:** `EMA_Spread` (EMA10 vs EMA30), `EMA_10_Slope`
- **Oscillators:** `RSI_14`, `Stoch_K`
- **Volatility:** `BB_Position` (Bollinger Band position), `Volatility_20`
- **Volume:** `Volume_Ratio`
- **Sentiment:** `sentiment_score`, `sentiment_decayed`, `Volume_Sentiment_Interaction`, `headline_word_count`

All features were scaled with `RobustScaler` (robust to the frequent outliers/spikes present in intraday financial data) and the final 11-feature set was selected after removing raw OHLCV columns and non-predictive identifiers.

---

## 🔍 EDA Findings

- Final engineered dataset: **~137,500 rows × 20 columns**, spanning 30 tickers of 5-minute intraday bars.
- **Target class balance** is close to even (mild skew toward one class depending on the overall market trend during the collection window), so accuracy is a reasonably reliable metric alongside F1-score.
- News coverage is sparse relative to price data (~550 headlines vs. ~138K price bars) — most bars therefore receive a **decayed/carried-forward sentiment value** rather than a fresh signal, which is an intentional trade-off of the `merge_asof` design (uses the most recent available headline for each price timestamp).
- Momentum- and trend-based features (`EMA_Spread`, `RSI_14`, `ROC_10`) showed the strongest visual separation between the two trend classes during exploratory plotting.
- `RobustScaler` was chosen over standard scaling because intraday returns and volume contain sharp outlier spikes that a mean/standard-deviation-based scaler would over-compress.

---

## 🧠 Model Training Process

Two modeling approaches were benchmarked on the same chronologically-split, scaled feature set:

1. **Classical ML benchmark (Step 7):** Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting, and Logistic Regression were trained and evaluated with Accuracy, Precision, Recall, F1-score, and ROC-AUC.
2. **Deep learning model (Step 8):** A Multi-Layer Perceptron (`MLPClassifier`) with a 128 → 64 → 32 hidden-layer architecture, ReLU activation, Adam optimizer, and early stopping (patience = 5) was trained on the same data for a direct classical-vs-deep-learning comparison.

Model interpretability artifacts (confusion matrix, ROC curve, classification report) were generated in Step 9 to validate real-world decision quality beyond a single accuracy number.

---

## 🏆 Results & Conclusions

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest** | **77.71%** | 80.21% | 78.78% | 79.49% | **85.91%** |
| Gradient Boosting | 77.70% | 79.78% | 79.46% | 79.62% | 85.88% |
| HistGradientBoosting | 77.52% | 79.71% | 79.13% | 79.42% | 85.92% |
| Logistic Regression | 77.51% | 79.49% | 79.48% | 79.48% | 85.23% |
| Extra Trees | 75.45% | 77.68% | 77.48% | 77.58% | 83.25% |
| Neural Network (MLP) | 77.46% | 80.08% | 78.38% | 79.22% | 85.88% |

**Conclusions:**
- **Random Forest** delivered the best overall balance of accuracy and ROC-AUC, closely followed by Gradient Boosting and HistGradientBoosting — tree-based ensembles handled the mixed technical + sentiment feature space well.
- The **deep neural network performed competitively** (77.46% accuracy, 85.88% ROC-AUC) but did not outperform the best tree ensemble, suggesting the current feature set is well-suited to tree-based splits and that the dataset size/complexity did not require deep learning to unlock extra signal.
- All models cluster tightly around **~75–78% accuracy**, indicating the engineered feature set captures a genuine, consistent trend signal — but predicting short-term market direction remains inherently noisy, so there is a practical ceiling with this feature set alone.
- Sparse, decayed sentiment coverage (relative to price bars) likely limits how much additional lift sentiment can add; increasing news-scraping frequency/coverage is a natural next improvement.

---

## 🖥 Streamlit Dashboard

`app.py` deploys an interactive dashboard (`streamlit run app.py`) with three sections:

1. **🔮 Live Testing & Simulation** — manually input technical indicator values (RSI, returns, moving-average spreads, etc.) and get a live trend prediction per ticker.
2. **📰 News Sentiment Tester** — enter any financial headline and see real-time VADER sentiment analysis (compound score, positive/neutral/negative breakdown, and a bullish/bearish market-impact signal).
3. **🏆 Model Leaderboard** — compare all trained models side-by-side on Accuracy, Precision, Recall, F1-score, and ROC-AUC.

---

## 📸 Screenshots

> *Add screenshots of key outputs here before submission, for example:*
- Dashboard home page (Predictor tab)
- News Sentiment Tester with a sample headline result
- Model Leaderboard comparison table
- Confusion matrix / ROC curve from `09_model_evaluation.py`

```markdown
![Dashboard Home](screenshots/dashboard_home.png)
![Sentiment Tester](screenshots/sentiment_tester.png)
![Model Leaderboard](screenshots/model_leaderboard.png)
![Confusion Matrix](screenshots/confusion_matrix.png)
```

---

## 🚧 Limitations & Future Work

- **VADER is a general-purpose sentiment lexicon**, not finance-tuned — it can misjudge mixed financial headlines (e.g., "beats revenue expectations but misses on profit margins" scores positive overall because "beats" outweighs "misses" at the word level). A domain-specific model like **FinBERT** would likely improve sentiment accuracy.
- **News coverage is sparse** relative to intraday price bars, limiting the freshness of the sentiment signal for most timestamps.
- Future improvements: expand news sources/frequency, experiment with FinBERT embeddings, add an ensemble/stacking model combining the best tree-based model with the neural network, and extend the dashboard with live data refresh.

---

**Author:** Komal — BS Artificial Intelligence, Superior University, Sargodha
**Program:** AI/ML Pre-Internship Program, IT Simplera Institute (Roll No: AIMLB01-1730)
