"""
06_preprocessing.py
----------------------------------------------------------------------
Preprocessing & Scaling
----------------------------------------------------------------------
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler

OUTPUT_DIR = "output"
INPUT_FILE = os.path.join(OUTPUT_DIR, "multi_stock_hybrid_dataset.csv")

def main():
    print("=" * 70)
    print("STEP 6: PREPROCESSING & CLEAN SCALING")
    print("=" * 70)

    if not os.path.exists(INPUT_FILE):
        print(f"[Error] Dataset '{INPUT_FILE}' missing.")
        sys.exit(1)

    df = pd.read_csv(INPUT_FILE)
    df["Datetime"] = pd.to_datetime(df["Datetime"], utc=True)
    df = df.sort_values(["Ticker", "Datetime"]).reset_index(drop=True)

    exclude_cols = ["Datetime", "Ticker", "Target", "Future_Return_5", "published_dt", "Open", "High", "Low", "Close", "Volume"]
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    # Time-based Chronological Split (80% Train, 20% Test)
    train_chunks, test_chunks = [], []
    for ticker, group in df.groupby("Ticker"):
        split_idx = int(len(group) * 0.80)
        train_chunks.append(group.iloc[:split_idx])
        test_chunks.append(group.iloc[split_idx:])

    train_df = pd.concat(train_chunks, ignore_index=True)
    test_df = pd.concat(test_chunks, ignore_index=True)

    X_train_raw = train_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y_train = train_df["Target"].astype(int).values

    X_test_raw = test_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y_test = test_df["Target"].astype(int).values

    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    pd.DataFrame(X_train_scaled, columns=feature_cols).to_csv(os.path.join(OUTPUT_DIR, "multi_stock_X_train.csv"), index=False)
    pd.DataFrame(X_test_scaled, columns=feature_cols).to_csv(os.path.join(OUTPUT_DIR, "multi_stock_X_test.csv"), index=False)
    pd.DataFrame(y_train, columns=["Target"]).to_csv(os.path.join(OUTPUT_DIR, "multi_stock_y_train.csv"), index=False)
    pd.DataFrame(y_test, columns=["Target"]).to_csv(os.path.join(OUTPUT_DIR, "multi_stock_y_test.csv"), index=False)

    joblib.dump(scaler, os.path.join(OUTPUT_DIR, "multi_stock_scaler.joblib"))
    print(f"[SUCCESS] Exported processed train ({len(X_train_scaled):,} rows) and test ({len(X_test_scaled):,} rows) sets.")

if __name__ == "__main__":
    main()