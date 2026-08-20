"""
07_lazypredict_benchmark.py
----------------------------------------------------------------------
Classifier Benchmark Evaluation
----------------------------------------------------------------------
"""

import os
import sys
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

OUTPUT_DIR = "output"
BENCHMARK_OUTPUT = os.path.join(OUTPUT_DIR, "multi_stock_benchmark_results.csv")

def main():
    print("=" * 70)
    print("STEP 7: CLASSIFIER BENCHMARK EVALUATION")
    print("=" * 70)

    X_train = pd.read_csv(os.path.join(OUTPUT_DIR, "multi_stock_X_train.csv"))
    X_test = pd.read_csv(os.path.join(OUTPUT_DIR, "multi_stock_X_test.csv"))
    y_train = pd.read_csv(os.path.join(OUTPUT_DIR, "multi_stock_y_train.csv")).values.ravel()
    y_test = pd.read_csv(os.path.join(OUTPUT_DIR, "multi_stock_y_test.csv")).values.ravel()

    models = {
        "HistGradientBoosting": HistGradientBoostingClassifier(max_depth=10, max_iter=250, learning_rate=0.08, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=200, max_depth=7, learning_rate=0.08, random_state=42),
        "LogisticRegression": LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    }

    results = []

    for name, model in models.items():
        print(f" -> Training {name}...")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        try:
            probs = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, probs)
        except Exception:
            auc = 0.50

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)

        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "ROC-AUC": auc
        })

    results_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False)
    results_df.to_csv(BENCHMARK_OUTPUT, index=False)

    print("\n--- Benchmark Results Summary ---")
    print(results_df.to_string(index=False))
    print(f"\n[SUCCESS] Saved benchmark results to '{BENCHMARK_OUTPUT}'")

if __name__ == "__main__":
    main()