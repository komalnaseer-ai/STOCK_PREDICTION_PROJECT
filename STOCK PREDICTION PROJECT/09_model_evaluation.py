import os
import sys
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report

OUTPUT_DIR = "output"

def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

def main():
    print("=" * 70)
    print("STEP 9: FINAL MODEL EVALUATION & INTERPRETABILITY ARTIFACTS")
    print("Output Location: output/")
    print("=" * 70)

    ensure_output_dir()

    xtest_path = os.path.join(OUTPUT_DIR, "multi_stock_X_test.csv")
    ytest_path = os.path.join(OUTPUT_DIR, "multi_stock_y_test.csv")
    ensemble_path = os.path.join(OUTPUT_DIR, "multi_stock_ensemble_model.joblib")

    if not all([os.path.exists(p) for p in [xtest_path, ytest_path, ensemble_path]]):
        print(f"[Error] Required test files missing in '{OUTPUT_DIR}'. Run Step 8 first.")
        sys.exit(1)

    X_test_df = pd.read_csv(xtest_path)
    X_test = X_test_df.values
    y_test = pd.read_csv(ytest_path).values.ravel()
    ensemble = joblib.load(ensemble_path)

    gb_model = ensemble["gb"]
    y_probs = gb_model.predict_proba(X_test)[:, 1]
    threshold = ensemble.get("threshold", 0.52)
    y_preds = (y_probs >= threshold).astype(int)

    # 1. Point 8: Confusion Matrix Plot
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y_test, y_preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Down", "Up"], yticklabels=["Down", "Up"])
    plt.title("Ensemble Confusion Matrix")
    plt.xlabel("Predicted Direction")
    plt.ylabel("Actual Direction")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "multi_stock_confusion_matrix.png"), dpi=300)
    plt.close()

    # 2. Point 8: ROC-AUC Curve
    plt.figure(figsize=(6, 5))
    fpr, tpr, _ = roc_curve(y_test, y_probs)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "multi_stock_roc_curve.png"), dpi=300)
    plt.close()

    # 3. Point 8: Feature Importance Plot
    plt.figure(figsize=(8, 6))
    feature_names = X_test_df.columns.tolist()
    importances = gb_model.feature_importances_
    indices = np.argsort(importances)[::-1][:15]

    plt.barh(range(len(indices)), importances[indices][::-1], align="center", color="skyblue")
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices][::-1])
    plt.xlabel("Gini Feature Importance")
    plt.title("Top 15 Predictive Features")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "multi_stock_feature_importance.png"), dpi=300)
    plt.close()

    # Final Text Report
    summary_path = os.path.join(OUTPUT_DIR, "multi_stock_final_evaluation_summary.txt")
    with open(summary_path, "w") as f:
        f.write("Multi-Stock Directional Prediction Final Evaluation Report\n")
        f.write("=========================================================\n\n")
        f.write(classification_report(y_test, y_preds))
        f.write(f"\nROC-AUC Score: {roc_auc:.4f}\n")

    print(f"\n[SUCCESS] Saved all visual interpretability artifacts to '{OUTPUT_DIR}/'")

if __name__ == "__main__":
    main()