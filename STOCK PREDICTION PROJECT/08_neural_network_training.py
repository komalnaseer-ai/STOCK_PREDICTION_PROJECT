"""
08_neural_network_training.py
----------------------------------------------------------------------
Deep Learning Neural Network Model Training
----------------------------------------------------------------------
"""

import os
import sys
import joblib
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

OUTPUT_DIR = "output"
NN_MODEL_PATH = os.path.join(OUTPUT_DIR, "multi_stock_nn_model.joblib")
NN_RESULTS_PATH = os.path.join(OUTPUT_DIR, "multi_stock_nn_results.csv")

def main():
    print("=" * 70)
    print("STEP 8: NEURAL NETWORK MODEL TRAINING")
    print("=" * 70)

    X_train_path = os.path.join(OUTPUT_DIR, "multi_stock_X_train.csv")
    X_test_path = os.path.join(OUTPUT_DIR, "multi_stock_X_test.csv")
    y_train_path = os.path.join(OUTPUT_DIR, "multi_stock_y_train.csv")
    y_test_path = os.path.join(OUTPUT_DIR, "multi_stock_y_test.csv")

    if not os.path.exists(X_train_path):
        print("[Error] Preprocessed datasets missing. Run Step 6 first.")
        sys.exit(1)

    X_train = pd.read_csv(X_train_path)
    X_test = pd.read_csv(X_test_path)
    y_train = pd.read_csv(y_train_path).values.ravel()
    y_test = pd.read_csv(y_test_path).values.ravel()

    print(f"[INFO] Training MLP Deep Neural Network on {X_train.shape[0]:,} samples...")
    
    # 3-Layer Deep Architecture (128 -> 64 -> 32)
    nn_model = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        alpha=0.0001,
        batch_size=256,
        learning_rate_init=0.001,
        max_iter=60,
        early_stopping=True,
        n_iter_no_change=5,
        random_state=42,
        verbose=True
    )

    nn_model.fit(X_train, y_train)

    preds = nn_model.predict(X_test)
    probs = nn_model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    auc = roc_auc_score(y_test, probs)

    results_df = pd.DataFrame([{
        "Model": "NeuralNetwork_MLP",
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1,
        "ROC-AUC": auc
    }])

    print("\n--- Neural Network Performance ---")
    print(results_df.to_string(index=False))

    joblib.dump(nn_model, NN_MODEL_PATH)
    results_df.to_csv(NN_RESULTS_PATH, index=False)
    print(f"\n[SUCCESS] Neural Network saved to '{NN_MODEL_PATH}'")

if __name__ == "__main__":
    main()