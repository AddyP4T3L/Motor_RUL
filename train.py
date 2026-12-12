"""
Training Script - Predictive Maintenance System
=================================================
Orchestrates the full pipeline:
  1. Generate synthetic data
  2. Preprocess signals
  3. Extract features
  4. Train RF & SVM classifiers
  5. Train LSTM for RUL prediction
  6. Save models & evaluation artifacts
"""
import os
import sys
import time
import json
import numpy as np
import pandas as pd

# Force UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from src.data_generator import generate_bearing_dataset
from src.feature_extraction import extract_features_batch
from src.fault_detection import (
    prepare_data, train_random_forest, train_svm,
    evaluate_model, get_feature_importance, save_models
)
from src.rul_prediction import train_lstm
from src.utils import (
    plot_confusion_matrix, plot_feature_importance,
    plot_rul_prediction, plot_training_history, plot_degradation_trend
)


def main():
    start_time = time.time()
    print("=" * 60)
    print("  [*] AI Predictive Maintenance - Training Pipeline")
    print("=" * 60)

    # --- Step 1: Generate Data ---
    print("\n[1/6] Generating synthetic vibration data...")
    master_df = generate_bearing_dataset()

    # --- Step 2: Extract Features ---
    print("\n[2/6] Extracting features from signals...")
    features_path = os.path.join(config.DATA_DIR, "features.csv")

    features_df = extract_features_batch(master_df)
    features_df.to_csv(features_path, index=False)
    print(f"   Saved features to: {features_path}")
    print(f"   Feature matrix shape: {features_df.shape}")

    # --- Step 3: Train Classifiers ---
    print("\n[3/6] Training fault detection classifiers...")
    feature_cols = config.ALL_FEATURES

    X_train, X_test, y_train, y_test, scaler = prepare_data(features_df)

    # Random Forest
    print("\n   Training Random Forest...")
    rf_model = train_random_forest(X_train, y_train)
    rf_results = evaluate_model(rf_model, X_test, y_test, "Random Forest")

    # SVM
    print("\n   Training SVM...")
    svm_model = train_svm(X_train, y_train)
    svm_results = evaluate_model(svm_model, X_test, y_test, "SVM")

    # Save classifiers
    save_models(rf_model, svm_model, scaler)

    # --- Step 4: Train LSTM ---
    print("\n[4/6] Training LSTM for RUL prediction...")
    lstm_model, lstm_history, lstm_eval = train_lstm(features_df, feature_cols)

    # --- Step 5: Generate Plots ---
    print("\n[5/6] Generating evaluation plots...")
    plots_dir = os.path.join(config.DATA_DIR, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Confusion matrices
    plot_confusion_matrix(
        rf_results["confusion_matrix"],
        title="Random Forest - Confusion Matrix",
        save_path=os.path.join(plots_dir, "rf_confusion_matrix.png")
    )
    plot_confusion_matrix(
        svm_results["confusion_matrix"],
        title="SVM - Confusion Matrix",
        save_path=os.path.join(plots_dir, "svm_confusion_matrix.png")
    )

    # Feature importance
    importance_df = get_feature_importance(rf_model, feature_cols)
    importance_df.to_csv(os.path.join(config.DATA_DIR, "feature_importance.csv"), index=False)
    plot_feature_importance(
        importance_df,
        title="Random Forest - Feature Importance",
        save_path=os.path.join(plots_dir, "feature_importance.png")
    )

    # RUL prediction
    plot_rul_prediction(
        lstm_eval["y_test"], lstm_eval["y_pred"],
        title=f"LSTM RUL Prediction (Test Bearing {lstm_eval['test_bearing']})",
        save_path=os.path.join(plots_dir, "rul_prediction.png")
    )

    # Training history
    plot_training_history(
        lstm_history,
        title="LSTM Training History",
        save_path=os.path.join(plots_dir, "lstm_training_history.png")
    )

    # Degradation trends
    for bid in range(config.N_BEARINGS):
        plot_degradation_trend(
            features_df, bearing_id=bid, feature="rms",
            save_path=os.path.join(plots_dir, f"degradation_bearing_{bid}.png")
        )

    # --- Step 6: Save Summary ---
    print("\n[6/6] Saving training summary...")
    summary = {
        "n_bearings": config.N_BEARINGS,
        "n_snapshots": config.N_SNAPSHOTS,
        "n_features": len(feature_cols),
        "feature_names": feature_cols,
        "rf_accuracy": float(rf_results["accuracy"]),
        "rf_f1": float(rf_results["f1_score"]),
        "svm_accuracy": float(svm_results["accuracy"]),
        "svm_f1": float(svm_results["f1_score"]),
        "lstm_rmse": float(lstm_eval["rmse"]),
        "lstm_mae": float(lstm_eval["mae"]),
        "training_time_seconds": round(time.time() - start_time, 1),
    }

    summary_path = os.path.join(config.DATA_DIR, "training_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Print final summary
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"  [OK] Training Complete!")
    print(f"{'='*60}")
    print(f"  Time elapsed:     {elapsed:.1f} seconds")
    print(f"  RF Accuracy:      {rf_results['accuracy']:.4f}")
    print(f"  RF F1 Score:      {rf_results['f1_score']:.4f}")
    print(f"  SVM Accuracy:     {svm_results['accuracy']:.4f}")
    print(f"  SVM F1 Score:     {svm_results['f1_score']:.4f}")
    print(f"  LSTM RMSE:        {lstm_eval['rmse']:.4f}")
    print(f"  LSTM MAE:         {lstm_eval['mae']:.4f}")
    print(f"\n  Models saved to:  {config.MODELS_DIR}")
    print(f"  Plots saved to:   {plots_dir}")
    print(f"\n  >> Run the dashboard:  streamlit run app.py")


if __name__ == "__main__":
    main()
