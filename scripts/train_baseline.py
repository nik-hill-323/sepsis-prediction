"""
Train baseline logistic regression model for sepsis prediction.

This establishes a baseline performance to beat with more advanced models.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import pickle
import sys

# Add scripts directory to path
sys.path.append(str(Path(__file__).parent))
from evaluation import evaluate_model, plot_confusion_matrix, plot_roc_curve, plot_precision_recall_curve

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "baseline"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_preprocessed_data():
    """Load preprocessed data."""
    if not DATA_DIR.exists():
        print(f"Error: Preprocessed data not found at {DATA_DIR}")
        print("Run: python scripts/preprocess.py")
        sys.exit(1)

    X = np.load(DATA_DIR / 'X.npy')
    y = np.load(DATA_DIR / 'y.npy')

    with open(DATA_DIR / 'feature_names.txt', 'r') as f:
        feature_names = [line.strip() for line in f.readlines()]

    print(f"Loaded data: X shape = {X.shape}, y shape = {y.shape}")
    print(f"Sepsis cases: {y.sum()} ({y.mean()*100:.1f}%)")

    return X, y, feature_names


def train_logistic_regression(X_train, y_train, class_weight='balanced'):
    """
    Train logistic regression model.

    Args:
        X_train: Training features
        y_train: Training labels
        class_weight: How to handle class imbalance

    Returns:
        Trained model
    """
    print("\nTraining Logistic Regression...")
    print(f"Class weight strategy: {class_weight}")

    model = LogisticRegression(
        max_iter=1000,
        class_weight=class_weight,
        random_state=42,
        solver='lbfgs'
    )

    model.fit(X_train, y_train)

    print("✓ Training complete!")
    return model


def train_random_forest(X_train, y_train, class_weight='balanced'):
    """
    Train random forest model (alternative baseline).

    Args:
        X_train: Training features
        y_train: Training labels
        class_weight: How to handle class imbalance

    Returns:
        Trained model
    """
    print("\nTraining Random Forest...")
    print(f"Class weight strategy: {class_weight}")

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight=class_weight,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    print("✓ Training complete!")
    return model


def analyze_feature_importance(model, feature_names, top_k=20):
    """Analyze feature importance for tree-based models."""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]

        print(f"\nTop {top_k} Most Important Features:")
        print("-" * 60)
        for i in range(min(top_k, len(feature_names))):
            idx = indices[i]
            print(f"{i+1:2d}. {feature_names[idx]:30s} {importances[idx]:.4f}")


def save_model(model, model_name):
    """Save trained model."""
    model_path = MODELS_DIR / f"{model_name}.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"\n✓ Model saved to: {model_path}")


def main():
    """Main training pipeline."""
    print("=" * 60)
    print("Sepsis Prediction - Baseline Model Training")
    print("=" * 60)
    print()

    # Load data
    X, y, feature_names = load_preprocessed_data()

    # Train/test split
    print("\nSplitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training set: {X_train.shape[0]} patients ({y_train.sum()} with sepsis)")
    print(f"Test set:     {X_test.shape[0]} patients ({y_test.sum()} with sepsis)")

    # Train Logistic Regression
    print("\n" + "=" * 60)
    print("MODEL 1: LOGISTIC REGRESSION")
    print("=" * 60)

    lr_model = train_logistic_regression(X_train, y_train)

    # Predictions
    y_pred_lr = lr_model.predict(X_test)
    y_pred_proba_lr = lr_model.predict_proba(X_test)[:, 1]

    # Evaluate
    print("\n📊 LOGISTIC REGRESSION RESULTS:")
    lr_results = evaluate_model(y_test, y_pred_lr, y_pred_proba_lr)

    # Save model
    save_model(lr_model, 'logistic_regression_baseline')

    # Train Random Forest (comparison)
    print("\n" + "=" * 60)
    print("MODEL 2: RANDOM FOREST (for comparison)")
    print("=" * 60)

    rf_model = train_random_forest(X_train, y_train)

    # Predictions
    y_pred_rf = rf_model.predict(X_test)
    y_pred_proba_rf = rf_model.predict_proba(X_test)[:, 1]

    # Evaluate
    print("\n📊 RANDOM FOREST RESULTS:")
    rf_results = evaluate_model(y_test, y_pred_rf, y_pred_proba_rf)

    # Feature importance
    analyze_feature_importance(rf_model, feature_names)

    # Save model
    save_model(rf_model, 'random_forest_baseline')

    # Generate plots
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)

    plots_dir = RESULTS_DIR / "baseline_plots"
    plots_dir.mkdir(exist_ok=True)

    # Logistic Regression plots
    plot_confusion_matrix(y_test, y_pred_lr, plots_dir / "lr_confusion_matrix.png")
    plot_roc_curve(y_test, y_pred_proba_lr, plots_dir / "lr_roc_curve.png")
    plot_precision_recall_curve(y_test, y_pred_proba_lr, plots_dir / "lr_pr_curve.png")

    # Random Forest plots
    plot_confusion_matrix(y_test, y_pred_rf, plots_dir / "rf_confusion_matrix.png")
    plot_roc_curve(y_test, y_pred_proba_rf, plots_dir / "rf_roc_curve.png")
    plot_precision_recall_curve(y_test, y_pred_proba_rf, plots_dir / "rf_pr_curve.png")

    # Save results to file
    results_path = RESULTS_DIR / "baseline_results.txt"
    with open(results_path, 'w') as f:
        f.write("BASELINE MODEL RESULTS\n")
        f.write("=" * 60 + "\n\n")
        f.write("LOGISTIC REGRESSION\n")
        f.write("-" * 60 + "\n")
        for key, val in lr_results.items():
            f.write(f"{key:20s}: {val}\n")
        f.write("\n")
        f.write("RANDOM FOREST\n")
        f.write("-" * 60 + "\n")
        for key, val in rf_results.items():
            f.write(f"{key:20s}: {val}\n")

    print(f"\n✓ Results saved to: {results_path}")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"\n🎯 Best Utility Score: {max(lr_results['utility_score'], rf_results['utility_score']):.4f}")
    print(f"   - Logistic Regression: {lr_results['utility_score']:.4f}")
    print(f"   - Random Forest:       {rf_results['utility_score']:.4f}")

    print(f"\n📈 Next Goals:")
    print(f"   - Current baseline:  {max(lr_results['utility_score'], rf_results['utility_score']):.4f}")
    print(f"   - Target for LSTM:   0.40")
    print(f"   - State-of-the-art:  0.41")
    print(f"   - Your target:       0.45+")

    print("\n" + "=" * 60)
    print("✅ BASELINE TRAINING COMPLETE!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Review results in:", RESULTS_DIR)
    print("2. Build temporal LSTM model to capture time-series patterns")
    print("3. Try feature engineering to improve performance")
    print("\nTo train LSTM: python scripts/train_lstm.py (coming next!)")


if __name__ == "__main__":
    main()
