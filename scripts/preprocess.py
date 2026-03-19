"""
Preprocessing pipeline for sepsis prediction data.

This script loads patient files, handles missing values, normalizes features,
and prepares data for machine learning models.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import pickle
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Feature groups
VITAL_SIGNS = ['HR', 'O2Sat', 'Temp', 'SBP', 'MAP', 'DBP', 'Resp', 'EtCO2']
LAB_VALUES = ['BaseExcess', 'HCO3', 'FiO2', 'pH', 'PaCO2', 'SaO2', 'AST', 'BUN',
              'Alkalinephos', 'Calcium', 'Chloride', 'Creatinine', 'Bilirubin_direct',
              'Glucose', 'Lactate', 'Magnesium', 'Phosphate', 'Potassium',
              'Bilirubin_total', 'TroponinI', 'Hct', 'Hgb', 'PTT', 'WBC',
              'Fibrinogen', 'Platelets']
DEMOGRAPHICS = ['Age', 'Gender', 'Unit1', 'Unit2', 'HospAdmTime', 'ICULOS']

ALL_FEATURES = VITAL_SIGNS + LAB_VALUES + DEMOGRAPHICS


def load_patient_files(data_path, max_patients=None):
    """
    Load all patient files from directory.

    Args:
        data_path: Path to directory containing .psv files
        max_patients: Maximum number of patients to load (for testing)

    Returns:
        List of patient DataFrames
    """
    patient_files = sorted(list(Path(data_path).glob('*.psv')))

    if max_patients:
        patient_files = patient_files[:max_patients]

    patients = []
    for file in tqdm(patient_files, desc="Loading patients"):
        try:
            df = pd.read_csv(file, sep='|')
            patients.append(df)
        except Exception as e:
            print(f"Error loading {file}: {e}")

    return patients


def create_aggregated_features(patient_df):
    """
    Create aggregated features from patient time series.

    For baseline model, we'll use:
    - Last observed values
    - Mean values over ICU stay
    - Min/Max values
    - Trends (difference between last and first)

    Args:
        patient_df: DataFrame for single patient

    Returns:
        Dictionary of aggregated features
    """
    features = {}

    # Last observed values (most recent state)
    for col in VITAL_SIGNS + LAB_VALUES:
        if col in patient_df.columns:
            last_val = patient_df[col].dropna().iloc[-1] if len(patient_df[col].dropna()) > 0 else np.nan
            features[f'{col}_last'] = last_val

    # Mean values
    for col in VITAL_SIGNS + LAB_VALUES:
        if col in patient_df.columns:
            features[f'{col}_mean'] = patient_df[col].mean()

    # Min/Max for vital signs
    for col in VITAL_SIGNS:
        if col in patient_df.columns:
            features[f'{col}_min'] = patient_df[col].min()
            features[f'{col}_max'] = patient_df[col].max()

    # Trends (change from first to last)
    for col in VITAL_SIGNS:
        if col in patient_df.columns:
            vals = patient_df[col].dropna()
            if len(vals) >= 2:
                features[f'{col}_trend'] = vals.iloc[-1] - vals.iloc[0]
            else:
                features[f'{col}_trend'] = np.nan

    # Demographics (constant per patient)
    for col in DEMOGRAPHICS:
        if col in patient_df.columns:
            features[col] = patient_df[col].iloc[0]

    # ICU length
    features['ICU_length'] = len(patient_df)

    return features


def preprocess_for_baseline(patients, impute_strategy='mean'):
    """
    Preprocess data for baseline (non-temporal) model.

    Args:
        patients: List of patient DataFrames
        impute_strategy: How to handle missing values ('mean', 'median', 'constant')

    Returns:
        X: Feature matrix (samples x features)
        y: Labels (1 = sepsis, 0 = no sepsis)
        feature_names: List of feature names
        scaler: Fitted StandardScaler
        imputer: Fitted Imputer
    """
    print("Creating aggregated features...")

    # Create aggregated features for each patient
    X_list = []
    y_list = []

    for patient_df in tqdm(patients, desc="Aggregating features"):
        features = create_aggregated_features(patient_df)
        X_list.append(features)

        # Label: 1 if patient ever had sepsis, 0 otherwise
        y = int(patient_df['SepsisLabel'].max())
        y_list.append(y)

    # Convert to DataFrame
    X_df = pd.DataFrame(X_list)
    y = np.array(y_list)

    feature_names = X_df.columns.tolist()

    print(f"\nDataset shape: {X_df.shape}")
    print(f"Sepsis cases: {y.sum()} ({y.mean()*100:.1f}%)")
    print(f"Missing values: {X_df.isna().sum().sum()} ({X_df.isna().sum().sum() / X_df.size * 100:.1f}%)")

    # Handle missing values
    print(f"\nImputing missing values (strategy: {impute_strategy})...")
    imputer = SimpleImputer(strategy=impute_strategy)
    X_imputed = imputer.fit_transform(X_df)

    # Normalize features
    print("Normalizing features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    print("Preprocessing complete!")

    return X_scaled, y, feature_names, scaler, imputer


def save_preprocessed_data(X, y, feature_names, scaler, imputer, output_dir):
    """Save preprocessed data and fitted transformers."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save data
    np.save(output_dir / 'X.npy', X)
    np.save(output_dir / 'y.npy', y)

    # Save feature names
    with open(output_dir / 'feature_names.txt', 'w') as f:
        f.write('\n'.join(feature_names))

    # Save transformers
    with open(output_dir / 'scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

    with open(output_dir / 'imputer.pkl', 'wb') as f:
        pickle.dump(imputer, f)

    print(f"\nSaved preprocessed data to: {output_dir}")


def main():
    """Main preprocessing pipeline."""
    print("=" * 60)
    print("Sepsis Prediction - Data Preprocessing")
    print("=" * 60)
    print()

    # Use large synthetic dataset
    data_path = DATA_DIR / "synthetic_large"

    if not data_path.exists():
        print(f"Error: Data directory not found: {data_path}")
        print("Run: python scripts/generate_synthetic_data.py")
        return

    # Load patients
    print(f"Loading data from: {data_path}")
    patients = load_patient_files(data_path)
    print(f"Loaded {len(patients)} patients")

    # Preprocess for baseline model
    X, y, feature_names, scaler, imputer = preprocess_for_baseline(patients)

    # Save
    output_dir = PROCESSED_DIR / "baseline"
    save_preprocessed_data(X, y, feature_names, scaler, imputer, output_dir)

    # Summary statistics
    print("\n" + "=" * 60)
    print("Dataset Summary")
    print("=" * 60)
    print(f"Total patients: {len(patients)}")
    print(f"Features: {len(feature_names)}")
    print(f"Sepsis cases: {y.sum()} ({y.mean()*100:.1f}%)")
    print(f"No sepsis: {len(y) - y.sum()} ({(1-y.mean())*100:.1f}%)")
    print(f"\nClass imbalance ratio: 1:{(len(y) - y.sum()) / y.sum():.1f}")
    print("\nNext step: python scripts/train_baseline.py")


if __name__ == "__main__":
    main()
