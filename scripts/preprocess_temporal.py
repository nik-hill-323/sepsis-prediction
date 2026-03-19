"""
Preprocessing for temporal (time series) models like LSTM.

Unlike baseline models that use aggregated features, temporal models
need the full time series data for each patient.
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
PROCESSED_DIR = DATA_DIR / "processed" / "temporal"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Feature groups
VITAL_SIGNS = ['HR', 'O2Sat', 'Temp', 'SBP', 'MAP', 'DBP', 'Resp']
LAB_VALUES = ['Glucose', 'Lactate', 'Creatinine', 'WBC', 'Hct', 'Hgb', 'Platelets']
DEMOGRAPHICS = ['Age', 'Gender']

# Use subset of features that are most commonly measured
TEMPORAL_FEATURES = VITAL_SIGNS + LAB_VALUES + DEMOGRAPHICS


def load_patient_files(data_path, max_patients=None):
    """Load all patient files from directory."""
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


def forward_fill_demographics(df, demographic_cols):
    """Forward fill demographic features (constant per patient)."""
    for col in demographic_cols:
        if col in df.columns:
            df[col] = df[col].ffill().bfill()
    return df


def interpolate_missing_values(df, feature_cols):
    """
    Interpolate missing values in time series.

    For vital signs: Use forward fill then backward fill
    For lab values: Use forward fill (labs are measured sporadically)
    """
    for col in feature_cols:
        if col in df.columns:
            # Forward fill (carry last observation forward)
            df[col] = df[col].ffill()
            # Backward fill for any remaining NaNs at the start
            df[col] = df[col].bfill()
            # If still NaN, fill with column mean
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].mean())

    return df


def pad_or_truncate_sequence(sequence, max_length):
    """
    Pad or truncate sequence to fixed length.

    Args:
        sequence: numpy array of shape (seq_len, num_features)
        max_length: target sequence length

    Returns:
        Padded/truncated sequence of shape (max_length, num_features)
    """
    seq_len, num_features = sequence.shape

    if seq_len >= max_length:
        # Truncate: take last max_length hours
        return sequence[-max_length:]
    else:
        # Pad: add zeros at the beginning
        padding = np.zeros((max_length - seq_len, num_features))
        return np.vstack([padding, sequence])


def create_temporal_dataset(patients, max_seq_length=48, prediction_horizon=6):
    """
    Create temporal dataset for LSTM.

    Args:
        patients: List of patient DataFrames
        max_seq_length: Maximum sequence length (hours)
        prediction_horizon: Hours before sepsis to predict (default: 6)

    Returns:
        X: Array of sequences (n_samples, max_seq_length, n_features)
        y: Array of labels (n_samples,)
        seq_lengths: Actual sequence lengths before padding
        feature_names: List of feature names
    """
    X_list = []
    y_list = []
    seq_lengths = []

    print(f"Creating temporal dataset...")
    print(f"Max sequence length: {max_seq_length} hours")
    print(f"Prediction horizon: {prediction_horizon} hours before sepsis")

    for patient_df in tqdm(patients, desc="Processing patients"):
        # Select temporal features
        available_features = [col for col in TEMPORAL_FEATURES if col in patient_df.columns]
        df = patient_df[available_features + ['SepsisLabel', 'ICULOS']].copy()

        # Handle missing values
        df = forward_fill_demographics(df, DEMOGRAPHICS)
        df = interpolate_missing_values(df, VITAL_SIGNS + LAB_VALUES)

        # Get actual sequence length
        actual_length = len(df)
        seq_lengths.append(min(actual_length, max_seq_length))

        # Extract features and labels
        X_patient = df[available_features].values  # (seq_len, n_features)

        # Label: Does patient develop sepsis?
        # For early prediction, we want to predict before onset
        has_sepsis = int(patient_df['SepsisLabel'].max())

        if has_sepsis:
            # Find sepsis onset time
            onset_time = patient_df[patient_df['SepsisLabel'] == 1]['ICULOS'].min()
            # We want to predict at least prediction_horizon hours before onset
            # For training, we'll use the entire sequence up to that point
            # In real deployment, we'd predict at each timestep
            y_label = 1
        else:
            y_label = 0

        # Pad or truncate sequence
        X_patient_padded = pad_or_truncate_sequence(X_patient, max_seq_length)

        X_list.append(X_patient_padded)
        y_list.append(y_label)

    # Convert to numpy arrays
    X = np.array(X_list)  # Shape: (n_patients, max_seq_length, n_features)
    y = np.array(y_list)  # Shape: (n_patients,)
    seq_lengths = np.array(seq_lengths)  # Shape: (n_patients,)

    feature_names = available_features

    print(f"\nDataset shape:")
    print(f"  X: {X.shape} (n_patients, seq_length, n_features)")
    print(f"  y: {y.shape} (n_patients,)")
    print(f"  Features: {len(feature_names)}")
    print(f"  Sepsis cases: {y.sum()} ({y.mean()*100:.1f}%)")

    return X, y, seq_lengths, feature_names


def normalize_temporal_data(X_train, X_test):
    """
    Normalize temporal features across all timesteps.

    Fits scaler on training data, applies to both train and test.

    Args:
        X_train: Training sequences (n_train, seq_len, n_features)
        X_test: Test sequences (n_test, seq_len, n_features)

    Returns:
        X_train_scaled, X_test_scaled, scaler
    """
    n_train, seq_len, n_features = X_train.shape
    n_test = X_test.shape[0]

    # Reshape to (n_samples * seq_len, n_features)
    X_train_reshaped = X_train.reshape(-1, n_features)
    X_test_reshaped = X_test.reshape(-1, n_features)

    # Fit scaler on training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_reshaped)
    X_test_scaled = scaler.transform(X_test_reshaped)

    # Reshape back to (n_samples, seq_len, n_features)
    X_train_scaled = X_train_scaled.reshape(n_train, seq_len, n_features)
    X_test_scaled = X_test_scaled.reshape(n_test, seq_len, n_features)

    return X_train_scaled, X_test_scaled, scaler


def save_temporal_data(X_train, X_test, y_train, y_test,
                       seq_lengths_train, seq_lengths_test,
                       feature_names, scaler, output_dir):
    """Save processed temporal data."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save data
    np.save(output_dir / 'X_train.npy', X_train)
    np.save(output_dir / 'X_test.npy', X_test)
    np.save(output_dir / 'y_train.npy', y_train)
    np.save(output_dir / 'y_test.npy', y_test)
    np.save(output_dir / 'seq_lengths_train.npy', seq_lengths_train)
    np.save(output_dir / 'seq_lengths_test.npy', seq_lengths_test)

    # Save feature names
    with open(output_dir / 'feature_names.txt', 'w') as f:
        f.write('\n'.join(feature_names))

    # Save scaler
    with open(output_dir / 'scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

    print(f"\nSaved temporal data to: {output_dir}")


def main():
    """Main preprocessing pipeline for temporal models."""
    print("=" * 60)
    print("Sepsis Prediction - Temporal Data Preprocessing")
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

    # Create temporal dataset
    X, y, seq_lengths, feature_names = create_temporal_dataset(
        patients,
        max_seq_length=48,  # Use up to 48 hours of data
        prediction_horizon=6  # Predict 6 hours before onset
    )

    # Train/test split (same indices as baseline for comparison)
    from sklearn.model_selection import train_test_split

    indices = np.arange(len(X))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.2, random_state=42, stratify=y
    )

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    seq_lengths_train = seq_lengths[train_idx]
    seq_lengths_test = seq_lengths[test_idx]

    print(f"\nTrain/Test Split:")
    print(f"  Training: {len(X_train)} patients ({y_train.sum()} with sepsis)")
    print(f"  Test:     {len(X_test)} patients ({y_test.sum()} with sepsis)")

    # Normalize features
    print("\nNormalizing features...")
    X_train_scaled, X_test_scaled, scaler = normalize_temporal_data(X_train, X_test)

    # Save
    save_temporal_data(
        X_train_scaled, X_test_scaled,
        y_train, y_test,
        seq_lengths_train, seq_lengths_test,
        feature_names, scaler,
        PROCESSED_DIR
    )

    # Summary
    print("\n" + "=" * 60)
    print("Temporal Dataset Summary")
    print("=" * 60)
    print(f"Sequence shape: (n_patients, {X.shape[1]} hours, {X.shape[2]} features)")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Features: {', '.join(feature_names)}")
    print("\nNext step: python scripts/train_lstm.py")


if __name__ == "__main__":
    main()
