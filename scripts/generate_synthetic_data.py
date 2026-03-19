"""
Generate synthetic sepsis data for initial model development.

This allows you to start building and testing models immediately while
waiting for real PhysioNet data access.

The synthetic data mimics the structure and statistical properties of
real sepsis data but is completely artificial.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "synthetic"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Set random seed for reproducibility
np.random.seed(42)

def generate_patient(patient_id, has_sepsis=False):
    """Generate synthetic patient time series data."""

    # ICU stay length (hours)
    icu_length = np.random.randint(12, 168)  # 12 hours to 7 days

    # Demographics
    age = np.random.randint(18, 95)
    gender = np.random.choice([0, 1])

    # Initialize vital signs
    hr_base = np.random.normal(80, 15)
    temp_base = np.random.normal(37, 0.5)
    sbp_base = np.random.normal(120, 20)
    resp_base = np.random.normal(16, 4)

    data = []

    # Sepsis onset time if applicable
    if has_sepsis:
        sepsis_onset = np.random.randint(icu_length // 2, icu_length)
    else:
        sepsis_onset = None

    for hour in range(1, icu_length + 1):
        # Base vital signs with random walk
        hr = hr_base + np.random.normal(0, 5)
        temp = temp_base + np.random.normal(0, 0.3)
        sbp = sbp_base + np.random.normal(0, 10)
        dbp = sbp - np.random.randint(30, 50)
        map_val = (sbp + 2 * dbp) / 3
        resp = resp_base + np.random.normal(0, 2)
        o2sat = np.clip(np.random.normal(96, 2), 85, 100)

        # If sepsis, deteriorate vital signs after onset
        if has_sepsis and hour >= sepsis_onset:
            hr += (hour - sepsis_onset) * 2  # Increasing heart rate
            temp += (hour - sepsis_onset) * 0.1  # Fever
            sbp -= (hour - sepsis_onset) * 1  # Decreasing blood pressure
            resp += (hour - sepsis_onset) * 0.5  # Increasing resp rate
            o2sat -= (hour - sepsis_onset) * 0.2  # Decreasing oxygen

        # Lab values (sparse - only measured occasionally)
        is_lab_hour = (hour % 4 == 0) or (hour == 1)  # Labs every 4 hours

        wbc = np.random.normal(7, 2) if is_lab_hour else np.nan
        lactate = np.random.normal(1.5, 0.5) if is_lab_hour else np.nan
        creatinine = np.random.normal(1.0, 0.3) if is_lab_hour else np.nan

        if has_sepsis and hour >= sepsis_onset and is_lab_hour:
            wbc += (hour - sepsis_onset) * 0.5  # Elevated WBC
            lactate += (hour - sepsis_onset) * 0.3  # Elevated lactate

        # Sepsis label: 1 from onset onwards, 0 before
        sepsis_label = 1 if (has_sepsis and hour >= sepsis_onset) else 0

        row = {
            'HR': hr,
            'O2Sat': o2sat,
            'Temp': temp,
            'SBP': sbp,
            'MAP': map_val,
            'DBP': dbp,
            'Resp': resp,
            'EtCO2': np.nan,  # Not always measured
            'BaseExcess': np.nan,
            'HCO3': np.nan,
            'FiO2': np.nan,
            'pH': np.nan,
            'PaCO2': np.nan,
            'SaO2': np.nan,
            'AST': np.nan,
            'BUN': np.nan,
            'Alkalinephos': np.nan,
            'Calcium': np.nan,
            'Chloride': np.nan,
            'Creatinine': creatinine,
            'Bilirubin_direct': np.nan,
            'Glucose': np.random.normal(100, 20) if is_lab_hour else np.nan,
            'Lactate': lactate,
            'Magnesium': np.nan,
            'Phosphate': np.nan,
            'Potassium': np.nan,
            'Bilirubin_total': np.nan,
            'TroponinI': np.nan,
            'Hct': np.random.normal(40, 5) if is_lab_hour else np.nan,
            'Hgb': np.random.normal(13, 2) if is_lab_hour else np.nan,
            'PTT': np.nan,
            'WBC': wbc,
            'Fibrinogen': np.nan,
            'Platelets': np.random.normal(250, 50) if is_lab_hour else np.nan,
            'Age': age,
            'Gender': gender,
            'Unit1': 1,
            'Unit2': 0,
            'HospAdmTime': -24,  # Admitted 24 hours before ICU
            'ICULOS': hour,
            'SepsisLabel': sepsis_label
        }

        data.append(row)

    return pd.DataFrame(data)

def main():
    print("=" * 60)
    print("Generating Synthetic Sepsis Dataset")
    print("=" * 60)
    print()

    # Generate patients
    n_patients = 1000
    sepsis_rate = 0.1  # 10% have sepsis
    n_sepsis = int(n_patients * sepsis_rate)

    print(f"Generating {n_patients} patients...")
    print(f"- {n_sepsis} with sepsis")
    print(f"- {n_patients - n_sepsis} without sepsis")
    print()

    for i in tqdm(range(n_patients), desc="Generating patients"):
        has_sepsis = (i < n_sepsis)
        patient_df = generate_patient(i, has_sepsis=has_sepsis)

        # Save to file
        filename = DATA_DIR / f"patient_{i:05d}.psv"
        patient_df.to_csv(filename, sep='|', index=False)

    print()
    print("=" * 60)
    print("Synthetic Dataset Generated!")
    print("=" * 60)
    print(f"Location: {DATA_DIR}")
    print(f"Files: {len(list(DATA_DIR.glob('*.psv')))} patient records")
    print()
    print("Next steps:")
    print("1. Run: jupyter notebook notebooks/01_data_exploration.ipynb")
    print("2. Build baseline model with synthetic data")
    print("3. Once you have real data, swap it in seamlessly")
    print()
    print("Note: This is SYNTHETIC data for development only.")
    print("For publication, you MUST use real PhysioNet data.")

if __name__ == "__main__":
    main()
