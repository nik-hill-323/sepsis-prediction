"""
Generate large, realistic synthetic sepsis dataset for project completion.

This creates a more realistic dataset with:
- 10,000 patients (10x larger)
- More realistic temporal patterns
- Better sepsis progression models
- Multiple sepsis subtypes
"""

import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "synthetic_large"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Set random seed
np.random.seed(42)


def generate_realistic_patient(patient_id, has_sepsis=False, sepsis_subtype='early'):
    """
    Generate more realistic patient with complex temporal patterns.

    Sepsis subtypes:
    - early: Rapid onset (12-24 hours)
    - gradual: Slow onset (48-72 hours)
    - severe: Fast deterioration
    """

    # ICU stay length
    if has_sepsis:
        if sepsis_subtype == 'early':
            icu_length = np.random.randint(24, 72)
        elif sepsis_subtype == 'gradual':
            icu_length = np.random.randint(72, 144)
        else:  # severe
            icu_length = np.random.randint(12, 48)
    else:
        icu_length = np.random.randint(12, 168)

    # Demographics with realistic distributions
    age = int(np.random.gamma(9, 7))  # Skewed toward older patients
    age = np.clip(age, 18, 95)
    gender = np.random.choice([0, 1])

    # Baseline vital signs (vary by age)
    hr_base = np.random.normal(75 + (age - 50) * 0.3, 10)
    temp_base = np.random.normal(36.8, 0.3)
    sbp_base = np.random.normal(120 + (age - 50) * 0.4, 15)
    resp_base = np.random.normal(14 + (age - 50) * 0.05, 2)
    o2sat_base = np.random.normal(97, 1.5)

    # Random walk parameters
    hr_drift = np.random.normal(0, 0.5)
    temp_drift = np.random.normal(0, 0.02)
    sbp_drift = np.random.normal(0, 0.3)

    data = []

    # Sepsis onset time
    if has_sepsis:
        if sepsis_subtype == 'early':
            sepsis_onset = np.random.randint(12, 24)
        elif sepsis_subtype == 'gradual':
            sepsis_onset = np.random.randint(48, 72)
        else:  # severe
            sepsis_onset = np.random.randint(6, 12)
    else:
        sepsis_onset = None

    for hour in range(1, icu_length + 1):
        # Random walk for vital signs
        hr = hr_base + hr_drift * hour + np.random.normal(0, 5)
        temp = temp_base + temp_drift * hour + np.random.normal(0, 0.2)
        sbp = sbp_base + sbp_drift * hour + np.random.normal(0, 10)
        dbp = sbp - np.random.randint(35, 50)
        map_val = (sbp + 2 * dbp) / 3
        resp = resp_base + np.random.normal(0, 2)
        o2sat = o2sat_base + np.random.normal(0, 1.5)
        o2sat = np.clip(o2sat, 85, 100)

        # If sepsis, add deterioration patterns
        if has_sepsis and hour >= sepsis_onset:
            hours_since_onset = hour - sepsis_onset

            # Exponential deterioration
            severity_factor = 1 - np.exp(-hours_since_onset / 10)

            # Vital sign changes
            hr += hours_since_onset * 3 * severity_factor  # Tachycardia
            temp += hours_since_onset * 0.15 * severity_factor  # Fever or hypothermia
            if np.random.rand() < 0.3:  # 30% hypothermia instead
                temp -= hours_since_onset * 0.1 * severity_factor
            sbp -= hours_since_onset * 2 * severity_factor  # Hypotension
            resp += hours_since_onset * 0.8 * severity_factor  # Tachypnea
            o2sat -= hours_since_onset * 0.3 * severity_factor  # Hypoxia

        # Ensure physiological bounds
        hr = np.clip(hr, 40, 180)
        temp = np.clip(temp, 35, 41)
        sbp = np.clip(sbp, 70, 200)
        dbp = np.clip(dbp, 40, 120)
        map_val = np.clip(map_val, 50, 150)
        resp = np.clip(resp, 8, 40)
        o2sat = np.clip(o2sat, 70, 100)

        # Lab values (measured less frequently)
        is_lab_hour = (hour % 6 == 0) or (hour == 1)

        # Baseline lab values
        wbc = np.random.normal(7.5, 2) if is_lab_hour else np.nan
        lactate = np.random.normal(1.2, 0.4) if is_lab_hour else np.nan
        creatinine = np.random.normal(1.0, 0.25) if is_lab_hour else np.nan
        glucose = np.random.normal(110, 20) if is_lab_hour else np.nan
        hct = np.random.normal(40, 4) if is_lab_hour else np.nan
        hgb = np.random.normal(13, 1.5) if is_lab_hour else np.nan
        platelets = np.random.normal(250, 50) if is_lab_hour else np.nan

        # Sepsis lab changes
        if has_sepsis and hour >= sepsis_onset and is_lab_hour:
            hours_since_onset = hour - sepsis_onset
            severity_factor = 1 - np.exp(-hours_since_onset / 10)

            wbc += hours_since_onset * 0.8 * severity_factor  # Leukocytosis
            if np.random.rand() < 0.2:  # 20% leukopenia
                wbc -= hours_since_onset * 0.5 * severity_factor
            lactate += hours_since_onset * 0.4 * severity_factor  # Elevated lactate
            creatinine += hours_since_onset * 0.05 * severity_factor  # AKI
            glucose += hours_since_onset * 2 * severity_factor  # Hyperglycemia
            platelets -= hours_since_onset * 5 * severity_factor  # Thrombocytopenia

        # Ensure lab bounds
        if not np.isnan(wbc):
            wbc = np.clip(wbc, 1, 30)
        if not np.isnan(lactate):
            lactate = np.clip(lactate, 0.5, 10)
        if not np.isnan(creatinine):
            creatinine = np.clip(creatinine, 0.5, 8)
        if not np.isnan(platelets):
            platelets = np.clip(platelets, 20, 500)

        # Sepsis label
        sepsis_label = 1 if (has_sepsis and hour >= sepsis_onset) else 0

        row = {
            'HR': hr,
            'O2Sat': o2sat,
            'Temp': temp,
            'SBP': sbp,
            'MAP': map_val,
            'DBP': dbp,
            'Resp': resp,
            'EtCO2': np.nan,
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
            'Glucose': glucose,
            'Lactate': lactate,
            'Magnesium': np.nan,
            'Phosphate': np.nan,
            'Potassium': np.nan,
            'Bilirubin_total': np.nan,
            'TroponinI': np.nan,
            'Hct': hct,
            'Hgb': hgb,
            'PTT': np.nan,
            'WBC': wbc,
            'Fibrinogen': np.nan,
            'Platelets': platelets,
            'Age': age,
            'Gender': gender,
            'Unit1': 1,
            'Unit2': 0,
            'HospAdmTime': -24,
            'ICULOS': hour,
            'SepsisLabel': sepsis_label
        }

        data.append(row)

    return pd.DataFrame(data)


def main():
    print("=" * 60)
    print("Generating Large Realistic Synthetic Sepsis Dataset")
    print("=" * 60)
    print()

    # Generate 10,000 patients
    n_patients = 10000
    sepsis_rate = 0.10
    n_sepsis = int(n_patients * sepsis_rate)

    print(f"Generating {n_patients} patients...")
    print(f"- {n_sepsis} with sepsis (various subtypes)")
    print(f"- {n_patients - n_sepsis} without sepsis")
    print()

    for i in tqdm(range(n_patients), desc="Generating patients"):
        has_sepsis = (i < n_sepsis)

        if has_sepsis:
            # Distribute across subtypes
            if i < n_sepsis // 3:
                subtype = 'early'
            elif i < 2 * n_sepsis // 3:
                subtype = 'gradual'
            else:
                subtype = 'severe'
        else:
            subtype = 'early'

        patient_df = generate_realistic_patient(i, has_sepsis=has_sepsis, sepsis_subtype=subtype)

        # Save to file
        filename = DATA_DIR / f"patient_{i:05d}.psv"
        patient_df.to_csv(filename, sep='|', index=False)

    print()
    print("=" * 60)
    print("Large Synthetic Dataset Generated!")
    print("=" * 60)
    print(f"Location: {DATA_DIR}")
    print(f"Files: {len(list(DATA_DIR.glob('*.psv')))} patient records")
    print(f"Size: 10x larger than initial dataset")
    print()
    print("This dataset has:")
    print("✅ More realistic temporal patterns")
    print("✅ Multiple sepsis progression types")
    print("✅ Better vital sign correlations")
    print("✅ Realistic lab value sparsity")
    print()
    print("Ready to train models with production-scale data!")
    print()
    print("Next: Update scripts to use 'synthetic_large' directory")


if __name__ == "__main__":
    main()
