# Sepsis Prediction with Deep Learning

Early detection of sepsis onset in ICU patients using bidirectional LSTM networks — flagging at-risk patients 6–12 hours before clinical diagnosis.

---

## Why I Built This

Sepsis kills over 11 million people globally every year and is one of the leading causes of ICU mortality. What makes it particularly devastating is how treatable it is *if caught early* — yet mortality increases roughly 7.6% for every hour treatment is delayed.

The challenge is that clinical diagnosis is largely reactive: by the time the criteria are met, the window for optimal intervention is already closing. But vital signs and lab values often start drifting hours before that point. I wanted to see how well a model trained on that temporal drift could predict sepsis onset before it becomes obvious.

This project builds an end-to-end prediction pipeline — from synthetic data generation and preprocessing, through model training and evaluation, to a REST API and interactive web dashboard.

---

## Results

Trained on 10,000 synthetic ICU patient records with a 48-hour observation window:

| Model | Sensitivity | Specificity | ROC-AUC | Utility Score |
|-------|------------|-------------|---------|---------------|
| Logistic Regression | 96.0% | 99.7% | 0.9926 | 0.0878 |
| Random Forest | 92.5% | 100.0% | 0.9881 | 0.0775 |
| **Bidirectional LSTM** | **98.0%** | 86.2% | 0.9753 | 0.0878 |

The LSTM caught **196 out of 200 sepsis cases** in the test set (only 4 missed). Sensitivity is prioritized over specificity here — in a clinical context, a missed sepsis case is far more dangerous than a false alarm.

Evaluation uses the **PhysioNet Challenge 2019 utility score**, which rewards early detection and penalizes both false alarms and late predictions.

---

## Project Structure

```
sepsis-prediction/
├── app_ui.py                    # Streamlit web dashboard
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── api/
│   ├── app.py                   # FastAPI REST backend
│   └── test_api.py
├── scripts/
│   ├── generate_large_synthetic_data.py
│   ├── preprocess.py            # Feature aggregation for baseline models
│   ├── preprocess_temporal.py   # Time series preprocessing for LSTM
│   ├── train_baseline.py        # Logistic Regression + Random Forest
│   ├── train_lstm.py            # Bidirectional LSTM (PyTorch)
│   └── evaluation.py            # PhysioNet utility score + metrics
├── models/
│   ├── lstm_best.pth
│   ├── logistic_regression_baseline.pkl
│   └── random_forest_baseline.pkl
├── data/
│   ├── synthetic_large/         # 10,000 synthetic patient records (PSV)
│   └── processed/               # Preprocessed arrays (baseline + temporal)
├── results/
│   ├── baseline_plots/          # ROC, PR, confusion matrix plots
│   ├── lstm_plots/
│   ├── baseline_results.txt
│   └── lstm_results.txt
└── docs/
    ├── web_ui_guide.md
    ├── deployment.md
    └── real_data.md
```

---

## Quickstart

### Prerequisites

```bash
python >= 3.11
pip install -r requirements.txt
pip install streamlit plotly
```

### Run the Web Dashboard

```bash
# Terminal 1: start the API
python api/app.py

# Terminal 2: start the UI
streamlit run app_ui.py
```

Open [http://localhost:8501](http://localhost:8501) — you'll get an interactive dashboard where you can enter patient vitals, run demo scenarios, and see real-time risk predictions.

API docs are at [http://localhost:8000/docs](http://localhost:8000/docs).

### Train From Scratch

```bash
# Generate synthetic data
python scripts/generate_large_synthetic_data.py

# Baseline models (Logistic Regression + Random Forest)
python scripts/preprocess.py
python scripts/train_baseline.py

# LSTM
python scripts/preprocess_temporal.py
python scripts/train_lstm.py
```

---

## How It Works

### Data

Each patient record is a 48-hour time series with 16 clinical features sampled hourly:

- **Vital signs (7):** Heart rate, O2 saturation, temperature, systolic/diastolic/mean arterial pressure, respiratory rate
- **Lab values (7):** Glucose, lactate, creatinine, WBC, hematocrit, hemoglobin, platelets
- **Demographics (2):** Age, gender

Lab values are sparse — measured every 4–6 hours rather than continuously. The preprocessing handles this with forward-fill for labs and interpolation for vitals.

### Models

**Baseline** — Logistic Regression and Random Forest trained on aggregated features (mean, min, max, last value, trend slope over the 48-hour window).

**LSTM** — A 2-layer bidirectional LSTM trained on the full time series. Architecture:
- Input: `(batch, 48, 16)`
- BiLSTM: 64 hidden units per direction × 2 layers, dropout 0.3
- Classifier head: 128 → 32 → 2
- Loss: cross-entropy with 9:1 class weighting for imbalance

Both pipelines use stratified train/test splits and StandardScaler fitted on training data only.

### API

```bash
# Health check
curl http://localhost:8000/health

# Predict sepsis risk
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "patient_data": {
      "HR":   [75, 78, 82, 89, 95, 98],
      "O2Sat":[98, 97, 96, 94, 92, 91],
      "Temp": [37.0, 37.2, 37.5, 37.9, 38.4, 38.8],
      "SBP":  [120, 118, 115, 108, 98, 90],
      "Lactate": [1.2, 1.5, 1.8, 2.4, 3.2, 4.0]
    }
  }'
```

Endpoints:
- `POST /predict` — single patient prediction
- `POST /predict/batch` — batch predictions
- `GET /model/info` — performance metrics
- `GET /model/features` — feature descriptions
- `GET /docs` — interactive Swagger UI

### Docker

```bash
docker build -t sepsis-api .
docker run -p 8000:8000 sepsis-api

# Or with Compose (API + UI together)
docker-compose up
```

---

## Dataset

The training data is fully synthetic — generated to mimic realistic ICU patient trajectories with:
- Multiple sepsis progression patterns (early-onset, gradual, severe/rapid)
- Age-dependent baseline vitals
- Physiological correlations between features (e.g., falling BP correlating with rising HR)
- Realistic lab sparsity

10% of patients develop sepsis (1,000 positives out of 10,000), which matches typical ICU sepsis prevalence.

For real-world use, this pipeline is compatible with the **PhysioNet Challenge 2019 dataset** (40,000+ patients). See [`docs/real_data.md`](docs/real_data.md) for instructions on getting access.

---

## Tech Stack

- **Deep learning:** PyTorch (LSTM), bidirectional architecture
- **Classical ML:** scikit-learn (Logistic Regression, Random Forest)
- **Data:** pandas, numpy, scipy
- **Visualization:** matplotlib, seaborn, plotly
- **API:** FastAPI + uvicorn + pydantic
- **Web UI:** Streamlit
- **Deployment:** Docker, docker-compose

---

## Limitations

This was built and evaluated on synthetic data. Real ICU data is messier — more irregular sampling, more diverse patient populations, noisier sensors. The numbers here should be taken as a proof of concept rather than clinical validation. The next step would be retraining and evaluating on the full PhysioNet dataset.

The current model also predicts at the patient level ("will this patient develop sepsis?") rather than hour-by-hour ("will sepsis occur in the next 6 hours?"). The latter is more clinically useful and would likely improve the PhysioNet utility score significantly.

---

## Roadmap

- [ ] Retrain on real PhysioNet Challenge 2019 data
- [ ] Hour-by-hour predictions instead of patient-level
- [ ] Attention mechanism / Transformer architecture
- [ ] SHAP values for feature importance and interpretability
- [ ] GitHub Actions CI/CD pipeline
- [ ] Prometheus + Grafana monitoring

---

## References

- PhysioNet/Computing in Cardiology Challenge 2019: [physionet.org/content/challenge-2019](https://physionet.org/content/challenge-2019/)
- Reyna et al., "Early Prediction of Sepsis from Clinical Data," *Critical Care Medicine*, 2020
- Singer et al., "The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3)," *JAMA*, 2016
- Hochreiter & Schmidhuber, "Long Short-Term Memory," *Neural Computation*, 1997
