# Web UI Guide

The Streamlit dashboard is the easiest way to interact with the prediction system. It connects to the FastAPI backend and provides a visual interface for running predictions and exploring model behavior.

## Starting the Dashboard

Open two terminals:

```bash
# Terminal 1 — API backend
python api/app.py

# Terminal 2 — Streamlit UI
streamlit run app_ui.py
```

Open [http://localhost:8501](http://localhost:8501). The sidebar shows the API connection status.

## Tabs

### Single Prediction

Enter patient data as comma-separated hourly measurements. Each value represents one hour of observation:

```
Heart Rate:    75, 78, 82, 85, 88, 92, 95, 98
O2 Saturation: 98, 97, 96, 95, 94, 93, 92, 91
Temperature:   37.0, 37.2, 37.5, 37.8, 38.0, 38.2, 38.5, 38.8
```

You can provide anywhere from 4 to 48 data points. More points generally improve accuracy. After clicking Predict, you'll see:

- Risk level (LOW / MEDIUM / HIGH) with probability
- Confidence score
- Vital signs and lab values timeline charts
- Clinical recommendations

**Risk thresholds:**
- LOW (0–30%): routine monitoring
- MEDIUM (30–70%): increase monitoring frequency, notify physician
- HIGH (70–100%): immediate clinical evaluation

### Demo

Pre-built scenarios you can run without entering data:

- **Normal patient** — stable vitals, low risk (~10% probability)
- **High-risk patient** — deteriorating vitals, high risk (~85% probability)
- **Real-time simulation** — watches a patient's status evolve hour by hour

### Model Info

Performance metrics, feature descriptions, and training dataset details.

## Accessing from Another Device

Find your machine's local IP (`ifconfig | grep "inet "`) and access the UI at `http://YOUR_IP:8501` from any device on the same network. Don't expose this to the public internet without adding authentication and HTTPS first.

## Troubleshooting

**"API Offline" in sidebar** — the API isn't running. Start it with `python api/app.py` and wait for the "Models loaded" message.

**"Model not loaded" error** — model files are missing. Retrain with:
```bash
python scripts/preprocess_temporal.py
python scripts/train_lstm.py
```

**Port already in use** — kill the existing process:
```bash
lsof -ti:8501 | xargs kill -9
lsof -ti:8000 | xargs kill -9
```

**Blank page** — try a hard refresh (Cmd+Shift+R / Ctrl+Shift+R).
