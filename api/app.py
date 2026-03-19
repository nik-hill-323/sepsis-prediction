"""
FastAPI REST API for Sepsis Prediction System

This API provides real-time sepsis risk predictions from ICU patient data.

Endpoints:
- GET  /health           - Health check
- POST /predict          - Single patient prediction
- POST /predict/batch    - Batch predictions
- GET  /model/info       - Model information
- GET  /docs             - Interactive API documentation

Usage:
    python api/app.py

Then visit: http://localhost:8000/docs
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from typing import List, Dict, Optional
import torch
import torch.nn as nn
import numpy as np
import pickle
from pathlib import Path
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# Configuration
# ============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "temporal"

MODEL_VERSION = "1.0.0"
SEQUENCE_LENGTH = 48
NUM_FEATURES = 16

FEATURE_NAMES = [
    'HR', 'O2Sat', 'Temp', 'SBP', 'MAP', 'DBP', 'Resp',
    'Glucose', 'Lactate', 'Creatinine', 'WBC', 'Hct', 'Hgb', 'Platelets',
    'Age', 'Gender'
]

# ============================================================================
# LSTM Model Definition (same as training)
# ============================================================================

class SepsisLSTM(nn.Module):
    """Bidirectional LSTM for sepsis prediction."""

    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.3):
        super(SepsisLSTM, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        # Fully connected layers (same as training)
        lstm_output_size = hidden_size * 2  # bidirectional
        self.fc1 = nn.Linear(lstm_output_size, 32)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(32, 2)  # Binary classification

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_size)
        lstm_out, _ = self.lstm(x)

        # Take output from last timestep
        last_output = lstm_out[:, -1, :]

        # Fully connected layers
        out = self.fc1(last_output)
        out = self.relu(out)
        out = self.dropout(out)
        logits = self.fc2(out)

        return logits


# ============================================================================
# Request/Response Models
# ============================================================================

class PatientData(BaseModel):
    """Patient time series data."""

    HR: List[float] = Field(..., description="Heart rate (bpm)")
    O2Sat: List[float] = Field(..., description="Oxygen saturation (%)")
    Temp: List[float] = Field(..., description="Temperature (C)")
    SBP: List[float] = Field(..., description="Systolic blood pressure (mmHg)")
    MAP: List[float] = Field(..., description="Mean arterial pressure (mmHg)")
    DBP: List[float] = Field(..., description="Diastolic blood pressure (mmHg)")
    Resp: List[float] = Field(..., description="Respiratory rate (breaths/min)")
    Glucose: List[float] = Field(..., description="Glucose (mg/dL)")
    Lactate: List[float] = Field(..., description="Lactate (mmol/L)")
    Creatinine: List[float] = Field(..., description="Creatinine (mg/dL)")
    WBC: List[float] = Field(..., description="White blood cell count (K/uL)")
    Hct: List[float] = Field(..., description="Hematocrit (%)")
    Hgb: List[float] = Field(..., description="Hemoglobin (g/dL)")
    Platelets: List[float] = Field(..., description="Platelets (K/uL)")
    Age: List[float] = Field(..., description="Patient age (years)")
    Gender: List[float] = Field(..., description="Gender (0=F, 1=M)")

    @validator('HR')
    def validate_hr(cls, v):
        if not all(40 <= hr <= 200 for hr in v if not np.isnan(hr)):
            logger.warning("Heart rate out of typical range")
        return v

    @validator('O2Sat')
    def validate_o2sat(cls, v):
        if not all(70 <= o2 <= 100 for o2 in v if not np.isnan(o2)):
            logger.warning("O2 saturation out of typical range")
        return v


class PredictionRequest(BaseModel):
    """Single prediction request."""
    patient_data: PatientData
    patient_id: Optional[str] = None


class BatchPredictionRequest(BaseModel):
    """Batch prediction request."""
    patients: List[PredictionRequest]


class PredictionResponse(BaseModel):
    """Prediction response."""
    patient_id: Optional[str]
    prediction: int = Field(..., description="0=No sepsis, 1=Sepsis")
    probability: float = Field(..., description="Probability of sepsis (0-1)")
    risk_level: str = Field(..., description="low/medium/high")
    confidence: float = Field(..., description="Model confidence (0-1)")
    timestamp: str


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""
    predictions: List[PredictionResponse]
    total_patients: int
    high_risk_count: int


class ModelInfo(BaseModel):
    """Model information."""
    model_type: str
    version: str
    input_shape: List[int]
    performance: Dict[str, float]
    features: List[str]


# ============================================================================
# FastAPI Application
# ============================================================================

app = FastAPI(
    title="Sepsis Prediction API",
    description="Real-time sepsis risk prediction from ICU patient data",
    version=MODEL_VERSION,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware (for web frontends)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# Global State (Models loaded at startup)
# ============================================================================

model = None
scaler = None
model_loaded = False


# ============================================================================
# Startup/Shutdown Events
# ============================================================================

@app.on_event("startup")
async def load_models():
    """Load models at startup."""
    global model, scaler, model_loaded

    try:
        logger.info("Loading LSTM model...")

        # Load LSTM model
        model_path = MODELS_DIR / "lstm_best.pth"
        if not model_path.exists():
            logger.error(f"Model not found at {model_path}")
            raise FileNotFoundError(f"Model not found: {model_path}")

        model = SepsisLSTM(input_size=NUM_FEATURES)
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        model.eval()

        logger.info("Loading scaler...")

        # Load scaler
        scaler_path = DATA_DIR / "scaler.pkl"
        if scaler_path.exists():
            with open(scaler_path, 'rb') as f:
                scaler = pickle.load(f)
        else:
            logger.warning("Scaler not found, predictions may be inaccurate")

        model_loaded = True
        logger.info("✅ Models loaded successfully!")

    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        model_loaded = False


@app.on_event("shutdown")
async def shutdown():
    """Cleanup on shutdown."""
    logger.info("Shutting down API...")


# ============================================================================
# Helper Functions
# ============================================================================

def preprocess_patient_data(patient_data: PatientData) -> np.ndarray:
    """
    Preprocess patient data into model input format.

    Args:
        patient_data: PatientData object

    Returns:
        numpy array of shape (1, SEQUENCE_LENGTH, NUM_FEATURES)
    """
    # Convert to dictionary
    data_dict = patient_data.dict()

    # Get maximum sequence length from input
    max_len = max(len(data_dict[feature]) for feature in FEATURE_NAMES)

    # Create sequence array
    sequence = np.zeros((max_len, NUM_FEATURES))

    for i, feature in enumerate(FEATURE_NAMES):
        values = data_dict[feature]
        # Pad with last value if needed
        if len(values) < max_len:
            values = values + [values[-1]] * (max_len - len(values))
        sequence[:, i] = values[:max_len]

    # Pad or truncate to SEQUENCE_LENGTH
    if len(sequence) < SEQUENCE_LENGTH:
        # Pad at beginning with zeros
        padding = np.zeros((SEQUENCE_LENGTH - len(sequence), NUM_FEATURES))
        sequence = np.vstack([padding, sequence])
    elif len(sequence) > SEQUENCE_LENGTH:
        # Take last SEQUENCE_LENGTH hours
        sequence = sequence[-SEQUENCE_LENGTH:]

    # Normalize if scaler available
    if scaler is not None:
        # Reshape for scaler: (seq_len * n_features,)
        original_shape = sequence.shape
        sequence_flat = sequence.reshape(-1, NUM_FEATURES)
        sequence_normalized = scaler.transform(sequence_flat)
        sequence = sequence_normalized.reshape(original_shape)

    # Add batch dimension: (1, SEQUENCE_LENGTH, NUM_FEATURES)
    return np.expand_dims(sequence, axis=0)


def get_risk_level(probability: float) -> str:
    """Categorize risk level based on probability."""
    if probability < 0.3:
        return "low"
    elif probability < 0.7:
        return "medium"
    else:
        return "high"


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Sepsis Prediction API",
        "version": MODEL_VERSION,
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy" if model_loaded else "unhealthy",
        "model": "lstm",
        "version": MODEL_VERSION,
        "model_loaded": model_loaded,
        "timestamp": datetime.now().isoformat()
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Predict sepsis risk for a single patient.

    Args:
        request: PredictionRequest with patient data

    Returns:
        PredictionResponse with prediction and probability
    """
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Preprocess data
        X = preprocess_patient_data(request.patient_data)

        # Convert to tensor
        X_tensor = torch.FloatTensor(X)

        # Predict
        with torch.no_grad():
            outputs = model(X_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            sepsis_prob = probabilities[0][1].item()
            prediction = int(sepsis_prob >= 0.5)

        # Calculate confidence (distance from 0.5)
        confidence = abs(sepsis_prob - 0.5) * 2

        logger.info(f"Prediction: {prediction}, Probability: {sepsis_prob:.3f}")

        return PredictionResponse(
            patient_id=request.patient_id,
            prediction=prediction,
            probability=sepsis_prob,
            risk_level=get_risk_level(sepsis_prob),
            confidence=confidence,
            timestamp=datetime.now().isoformat()
        )

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """
    Predict sepsis risk for multiple patients.

    Args:
        request: BatchPredictionRequest with list of patients

    Returns:
        BatchPredictionResponse with all predictions
    """
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        predictions = []
        high_risk_count = 0

        for patient_request in request.patients:
            prediction = await predict(patient_request)
            predictions.append(prediction)
            if prediction.risk_level == "high":
                high_risk_count += 1

        return BatchPredictionResponse(
            predictions=predictions,
            total_patients=len(predictions),
            high_risk_count=high_risk_count
        )

    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.get("/model/info", response_model=ModelInfo)
async def model_info():
    """Get model information and performance metrics."""
    return ModelInfo(
        model_type="Bidirectional LSTM",
        version=MODEL_VERSION,
        input_shape=[SEQUENCE_LENGTH, NUM_FEATURES],
        performance={
            "sensitivity": 0.98,
            "specificity": 0.862,
            "roc_auc": 0.9753,
            "utility_score": 0.0878,
            "accuracy": 0.874
        },
        features=FEATURE_NAMES
    )


@app.get("/model/features")
async def feature_info():
    """Get feature information."""
    feature_info = {
        "features": [
            {"name": "HR", "description": "Heart rate (bpm)", "typical_range": "60-100"},
            {"name": "O2Sat", "description": "Oxygen saturation (%)", "typical_range": "95-100"},
            {"name": "Temp", "description": "Temperature (C)", "typical_range": "36-37.5"},
            {"name": "SBP", "description": "Systolic BP (mmHg)", "typical_range": "90-120"},
            {"name": "MAP", "description": "Mean arterial pressure (mmHg)", "typical_range": "70-100"},
            {"name": "DBP", "description": "Diastolic BP (mmHg)", "typical_range": "60-80"},
            {"name": "Resp", "description": "Respiratory rate (breaths/min)", "typical_range": "12-20"},
            {"name": "Glucose", "description": "Glucose (mg/dL)", "typical_range": "70-140"},
            {"name": "Lactate", "description": "Lactate (mmol/L)", "typical_range": "0.5-2.0"},
            {"name": "Creatinine", "description": "Creatinine (mg/dL)", "typical_range": "0.7-1.3"},
            {"name": "WBC", "description": "White blood cell count (K/uL)", "typical_range": "4-11"},
            {"name": "Hct", "description": "Hematocrit (%)", "typical_range": "36-48"},
            {"name": "Hgb", "description": "Hemoglobin (g/dL)", "typical_range": "12-16"},
            {"name": "Platelets", "description": "Platelets (K/uL)", "typical_range": "150-400"},
            {"name": "Age", "description": "Patient age (years)", "typical_range": "0-120"},
            {"name": "Gender", "description": "Gender", "typical_range": "0=Female, 1=Male"}
        ],
        "sequence_length": SEQUENCE_LENGTH,
        "total_features": NUM_FEATURES
    }
    return feature_info


# ============================================================================
# Main (for local development)
# ============================================================================

if __name__ == "__main__":
    import uvicorn

    print("=" * 70)
    print("🏥 SEPSIS PREDICTION API")
    print("=" * 70)
    print()
    print("Starting server...")
    print()
    print("📍 API URL:       http://localhost:8000")
    print("📚 Documentation: http://localhost:8000/docs")
    print("🔍 Health Check:  http://localhost:8000/health")
    print()
    print("=" * 70)
    print()

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # Auto-reload on code changes
        log_level="info"
    )
