# Deployment Guide

## Local (Development)

```bash
python api/app.py
```

The API runs on port 8000. Interactive docs at http://localhost:8000/docs.

---

## Docker

```bash
# Build and run
docker build -t sepsis-api .
docker run -p 8000:8000 sepsis-api

# Or with Compose (API + UI together)
docker-compose up
```

Push to Docker Hub:
```bash
docker tag sepsis-api your-username/sepsis-api:v1
docker push your-username/sepsis-api:v1
```

---

## Google Cloud Run (Recommended for Cloud)

Easiest cloud option — auto-scales to zero, free tier covers 2M requests/month.

```bash
gcloud auth login
gcloud config set project YOUR-PROJECT-ID

gcloud run deploy sepsis-api \
  --source . \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated
```

---

## AWS Lambda (Serverless)

Good for low-traffic use cases. Nearly free at typical usage volumes.

```bash
pip install aws-sam-cli
aws configure

cd api/
sam build
sam deploy --guided
```

SAM will output your API Gateway URL after deployment.

---

## AWS EC2 (Traditional Server)

Better for sustained traffic. The `t2.micro` is free tier eligible.

```bash
# After launching and SSH-ing into your instance:
pip3 install fastapi uvicorn torch scikit-learn pandas numpy
git clone https://github.com/your-username/sepsis-prediction
cd sepsis-prediction
nohup python3 api/app.py &
```

Open port 8000 in the EC2 security group.

---

## Heroku

```bash
heroku create sepsis-prediction-api
git push heroku main
heroku open
```

---

## API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check + model status |
| `/predict` | POST | Single patient prediction |
| `/predict/batch` | POST | Batch predictions |
| `/model/info` | GET | Performance metrics |
| `/model/features` | GET | Feature descriptions |
| `/docs` | GET | Swagger UI |

### Example prediction request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "patient_data": {
      "HR": [75, 78, 82, 85],
      "O2Sat": [98, 97, 96, 95],
      "Temp": [37.0, 37.2, 37.5, 37.8],
      "SBP": [120, 118, 115, 110],
      "MAP": [80, 78, 76, 73],
      "DBP": [70, 68, 66, 64],
      "Resp": [14, 15, 16, 18],
      "Glucose": [110, 115, 120, 125],
      "Lactate": [1.2, 1.5, 1.8, 2.1],
      "Creatinine": [1.0, 1.1, 1.2, 1.3],
      "WBC": [7.5, 8.0, 9.0, 10.5],
      "Hct": [40, 39, 38, 37],
      "Hgb": [13, 12.8, 12.5, 12.2],
      "Platelets": [250, 240, 230, 220],
      "Age": [65],
      "Gender": [1]
    }
  }'
```

Response:
```json
{
  "prediction": 1,
  "probability": 0.853,
  "risk_level": "HIGH",
  "confidence": 0.706
}
```
