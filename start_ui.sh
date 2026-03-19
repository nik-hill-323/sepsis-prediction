#!/bin/bash
# Startup script for Sepsis Prediction UI

echo "=========================================="
echo "🏥 SEPSIS PREDICTION WEB UI"
echo "=========================================="
echo ""
echo "Starting web interface..."
echo ""

# Set Streamlit config
export STREAMLIT_EMAIL=""

# Kill any existing Streamlit processes on port 8501
lsof -ti:8501 | xargs kill -9 2>/dev/null

cd ~/sepsis-prediction

# Start Streamlit
streamlit run app_ui.py \
    --server.port 8501 \
    --server.headless true \
    --browser.gatherUsageStats false \
    --theme.base "light" \
    --theme.primaryColor "#1f77b4"

echo ""
echo "=========================================="
echo "✅ UI Started!"
echo "📍 URL: http://localhost:8501"
echo "=========================================="
