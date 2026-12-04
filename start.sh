#!/usr/bin/env bash
set -e

echo "Starting FastAPI backend on port 8000..."
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 &

echo "Waiting for FastAPI /health to become ready..."
until python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" 2>/dev/null; do
  sleep 2
done

echo "FastAPI ready! Launching Streamlit UI on port 7860..."
exec streamlit run frontend/app.py --server.port=7860 --server.address=0.0.0.0 --server.headless=true