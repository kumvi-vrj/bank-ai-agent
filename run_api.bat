@echo off
echo Starting Bank AI Agent - FastAPI Backend
echo =========================================
echo API docs available at: http://localhost:8000/docs
echo.
venv\Scripts\python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
