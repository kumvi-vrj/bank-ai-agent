@echo off
echo Starting Bank AI Agent - Streamlit UI
echo ======================================
echo Make sure FastAPI is running first (run_api.bat)
echo UI available at: http://localhost:8501
echo.
venv\Scripts\streamlit run src/ui/app.py
