@echo off
title Predictive Lab & Clinical Operations Analytics Engine
cd /d "%~dp0"
echo Starting Predictive Lab & Cold-Chain Analytics Dashboard...
echo Your default browser will open http://localhost:8501 automatically!
".venv\Scripts\streamlit.exe" run app/dashboard.py --server.port 8501
pause
