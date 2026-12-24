@echo off
cd /d "%~dp0"
echo Starting PYRA - Predictive Yield & Risk Assessment for Heat (http://127.0.0.1:8771/)...
python scripts\05_serve.py --port 8771
pause
