@echo off
cd /d "%~dp0"
python -m streamlit run pf-fleet/demo/app_presentation.py
pause
