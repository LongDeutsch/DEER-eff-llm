@echo off
setlocal
cd /d "%~dp0..\.."
set "PYTHON=%CD%\.venv-vllm\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo Missing %PYTHON%
  exit /b 1
)
"%PYTHON%" proposed_method\analysis_mpace\analyze_holes.py
if errorlevel 1 exit /b 1
echo Wrote proposed_method\analysis_mpace\outputs\hole_report.txt
exit /b 0
