@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."

set "PYTHON=%CD%\.venv-vllm\Scripts\python.exe"
set "CUDA_HOME=%CD%\.venv-vllm\cuda13-shim"
set "CUDA_VISIBLE_DEVICES=0"
set "VLLM_HOST_IP=127.0.0.1"
set "PYTHONUTF8=1"
set "ENFORCE_EAGER=0"

if not exist "%PYTHON%" (
  echo Missing %PYTHON%
  exit /b 1
)

echo Probe trial answers on existing M2 thinking. Does not regenerate M2/M3/M5.
call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k  64  || exit /b 1
call :job DeepSeek-R1-Distill-Qwen-1.5B  math   24  || exit /b 1
call :job Qwen3-0.6B                     gsm8k  64  || exit /b 1
call :job Qwen3-0.6B                     math   24  || exit /b 1

echo M2 probe finished. Open proposed_method\analysis_progress\progress_vs_flip.ipynb
exit /b 0

:job
set "MODEL=%~1"
set "DATASET=%~2"
set "BATCH=%~3"
if not exist "%MODEL%\config.json" (
  echo SKIP missing model folder %MODEL%
  exit /b 0
)
if not exist "proposed_method\outputs\%MODEL%\%DATASET%\m2" (
  echo SKIP no m2 run for %MODEL% %DATASET%
  exit /b 0
)
echo ============================================================
echo M2 PROBE model=%MODEL% dataset=%DATASET% batch_size=%BATCH%
echo ============================================================
"%PYTHON%" proposed_method/analysis_progress/probe_m2_trials.py --model_name_or_path ./%MODEL% --dataset %DATASET% --batch_size %BATCH% --enforce_eager %ENFORCE_EAGER%
if errorlevel 1 (
  echo FAILED %MODEL% %DATASET% m2 probe
  exit /b 1
)
exit /b 0
