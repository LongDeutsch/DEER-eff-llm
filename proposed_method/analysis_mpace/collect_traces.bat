@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0..\.."

set "PYTHON=%CD%\.venv-vllm\Scripts\python.exe"
set "CUDA_HOME=%CD%\.venv-vllm\cuda13-shim"
set "CUDA_VISIBLE_DEVICES=0"
set "VLLM_HOST_IP=127.0.0.1"
set "SPLIT=test"
set "DATASET_DIR=./data"
set "OUTPUT_PATH=./proposed_method/analysis_mpace/trace_outputs"
set "ENFORCE_EAGER=0"

if not exist "%PYTHON%" (
  echo Missing %PYTHON%
  exit /b 1
)

echo Collecting m_pace step traces for hole 2.
echo Output: %OUTPUT_PATH%
call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k  64  || exit /b 1
call :job DeepSeek-R1-Distill-Qwen-1.5B  math   24  || exit /b 1
call :job Qwen3-0.6B  gsm8k  64  || exit /b 1
call :job Qwen3-0.6B  math   24  || exit /b 1

echo Trace collection finished. Next run:
echo   proposed_method\analysis_mpace\run_offline.bat
exit /b 0

:job
set "MODEL=%~1"
set "DATASET=%~2"
set "BATCH=%~3"
if not exist "%MODEL%\config.json" (
  echo SKIP missing model folder %MODEL%
  exit /b 0
)
echo ============================================================
echo TRACE model=%MODEL% dataset=%DATASET% batch_size=%BATCH%
echo ============================================================
"%PYTHON%" proposed_method/run_method.py --mode m_pace --model_name_or_path ./%MODEL% --dataset_dir %DATASET_DIR% --output_path %OUTPUT_PATH% --dataset %DATASET% --split %SPLIT% --batch_size %BATCH% --enforce_eager %ENFORCE_EAGER% --record_traces 1
if errorlevel 1 (
  echo FAILED %MODEL% %DATASET% m_pace traces
  exit /b 1
)
exit /b 0
