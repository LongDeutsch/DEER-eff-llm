@echo off
setlocal EnableDelayedExpansion

rem ============================================================
rem  Chay tuan tu cac job vLLM (proposed_method).
rem
rem  Cach dung:
rem    1. Mo file nay, sua DANH SACH JOB o cuoi (cac dong call :job).
rem    2. Double-click file, hoac trong DEER/ go: proposed_method\run_sweep.bat
rem    3. Job chay het moi toi job tiep. Job loi thi dung ca file.
rem
rem  Y nghia 4 o trong moi dong call :job
rem    o 1  ten thu muc model trong DEER/   vi du DeepSeek-R1-Distill-Qwen-1.5B
rem    o 2  ten tap du lieu trong data/     vi du gsm8k  math
rem    o 3  mode                            m0 m0_af = baseline
rem                                         m1 m2 m3 m4 ... = method
rem    o 4  batch_size                      so cau dua vao GPU cung luc
rem
rem  Them job: copy 1 dong call :job, doi 4 o. Xoa job: them rem o dau dong.
rem  Ten model phai dung thu muc tren dia (1.5B, khong phai Qwen-1).
rem
rem  ENFORCE_EAGER (truyen xuong m0/m1/.../M_Deer/M_Deer_af):
rem    0 = bat CUDA Graphs (nhanh hon); 1 = eager (default goc DEER, on dinh hon).
rem    Neu khong set, Python default = 1.
rem ============================================================

cd /d "%~dp0.."

set "PYTHON=%CD%\.venv-vllm\Scripts\python.exe"
set "CUDA_HOME=%CD%\.venv-vllm\cuda13-shim"
set "CUDA_VISIBLE_DEVICES=0"
set "VLLM_HOST_IP=127.0.0.1"
set "SPLIT=test"
set "DATASET_DIR=./data"
set "OUTPUT_PATH=./proposed_method/outputs"
set "ENFORCE_EAGER=0"

if not exist "%PYTHON%" (
  echo Missing %PYTHON%
  exit /b 1
)

rem ---------- DANH SACH JOB (sua o day) ----------
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  math    m0  8  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k   m1  32  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  math    m1  32  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k   m2  32  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  math    m2  32  || exit /b 1
@REM call :job Qwen3-0.6B  gsm8k   m2  32  || exit /b 1
@REM call :job Qwen3-0.6B  math    m2  32  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k   m3  64  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  math    m3  32  || exit /b 1
@REM call :job Qwen3-0.6B  gsm8k   m3  64  || exit /b 1
@REM call :job Qwen3-0.6B  math    m3  32  || exit /b 1
@REM call :job Qwen3-0.6B  gsm8k  M_Deer     64  || exit /b 1
@REM call :job Qwen3-0.6B  math  M_Deer  32  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k  M_Deer  64  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  math  M_Deer  32  || exit /b 1
@REM call :job Qwen3-0.6B  gsm8k  M_Deer_af  48  || exit /b 1
@REM call :job Qwen3-0.6B  math  M_Deer_af  24  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k  M_Deer_af  48  || exit /b 1
call :job DeepSeek-R1-Distill-Qwen-1.5B  math  m5  32  || exit /b 1
call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k  m5  64  || exit /b 1
call :job Qwen3-0.6B  math  m5  32  || exit /b 1
call :job Qwen3-0.6B  gsm8k  m5  64  || exit /b 1


rem Mau them job (bo rem khi can):
rem call :job Qwen3-0.6B  gsm8k  m0         32  || exit /b 1
rem call :job Qwen3-0.6B  math   m1         32  || exit /b 1
rem call :job Qwen3-1.7B  gsm8k  m0_af      16  || exit /b 1
rem call :job Qwen3-0.6B  gsm8k  M_Deer     64  || exit /b 1
rem call :job Qwen3-0.6B  gsm8k  M_Deer_af  64  || exit /b 1
rem call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k  M_Deer     48  || exit /b 1
rem call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k  M_Deer_af  48  || exit /b 1

echo All jobs finished.
exit /b 0

rem ---------- khong sua duoi dong nay ----------
:job
set "MODEL=%~1"
set "DATASET=%~2"
set "MODE=%~3"
set "BATCH=%~4"

if /I "%MODE%"=="m0" (
  set "SCRIPT=proposed_method/run_baseline.py"
) else if /I "%MODE%"=="m0_af" (
  set "SCRIPT=proposed_method/run_baseline.py"
) else if /I "%MODE%"=="M_Deer" (
  set "SCRIPT=proposed_method/run_deer.py"
) else if /I "%MODE%"=="M_Deer_af" (
  set "SCRIPT=proposed_method/run_deer.py"
) else (
  set "SCRIPT=proposed_method/run_method.py"
)

if not exist "%MODEL%\config.json" (
  echo SKIP missing model folder %MODEL%
  exit /b 0
)
if not exist "%DATASET_DIR%\%DATASET%\%SPLIT%.jsonl" (
  echo SKIP missing %DATASET_DIR%\%DATASET%\%SPLIT%.jsonl
  exit /b 0
)

echo ============================================================
echo model=%MODEL%  dataset=%DATASET%  mode=%MODE%  batch_size=%BATCH%
echo ============================================================
"%PYTHON%" !SCRIPT! --mode %MODE% --model_name_or_path ./%MODEL% --dataset_dir %DATASET_DIR% --output_path %OUTPUT_PATH% --dataset %DATASET% --split %SPLIT% --batch_size %BATCH% --enforce_eager %ENFORCE_EAGER%
if errorlevel 1 (
  echo FAILED %MODEL% %DATASET% %MODE%
  exit /b 1
)
exit /b 0
