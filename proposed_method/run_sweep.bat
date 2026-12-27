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
rem  Y nghia cac o trong moi dong call :job
rem    o 1  ten thu muc model trong DEER/   vi du DeepSeek-R1-Distill-Qwen-1.5B
rem    o 2  ten tap du lieu trong data/     vi du gsm8k  math
rem    o 3  mode                            m0 m0_af fixed_token_af = baseline
rem                                         m1 m2 m2_leaky_accum m3 m4 m3_osc_action m_pace m_pace_opt ... = method
rem                                         Dynasor_mild Dynasor_low Dynasor_mid Dynasor_high Dynasor_crazy
rem                                         AnswerConv BoostThink LearnToStop = reasoning_earlystop (can co run m0)
rem    o 4  batch_size                      so cau dua vao GPU cung luc
rem    o 5  (tuy chon) m3_osc_nudge_str     chi dung cho m3_osc_action; co {a} {b}
rem                    limit                chi dung cho AnswerConv/BoostThink/LearnToStop: chay N cau dau
rem
rem  LearnToStop train LSTM tren N_TRAIN cau tap train cua reasoning_earlystop.
rem  math_train trung 400/500 cau test nen LearnToStop math chi cham 100 cau con lai.
rem
rem  Them job: copy 1 dong call :job, doi cac o. Xoa job: them rem o dau dong.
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
set "PYTHONUTF8=1"
set "DYNASOR=%CD%\..\Dynasor\run_on_deer.py"
set "DYNASOR_TEMPERATURE=0.0"
set "DYNASOR_TOP_P=1.0"
set "DYNASOR_MAX_TOKENS=16000"
rem Dynasor/run_sweep.bat dung eager; DEER method van theo ENFORCE_EAGER o tren.
set "DYNASOR_ENFORCE_EAGER=1"
set "EARLYSTOP=%CD%\..\reasoning_earlystop\src\run_on_deer.py"
set "N_TRAIN=1000"
rem {a}=trial hien tai, {b}=trial truoc. Khong ep chon mot trong hai vi cap nay thuong khong chua gold.
set "M3_OSC_NUDGE=Recompute the answer from the problem and continue. Thinking differently for this problem"
set "MAX_TOKEN_AF=4000"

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
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k   m2_leaky_accum  64  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  math    m2_leaky_accum  24  || exit /b 1
@REM call :job Qwen3-0.6B  gsm8k   m2_leaky_accum  64  || exit /b 1
@REM call :job Qwen3-0.6B  math    m2_leaky_accum  24  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k   m3  64  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  math    m3  24  || exit /b 1
@REM call :job Qwen3-0.6B  gsm8k   m3  64  || exit /b 1
@REM call :job Qwen3-0.6B  math    m3  24  || exit /b 1
@REM call :job Qwen3-0.6B  gsm8k  M_Deer     64  || exit /b 1
@REM call :job Qwen3-0.6B  math  M_Deer  32  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k  M_Deer  64  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  math  M_Deer  32  || exit /b 1
@REM call :job Qwen3-0.6B  gsm8k  M_Deer_af  48  || exit /b 1
@REM call :job Qwen3-0.6B  math  M_Deer_af  24  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k  M_Deer_af  48  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  math  m5  32  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k  m5  64  || exit /b 1
@REM call :job Qwen3-0.6B  math  m5  32  || exit /b 1
@REM call :job Qwen3-0.6B  gsm8k  m5  64  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k  m3_osc_action  64  "%M3_OSC_NUDGE%"  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  math   m3_osc_action  24  "%M3_OSC_NUDGE%"  || exit /b 1
@REM call :job Qwen3-0.6B  gsm8k  m3_osc_action  64  "%M3_OSC_NUDGE%"  || exit /b 1
@REM call :job Qwen3-0.6B  math   m3_osc_action  24  "%M3_OSC_NUDGE%"  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k  m_pace  64  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  math   m_pace  24  || exit /b 1
@REM call :job Qwen3-0.6B  gsm8k  m_pace  64  || exit /b 1
@REM call :job Qwen3-0.6B  math   m_pace  20  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k  m_pace_opt  64  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  math   m_pace_opt  24  || exit /b 1
@REM call :job Qwen3-0.6B  gsm8k  m_pace_opt  64  || exit /b 1
@REM call :job Qwen3-0.6B  math   m_pace_opt  20  || exit /b 1

@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k  Dynasor_mild  64  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  math   Dynasor_mild  25  || exit /b 1
@REM call :job Qwen3-0.6B                     gsm8k  Dynasor_mild  64  || exit /b 1
@REM call :job Qwen3-0.6B                     math   Dynasor_mild  25  || exit /b 1

@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k  AnswerConv  64  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  math   AnswerConv  25  || exit /b 1
@REM call :job Qwen3-0.6B                     gsm8k  AnswerConv  64  || exit /b 1
@REM call :job Qwen3-0.6B                     math   AnswerConv  25  || exit /b 1

@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k  Dynasor_high 64  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  math   Dynasor_high 25  || exit /b 1
@REM call :job Qwen3-0.6B                     gsm8k  Dynasor_high 64  || exit /b 1
@REM call :job Qwen3-0.6B                     math   Dynasor_high 25  || exit /b 1

@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k  LearnToStop  32  || exit /b 1
@REM call :job DeepSeek-R1-Distill-Qwen-1.5B  math   LearnToStop  24  || exit /b 1
@REM call :job Qwen3-0.6B                     gsm8k  LearnToStop  32  || exit /b 1
@REM call :job Qwen3-0.6B                     math   LearnToStop  20  || exit /b 1

call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k  m0_af           48  || exit /b 1
call :job DeepSeek-R1-Distill-Qwen-1.5B  math   m0_af           20  || exit /b 1
call :job Qwen3-0.6B                     gsm8k  m0_af           48  || exit /b 1
call :job Qwen3-0.6B                     math   m0_af           20 || exit /b 1
call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k  fixed_token_af  64  || exit /b 1
call :job DeepSeek-R1-Distill-Qwen-1.5B  math   fixed_token_af  32  || exit /b 1
call :job Qwen3-0.6B                     gsm8k  fixed_token_af  64  || exit /b 1
call :job Qwen3-0.6B                     math   fixed_token_af  32  || exit /b 1

@REM rem Probe trial tren thinking M2 da luu. Khong generate lai M2/M3/M5.
@REM call "%~dp0analysis_progress\run_probe_m2.bat" || exit /b 1


rem Mau them job (bo rem khi can):
rem call :job Qwen3-0.6B  gsm8k  m0         32  || exit /b 1
rem call :job Qwen3-0.6B  math   m1         32  || exit /b 1
rem call :job Qwen3-1.7B  gsm8k  m0_af      16  || exit /b 1
rem call :job Qwen3-0.6B  gsm8k  fixed_token_af  32  || exit /b 1
rem call :job Qwen3-0.6B  gsm8k  M_Deer     64  || exit /b 1
rem call :job Qwen3-0.6B  gsm8k  M_Deer_af  64  || exit /b 1
rem call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k  M_Deer     48  || exit /b 1
rem call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k  M_Deer_af  48  || exit /b 1
rem call :job Qwen3-0.6B  gsm8k  m3_osc_action  64  "%M3_OSC_NUDGE%"  || exit /b 1
rem call :job Qwen3-0.6B  math   m3_osc_action  32  "%M3_OSC_NUDGE%"  || exit /b 1
rem call :job DeepSeek-R1-Distill-Qwen-1.5B  gsm8k  Dynasor_mild  8  || exit /b 1
rem call :job DeepSeek-R1-Distill-Qwen-1.5B  math   Dynasor_low   8  || exit /b 1
rem call :job Qwen3-0.6B                     gsm8k  Dynasor_high  8  || exit /b 1
rem call :job Qwen3-0.6B                     math   Dynasor_crazy 8  || exit /b 1

echo All jobs finished.
exit /b 0

rem ---------- khong sua duoi dong nay ----------
:job
set "MODEL=%~1"
set "DATASET=%~2"
set "MODE=%~3"
set "BATCH=%~4"
set "NUDGE=%~5"

set "IS_DYNASOR=0"
if /I "%MODE:~0,8%"=="Dynasor_" set "IS_DYNASOR=1"

set "IS_EARLYSTOP=0"
if /I "%MODE%"=="AnswerConv" set "IS_EARLYSTOP=1"
if /I "%MODE%"=="BoostThink" set "IS_EARLYSTOP=1"
if /I "%MODE%"=="LearnToStop" set "IS_EARLYSTOP=1"
set "EXTRA="
if "%IS_EARLYSTOP%"=="1" if not "%NUDGE%"=="" set "EXTRA=--limit %NUDGE%"

if /I "%MODE%"=="m0" (
  set "SCRIPT=proposed_method/run_baseline.py"
) else if /I "%MODE%"=="m0_af" (
  set "SCRIPT=proposed_method/run_baseline.py"
) else if /I "%MODE%"=="fixed_token_af" (
  set "SCRIPT=proposed_method/run_baseline.py"
) else if /I "%MODE%"=="M_Deer" (
  set "SCRIPT=proposed_method/run_deer.py"
) else if /I "%MODE%"=="M_Deer_af" (
  set "SCRIPT=proposed_method/run_deer.py"
) else if "%IS_DYNASOR%"=="1" (
  set "SCRIPT=%DYNASOR%"
) else if "%IS_EARLYSTOP%"=="1" (
  set "SCRIPT=%EARLYSTOP%"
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
if "%IS_DYNASOR%"=="1" if not exist "%DYNASOR%" (
  echo Missing %DYNASOR%
  exit /b 1
)
if "%IS_EARLYSTOP%"=="1" if not exist "%EARLYSTOP%" (
  echo Missing %EARLYSTOP%
  exit /b 1
)
if "%IS_EARLYSTOP%"=="1" if not exist "proposed_method\outputs\%MODEL%\%DATASET%\m0" (
  echo SKIP no m0 run for %MODEL% %DATASET%
  exit /b 0
)

echo ============================================================
echo model=%MODEL%  dataset=%DATASET%  mode=%MODE%  batch_size=%BATCH%
if /I "%MODE%"=="m3_osc_action" if not "%NUDGE%"=="" echo m3_osc_nudge_str=%NUDGE%
echo ============================================================
rem One top-level if/else so non-m3_osc_action modes always invoke Python.
if "%IS_EARLYSTOP%"=="1" (
  "%PYTHON%" "!SCRIPT!" --mode %MODE% --model %MODEL% --dataset %DATASET% --batch_size %BATCH% --enforce_eager %ENFORCE_EAGER% --n_train %N_TRAIN% !EXTRA!
) else if "%IS_DYNASOR%"=="1" (
  "%PYTHON%" "!SCRIPT!" --mode %MODE% --model %MODEL% --dataset %DATASET% --split %SPLIT% --batch_size %BATCH% --enforce_eager %DYNASOR_ENFORCE_EAGER% --temperature %DYNASOR_TEMPERATURE% --top_p %DYNASOR_TOP_P% --max_generated_tokens %DYNASOR_MAX_TOKENS%
) else if /I "%MODE%"=="m3_osc_action" (
  if not "%NUDGE%"=="" (
    "%PYTHON%" !SCRIPT! --mode %MODE% --model_name_or_path ./%MODEL% --dataset_dir %DATASET_DIR% --output_path %OUTPUT_PATH% --dataset %DATASET% --split %SPLIT% --batch_size %BATCH% --enforce_eager %ENFORCE_EAGER% --m3_osc_nudge_str "!NUDGE!"
  ) else (
    "%PYTHON%" !SCRIPT! --mode %MODE% --model_name_or_path ./%MODEL% --dataset_dir %DATASET_DIR% --output_path %OUTPUT_PATH% --dataset %DATASET% --split %SPLIT% --batch_size %BATCH% --enforce_eager %ENFORCE_EAGER%
  )
) else if /I "%MODE%"=="fixed_token_af" (
  "%PYTHON%" !SCRIPT! --mode %MODE% --model_name_or_path ./%MODEL% --dataset_dir %DATASET_DIR% --output_path %OUTPUT_PATH% --dataset %DATASET% --split %SPLIT% --batch_size %BATCH% --enforce_eager %ENFORCE_EAGER% --max_token_af %MAX_TOKEN_AF%
) else (
  "%PYTHON%" !SCRIPT! --mode %MODE% --model_name_or_path ./%MODEL% --dataset_dir %DATASET_DIR% --output_path %OUTPUT_PATH% --dataset %DATASET% --split %SPLIT% --batch_size %BATCH% --enforce_eager %ENFORCE_EAGER%
)
if errorlevel 1 (
  echo FAILED %MODEL% %DATASET% %MODE%
  exit /b 1
)
exit /b 0
