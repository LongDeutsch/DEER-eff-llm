
PY="../.venv-vllm/Scripts/python.exe"; [ -x "$PY" ] || PY="../.venv-vllm/bin/python"
"$PY" ../check.py \
    --model_name_or_path "./DeepSeek-R1-Distill-Qwen-14B" \
    --data_name "math" \
    --generation_path "./outputs/DeepSeek-R1-Distill-Qwen-14B/math/greedy_p0.95_ratio0.9_len16385_temperature0.0_run_time1_no_thinking0_rep0_points1.jsonl" \
