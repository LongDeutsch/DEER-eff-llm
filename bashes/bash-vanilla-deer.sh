

PY="../.venv-vllm/Scripts/python.exe"; [ -x "$PY" ] || PY="../.venv-vllm/bin/python"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
 "$PY" ../vanilla_deer.py \
 --model_name_or_path ./DeepSeek-R1-Distill-Qwen-14B \
 --threshold 0.95 \
 --max_len 16384 \
 --dataset math \
