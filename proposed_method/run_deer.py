"""Thin wrapper to run original DEER scripts and save outputs under proposed_method/outputs/<model>/<dataset>/<mode>/<run_id>/."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    p = argparse.ArgumentParser(description="Run original DEER (M_Deer / M_Deer_af) with proposed_method output layout.")
    p.add_argument("--mode", type=str, required=True, choices=("M_Deer", "M_Deer_af"))
    p.add_argument("--model_name_or_path", type=str, required=True)
    p.add_argument("--dataset_dir", type=str, default="./data")
    p.add_argument("--dataset", type=str, default="gsm8k")
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--output_path", type=str, default="./proposed_method/outputs")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_generated_tokens", "--max-len", type=int, default=16000, dest="max_len")
    p.add_argument("--max-model-len", type=int, default=24000, dest="model_context_len")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--think_ratio", type=float, default=0.9)
    p.add_argument("--max_judge_steps", type=int, default=10)
    p.add_argument("--threshold", type=float, default=0.95)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    # Default 1 matches original DEER scripts (enforce_eager=True). Pass 0 to enable CUDA Graphs.
    p.add_argument("--enforce_eager", type=int, default=1)
    return p.parse_args()


def pick_script(model_path: str, mode: str) -> tuple[Path, int]:
    model_name = os.path.basename(os.path.normpath(model_path)).lower()
    is_qwen3 = "qwen3" in model_name
    if mode == "M_Deer":
        script = "vllm-deer-qwen3.py" if is_qwen3 else "vllm-deer.py"
        return ROOT / script, 0
    script = "vllm-deer-qwen3-stage1.py" if is_qwen3 else "vllm-deer-stage1.py"
    return ROOT / script, 1


def main():
    args = parse_args()
    if str(args.split).lower() != "test":
        raise SystemExit(f"Original DEER scripts only read test.jsonl (got --split {args.split})")

    script_path, af_flag = pick_script(args.model_name_or_path, args.mode)
    if not script_path.exists():
        raise SystemExit(f"Missing DEER script: {script_path}")

    cmd = [
        sys.executable,
        str(script_path),
        "--model_name_or_path", args.model_name_or_path,
        "--dataset_dir", args.dataset_dir,
        "--dataset", args.dataset,
        "--output_path", args.output_path,
        "--batch_size", str(args.batch_size),
        "--max_generated_tokens", str(args.max_len),
        "--max-model-len", str(args.model_context_len),
        "--temperature", str(args.temperature),
        "--top_p", str(args.top_p),
        "--think_ratio", str(args.think_ratio),
        "--max_judge_steps", str(args.max_judge_steps),
        "--threshold", str(args.threshold),
        "--dtype", args.dtype,
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--af", str(af_flag),
        "--enforce_eager", str(args.enforce_eager),
    ]

    env = os.environ.copy()
    env["DEER_RUN_MODE"] = args.mode
    print(
        f"[run_deer] mode={args.mode} -> {script_path.name} "
        f"(af={af_flag}, enforce_eager={args.enforce_eager})"
    )
    res = subprocess.run(cmd, cwd=str(ROOT), env=env)
    raise SystemExit(res.returncode)


if __name__ == "__main__":
    main()
