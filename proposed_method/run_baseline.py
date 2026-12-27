"""Vanilla SLM baseline (m0), Answer-Forcing control (m0_af), and fixed-token AF.

Matches DEER/eda/check_token_gen/watch_gen.py generation settings, batched.
fixed_token_af caps generation at max_token_af, then Answer-Forces a final answer.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers import AutoTokenizer
from tqdm import tqdm
from vllm import LLM, SamplingParams

from utils.exit_guards import (
    close_open_think,
    close_unbalanced_boxed_tail,
    compute_af_budget,
    has_complete_boxed,
)
from proposed_method.run_io import (
    BASELINE_MODES,
    Checkpoint,
    SYSTEM_PROMPT,
    apply_conformal_file,
    build_metadata,
    load_questions,
    open_run,
)


def parse_args():
    p = argparse.ArgumentParser(description="Vanilla / AF-control baseline.")
    p.add_argument("--mode", type=str, default="m0", choices=BASELINE_MODES)
    p.add_argument("--model_name_or_path", type=str, default="./Qwen3-1.7B")
    p.add_argument("--dataset_dir", type=str, default="./data")
    p.add_argument("--dataset", type=str, default="gsm8k")
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--num_samples", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--max-model-len", type=int, default=None, dest="model_context_len")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--enable_prefix_caching", type=int, default=1)
    p.add_argument("--enforce_eager", type=int, default=1)
    p.add_argument("--max_generated_tokens", "--max-len", type=int, default=16000, dest="max_len")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--output_path", type=str, default="./proposed_method/outputs")
    p.add_argument("--af", type=int, default=None, help="Override AF; default on for m0_af and fixed_token_af")
    p.add_argument("--af_reserve_tokens", type=int, default=64)
    p.add_argument("--af_max_tokens", type=int, default=32)
    p.add_argument(
        "--max_token_af",
        type=int,
        default=1024,
        help="fixed_token_af: cap generation tokens, then Answer-Force if the cap is hit",
    )
    p.add_argument("--think_ratio", type=float, default=1.0)
    p.add_argument("--max_judge_steps", type=int, default=0)
    p.add_argument("--block_tokens", type=int, default=0)
    p.add_argument("--prob_check_max_tokens", type=int, default=0)
    p.add_argument("--conformal_config", type=str, default="")
    p.add_argument("--lambda_plus", type=float, default=None)
    p.add_argument("--lambda_low", type=float, default=None)
    p.add_argument("--w_ref", type=float, default=None)
    p.add_argument("--beta", type=float, default=None)
    p.add_argument("--record_traces", type=int, default=0)
    return p.parse_args()


def n_tokens(tokenizer, text):
    if not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))


def should_force_answer(mode, text, finish_reason, af_enabled):
    """Whether this row should run Answer Forcing after the first generation pass."""
    if af_enabled != 1:
        return False
    if mode == "fixed_token_af" and finish_reason == "length":
        return True
    return not has_complete_boxed(text)


def main():
    args = parse_args()
    if args.af is None:
        args.af = 1 if args.mode in ("m0_af", "fixed_token_af") else 0
    if args.mode == "fixed_token_af" and args.max_token_af <= 0:
        raise SystemExit("--max_token_af must be > 0")
    if args.model_context_len is None:
        args.model_context_len = args.max_len + 2048
    apply_conformal_file(args)
    gen_max_tokens = args.max_len
    if args.mode == "fixed_token_af":
        gen_max_tokens = min(args.max_len, args.max_token_af)

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    questions, dataset_path = load_questions(args.dataset_dir, args.dataset, args.split)
    if not questions:
        raise SystemExit(f"No questions in {dataset_path}")
    args.dataset_path = dataset_path
    if args.num_samples > 0 and args.num_samples < len(questions):
        questions = random.Random(args.seed).sample(questions, args.num_samples)

    meta = build_metadata(args, "run_baseline.py")
    run_dir, output_file, done = open_run(args.output_path, meta)
    checkpoint = Checkpoint(output_file, args.batch_size, done)

    llm = LLM(
        model=args.model_name_or_path,
        dtype=args.dtype,
        max_model_len=args.model_context_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
        enable_prefix_caching=bool(args.enable_prefix_caching),
        enforce_eager=bool(args.enforce_eager),
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    af_suffix = "\n\n**Final Answer:**\n\\boxed{"
    af_suffix_tokens = n_tokens(tokenizer, af_suffix)
    pending = [i for i in range(len(questions)) if i not in checkpoint.done]
    start = time.time()
    pbar = tqdm(total=len(questions), initial=len(checkpoint.done), desc="baseline")

    for start_i in range(0, len(pending), args.batch_size):
        batch_idx = pending[start_i : start_i + args.batch_size]
        prompts = []
        prompt_lens = []
        for i in batch_idx:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": questions[i]["problem"]},
            ]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            prompts.append(prompt)
            prompt_lens.append(n_tokens(tokenizer, prompt))

        sampling = SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=gen_max_tokens,
            stop=[tokenizer.eos_token] if tokenizer.eos_token else None,
        )
        outputs = llm.generate(prompts, sampling, use_tqdm=False)

        af_prompts = []
        af_info = []
        records = {}
        for j, i in enumerate(batch_idx):
            text = outputs[j].outputs[0].text if outputs[j].outputs else ""
            finish = outputs[j].outputs[0].finish_reason if outputs[j].outputs else "empty"
            gen_ids = outputs[j].outputs[0].token_ids if outputs[j].outputs else []
            too_long = 1 if finish == "length" else 0
            af_triggered = 0
            answer_text = text
            if should_force_answer(args.mode, text, finish, args.af):
                af_text = text
                if args.mode == "fixed_token_af":
                    af_text = close_open_think(text)
                    answer_text = af_text
                af_prompt = prompts[j] + af_text + af_suffix
                af_len = n_tokens(tokenizer, af_prompt)
                budget = compute_af_budget(
                    total_max_len=args.max_len,
                    model_context_len=args.model_context_len,
                    initial_prompt_len=prompt_lens[j],
                    af_prompt_len=af_len,
                    af_max_tokens=args.af_max_tokens,
                )
                if budget > 0:
                    af_prompts.append(af_prompt)
                    af_info.append(i)
                    af_triggered = 1
            think, ans = (answer_text, "")
            if "</think>" in answer_text:
                think, ans = answer_text.rsplit("</think>", 1)
            records[i] = {
                "index": i,
                "question": questions[i]["problem"],
                "gold_answer": questions[i].get("answer"),
                "generated_responses": [answer_text],
                "split": args.split,
                "mode": args.mode,
                "too_long": too_long,
                "thinking_steps": 0,
                "rep_end": 0,
                "high_prob": 0,
                "low_fold": 0,
                "regular_end": 0 if too_long else 1,
                "af_triggered": af_triggered,
                "verbatim_loop_exit": 0,
                "novelty_exit": 0,
                "oscillation_exit": 0,
                "repetition_exit": 0,
                "stagnation_fold": 0,
                "probe_tokens": 0,
                "thinking_tokens": n_tokens(tokenizer, think),
                "answer_tokens": n_tokens(tokenizer, ans if "</think>" in answer_text else answer_text),
                "total_tokens": len(gen_ids),
                "W_k": 0.0,
                "W_k_components": {"m1": 0.0, "m2": 0.0, "m3": 0.0, "m4": 0.0},
                "finish_reason": finish,
            }

        if af_prompts:
            af_params = SamplingParams(
                temperature=0.0,
                max_tokens=args.af_max_tokens,
                stop=["\n", tokenizer.eos_token] if tokenizer.eos_token else ["\n"],
            )
            af_out = llm.generate(af_prompts, af_params, use_tqdm=False)
            for k, qidx in enumerate(af_info):
                gen = af_out[k].outputs[0].text if af_out[k].outputs else ""
                closed = close_unbalanced_boxed_tail(gen)
                if closed:
                    records[qidx]["generated_responses"][0] += af_suffix + closed
                    records[qidx]["answer_tokens"] += n_tokens(tokenizer, af_suffix + closed)
                    records[qidx]["total_tokens"] += n_tokens(tokenizer, af_suffix + closed)
                records[qidx]["af_triggered"] = 1

        for i in batch_idx:
            checkpoint.add(records[i])
            pbar.update(1)

    checkpoint.flush()
    pbar.close()
    elapsed = time.time() - start
    print(f"Baseline done: {len(checkpoint.done)} rows in {elapsed:.1f}s -> {output_file}")
    meta_path = Path(run_dir) / "metadata.json"
    try:
        import json

        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        saved["elapsed_sec"] = elapsed
        saved["n_done"] = len(checkpoint.done)
        meta_path.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass


if __name__ == "__main__":
    main()
