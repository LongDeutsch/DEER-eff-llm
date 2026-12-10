"""Watch one DeepSeek generation: reasoning text, per-token probability, question metadata.

From the DEER directory, with (.venv-vllm) active and CUDA_HOME set to the cuda13 shim:

    python .\\eda\\check_token_gen\\watch_gen.py --question "What is 2+2?"
    python .\\eda\\check_token_gen\\watch_gen.py --dataset gsm8k --index 0
"""

import argparse
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "DeepSeek-R1-Distill-Qwen-1.5B"
SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."


def load_question(dataset, index):
    path = ROOT / "data" / dataset / "test.jsonl"
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if index < 0 or index >= len(lines):
        raise SystemExit(f"--index {index} is outside {path} ({len(lines)} lines)")
    row = json.loads(lines[index])
    question = row.get("problem") or row.get("question")
    if not question:
        raise SystemExit(f"Line {index} of {path} has no problem/question field")
    return question, row.get("answer"), str(path)


def chosen_logprob(token_id, entry):
    if not entry:
        return None
    item = entry.get(token_id)
    if item is None:
        item = max(entry.values(), key=lambda obj: obj.logprob)
    return item.logprob


def main():
    parser = argparse.ArgumentParser(description="Generate one answer and save each token probability.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--question", type=str, help="Question typed by hand")
    source.add_argument("--dataset", type=str, help="Folder name under data/, for example gsm8k")
    parser.add_argument("--index", type=int, default=0, help="0-based line in data/<dataset>/test.jsonl")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL))
    parser.add_argument("--max_tokens", type=int, default=16000)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    if args.dataset:
        question, gold, source_path = load_question(args.dataset, args.index)
    else:
        question, gold, source_path = args.question, None, "manual"

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=args.max_tokens + 2048,
        gpu_memory_utilization=0.9,
        trust_remote_code=True,
        # enforce_eager=True,
    )
    outputs = llm.generate(
        [prompt],
        SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens, logprobs=1),
    )
    completion = outputs[0].outputs[0]

    out_dir = Path(args.out) if args.out else Path(__file__).resolve().parent / "out" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "reasoning.txt").write_text(completion.text, encoding="utf-8")

    rows = []
    logprobs = completion.logprobs or []
    for i, token_id in enumerate(completion.token_ids):
        logp = chosen_logprob(token_id, logprobs[i] if i < len(logprobs) else None)
        rows.append({
            "index": i,
            "token_id": token_id,
            "token": tokenizer.decode([token_id]),
            "logprob": logp,
            "prob": math.exp(logp) if logp is not None else None,
        })
    with (out_dir / "token_probs.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta = {
        "model": args.model,
        "question": question,
        "source": source_path,
        "dataset": args.dataset,
        "index": args.index if args.dataset else None,
        "gold_answer": gold,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "n_tokens": len(completion.token_ids),
        "finish_reason": completion.finish_reason,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir}")
    print(f"  reasoning.txt  ({len(completion.text)} chars)")
    print(f"  token_probs.jsonl  ({len(rows)} tokens)")
    print("  metadata.json")


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(0)
