"""Probe trial answers on saved M2 thinking. Does not regenerate reasoning."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers import AutoTokenizer
from tqdm import tqdm
from vllm import LLM, SamplingParams

from proposed_method.analysis_progress.labels import latest_results
from proposed_method.detectors import normalize_trial_answer
from proposed_method.run_io import SYSTEM_PROMPT, read_jsonl

PRED_STOP = [" }", "}\n", "}\n\n", "}.", "}.\n", "}\\", "}}", ")}", ")}.", ")}\n"]


def parse_args():
    p = argparse.ArgumentParser(description="Probe M2 saved thinking for trial answers.")
    p.add_argument("--model_name_or_path", type=str, required=True)
    p.add_argument("--dataset", type=str, default="gsm8k")
    p.add_argument("--outputs", type=str, default="./proposed_method/outputs")
    p.add_argument("--out_dir", type=str, default="./proposed_method/analysis_progress/outputs")
    p.add_argument("--stride", type=int, default=512)
    p.add_argument("--prob_check_max_tokens", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    p.add_argument("--max-model-len", type=int, default=18048)
    p.add_argument("--enforce_eager", type=int, default=0)
    return p.parse_args()


def thinking_text(resp: str) -> str:
    text = resp or ""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[0]
    return text


def prefix_ends(n_tokens: int, stride: int) -> list[int]:
    if n_tokens <= 0:
        return []
    ends = list(range(stride, n_tokens, stride))
    if not ends or ends[-1] != n_tokens:
        ends.append(n_tokens)
    return ends


def main():
    args = parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    model = os.path.basename(os.path.normpath(args.model_name_or_path))
    src = latest_results(Path(args.outputs), model, args.dataset, "m2")
    if src is None:
        raise SystemExit(f"No m2 results for {model} {args.dataset}")

    out_dir = Path(args.out_dir) / model / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "m2_trials.jsonl"
    done = set()
    if out_path.exists():
        for row in read_jsonl(out_path):
            if "index" in row:
                done.add(int(row["index"]))
        print(f"Resuming {out_path} ({len(done)} already saved)")

    rows = [r for r in read_jsonl(src) if r.get("index") not in done]
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    answer_prompt = "\n**Final Answer**\n\\boxed"
    if "gpqa" in args.dataset:
        answer_prompt = "\n**Final Answer**\nI believe the final answer, rather than the option, is \\boxed"

    jobs = []
    for row in rows:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row.get("question") or ""},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        think = thinking_text((row.get("generated_responses") or [""])[0])
        ids = tokenizer.encode(think, add_special_tokens=False)
        for end in prefix_ends(len(ids), args.stride):
            prefix = tokenizer.decode(ids[:end], skip_special_tokens=True)
            jobs.append((int(row["index"]), end, prompt + prefix + answer_prompt))

    llm = LLM(
        model=args.model_name_or_path,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
        enable_prefix_caching=True,
        enforce_eager=bool(args.enforce_eager),
    )
    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.prob_check_max_tokens,
        stop=PRED_STOP,
    )

    trials_by = {int(r["index"]): [] for r in rows}
    meta_by = {int(r["index"]): r for r in rows}
    pbar = tqdm(total=len(jobs), desc=f"m2-probe {model} {args.dataset}")
    for start in range(0, len(jobs), args.batch_size):
        batch = jobs[start : start + args.batch_size]
        outs = llm.generate([p for _i, _e, p in batch], sampling, use_tqdm=False)
        for (idx, end, _prompt), out in zip(batch, outs):
            text = out.outputs[0].text if out.outputs else ""
            trials_by[idx].append(
                {
                    "thinking_tokens": end,
                    "trial": normalize_trial_answer(text, args.dataset),
                    "raw": text,
                }
            )
        pbar.update(len(batch))
    pbar.close()

    with out_path.open("a", encoding="utf-8") as f:
        for idx, probes in trials_by.items():
            row = meta_by[idx]
            rec = {
                "index": idx,
                "mode": "m2",
                "source_results": str(src),
                "stride": args.stride,
                "gold_answer": row.get("gold_answer"),
                "probes": probes,
                "trial_answers": [p["trial"] for p in probes if p.get("trial")],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {len(trials_by)} rows -> {out_path}")


if __name__ == "__main__":
    main()
