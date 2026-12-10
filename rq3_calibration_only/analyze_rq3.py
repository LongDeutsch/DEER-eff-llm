"""Exit-branch and token-length report for an RQ3 results.jsonl."""

import argparse
import json
import math
from pathlib import Path


FLAGS = ("high_prob", "low_fold", "regular_end", "too_long", "rep_end")


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def n_tokens(text, tokenizer):
    if not text:
        return 0
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False))
    return len(text.split())


def split_think_answer(text):
    if "</think>" in text:
        thinking, answer = text.rsplit("</think>", 1)
        return thinking, answer
    return text, ""


def percentile(values, p):
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    rank = (len(xs) - 1) * (p / 100.0)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(xs[lo])
    return xs[lo] * (hi - rank) + xs[hi] * (rank - lo)


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize an RQ3 results.jsonl.")
    parser.add_argument("--results", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    rows = load_jsonl(args.results)
    n = len(rows)
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    counts = {name: 0 for name in FLAGS}
    af_count = 0
    think_lens = []
    answer_lens = []
    probe_lens = []
    totals = []

    for row in rows:
        for name in FLAGS:
            if int(row.get(name) or 0) > 0:
                counts[name] += 1
        if int(row.get("af_triggered") or 0) > 0:
            af_count += 1
        response = ""
        if row.get("generated_responses"):
            response = row["generated_responses"][0] or ""
        thinking, answer = split_think_answer(response)
        think_n = n_tokens(thinking, tokenizer)
        answer_n = n_tokens(answer, tokenizer)
        probe_n = int(row.get("probe_tokens") or 0)
        think_lens.append(think_n)
        answer_lens.append(answer_n)
        probe_lens.append(probe_n)
        totals.append(think_n + answer_n + probe_n)

    def avg(xs):
        return sum(xs) / len(xs) if xs else 0.0

    unit = "tokenizer" if tokenizer is not None else "whitespace"
    print(f"n={n}  token_unit={unit}")
    print("Exit branches (a question may carry more than one flag):")
    for name in FLAGS:
        pct = (counts[name] / n * 100.0) if n else 0.0
        print(f"  {name:<12} {counts[name]:5d}  ({pct:5.1f}%)")
    af_pct = (af_count / n * 100.0) if n else 0.0
    print(f"  {'af_triggered':<12} {af_count:5d}  ({af_pct:5.1f}%)")
    print("Tokens:")
    print(f"  thinking_avg   {avg(think_lens):.1f}")
    print(f"  answer_avg     {avg(answer_lens):.1f}")
    print(f"  probe_avg      {avg(probe_lens):.1f}")
    print(f"  total_avg      {avg(totals):.1f}")
    print(f"  total_p95      {percentile(totals, 95):.1f}")
    print(f"  total_p99      {percentile(totals, 99):.1f}")


if __name__ == "__main__":
    main()
