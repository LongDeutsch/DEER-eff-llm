import argparse
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = ROOT / "outputs" / "DeepSeek-R1-Distill-Qwen-1.5B" / "gsm8k" / "9f2af1eef46a" / "results.jsonl"
DEFAULT_MODEL = ROOT / "DeepSeek-R1-Distill-Qwen-1.5B"
FLAGS = ("high_prob", "regular_end", "too_long", "rep_end")
SYSTEM = "Does the final answer match the gold answer? Reply yes or no."
MARKERS = ("**Final Answer:**", "**Answer:**")


def final_answer(text):
    body = text.rsplit("</think>", 1)[-1] if "</think>" in text else text
    cut_at = -1
    marker_len = 0
    for marker in MARKERS:
        pos = body.rfind(marker)
        if pos > cut_at:
            cut_at = pos
            marker_len = len(marker)
    if cut_at >= 0:
        return body[cut_at + marker_len:].strip()
    return body.strip()


def needs_judge(text):
    return "boxed" not in text


def parse_verdict(text):
    return "yes" if text.strip().lower().startswith("yes") else "no"


def canon_number(token):
    value = float(token.replace(",", ""))
    if value.is_integer():
        return str(int(value))
    return format(value, "f").rstrip("0").rstrip(".")


def regex_verdict(gold, final):
    number = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
    gold_nums = [canon_number(tok) for tok in number.findall(str(gold))]
    final_nums = [canon_number(tok) for tok in number.findall(str(final))]
    if not gold_nums:
        return "no"
    return "yes" if all(num in final_nums for num in gold_nums) else "no"


def combine_verdict(llm_verdict, regex):
    return "yes" if llm_verdict == "yes" and regex == "yes" else "no"


def exit_flag(item):
    for name in FLAGS:
        if item.get(name, 0) == 1:
            return name
    return "other"


def load_jsonl(path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def prompt_for(tokenizer, question, answer, gold):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Question:\n{question}\n\nFinal answer:\n{answer}\n\nGold answer:\n{gold}"},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt.rstrip() + "\n</think>\n"


def demo():
    boxed = "draft \\boxed{9}\n</think>\n**Final Answer:** There are 15 liters."
    assert needs_judge("There are 15 liters.")
    assert not needs_judge(boxed)
    assert final_answer(boxed) == "There are 15 liters."
    assert final_answer("steps\n</think>\n**Answer:** Dana can travel 18 miles.") == "Dana can travel 18 miles."
    assert parse_verdict("yes") == "yes"
    assert parse_verdict("no") == "no"
    assert parse_verdict("") == "no"
    assert regex_verdict("34", "42") == "no"
    assert regex_verdict("12.0", "12") == "yes"
    assert regex_verdict("12", "12.0 balloons") == "yes"
    assert regex_verdict("12", "120") == "no"
    assert combine_verdict("yes", "no") == "no"
    assert combine_verdict("yes", "yes") == "yes"
    assert combine_verdict("no", "yes") == "no"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_tokens", type=int, default=4)
    args = parser.parse_args()

    results = load_jsonl(args.results)
    out_path = args.results.with_name("llm_judge.jsonl")
    candidates = {}
    for line, item in enumerate(results):
        resp = item["generated_responses"][0] if item.get("generated_responses") else ""
        if not needs_judge(resp):
            continue
        index = item.get("index", line)
        candidates[index] = {
            "line": line,
            "index": index,
            "flag": exit_flag(item),
            "question": item.get("question", ""),
            "gold": str(item.get("gold_answer", "")),
            "final_answer": final_answer(resp),
        }
    done = {}
    for row in load_jsonl(out_path):
        llm_verdict = row.get("llm_verdict", row.get("verdict"))
        if llm_verdict not in ("yes", "no") or row["index"] not in candidates:
            continue
        source = candidates[row["index"]]
        row["final_answer"] = source["final_answer"]
        row["gold"] = source["gold"]
        regex = regex_verdict(row["gold"], row["final_answer"])
        row["llm_verdict"] = llm_verdict
        row["regex"] = regex
        row["verdict"] = combine_verdict(llm_verdict, regex)
        done[row["index"]] = row
    out_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in done.values()), encoding="utf-8")
    pending = [row for index, row in candidates.items() if index not in done]
    print(f"No boxed: pending {len(pending)}, already judged {len(done)}")
    if not pending:
        print(f"Saved: {out_path}")
        return

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    llm = LLM(
        model=str(args.model),
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=0.9,
        trust_remote_code=True,
        enforce_eager=True,
    )
    tokenizer = llm.get_tokenizer()
    params = SamplingParams(
        temperature=0,
        max_tokens=args.max_tokens,
        structured_outputs=StructuredOutputsParams(choice=["yes", "no"]),
    )
    with out_path.open("a", encoding="utf-8") as handle:
        for start in range(0, len(pending), args.batch_size):
            chunk = pending[start:start + args.batch_size]
            prompts = [prompt_for(tokenizer, row["question"], row["final_answer"], row["gold"]) for row in chunk]
            outputs = llm.generate(prompts, params, use_tqdm=False)
            for row, output in zip(chunk, outputs):
                text = output.outputs[0].text if output.outputs else ""
                llm_verdict = parse_verdict(text)
                regex = regex_verdict(row["gold"], row["final_answer"])
                record = {
                    "line": row["line"],
                    "index": row["index"],
                    "flag": row["flag"],
                    "gold": row["gold"],
                    "final_answer": row["final_answer"],
                    "llm_verdict": llm_verdict,
                    "regex": regex,
                    "verdict": combine_verdict(llm_verdict, regex),
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"Judged {min(start + args.batch_size, len(pending))}/{len(pending)}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    demo()
    main()
