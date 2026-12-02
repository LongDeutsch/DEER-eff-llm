import argparse
import json
import re
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.grader import check_is_correct, choice_answer_clean

DEFAULT_RESULTS = ROOT / "outputs" / "DeepSeek-R1-Distill-Qwen-1.5B" / "gsm8k" / "9f2af1eef46a" / "results.jsonl"
FLAGS = ("high_prob", "regular_end", "too_long", "rep_end")


def extract_last_boxed(text):
    if not text:
        return None
    needle = "\\boxed{"
    last = None
    pos = 0
    while True:
        idx = text.find(needle, pos)
        if idx == -1:
            break
        start = idx + len(needle)
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth == 0:
            last = text[start : i - 1]
            pos = i
        else:
            pos = start
    return last


def clean_boxed_text(text):
    pred = re.sub(r"\n\s*", "", text).strip()
    if pred.startswith(":"):
        pred = pred[1:].strip()
    if pred.endswith("."):
        pred = pred[:-1].strip()
    if pred.endswith("/"):
        pred = pred[:-1].strip()
    return pred


def extract_answer(text):
    if not text:
        return None
    boxed = extract_last_boxed(text)
    if boxed is None:
        return None
    cleaned = clean_boxed_text(boxed)
    return cleaned if cleaned else None


def normalize_gold(text):
    if not text:
        return None
    raw = str(text).strip()
    boxed = extract_last_boxed(raw)
    cleaned = clean_boxed_text(boxed if boxed is not None else raw)
    return cleaned if cleaned else None


def normalize_choice(text):
    cleaned = re.sub(r"\\text\{([^}]*)\}", r"\1", text).strip()
    return choice_answer_clean(cleaned).upper()


def is_correct(pred, gold, dataset="gsm8k", use_timeout=False):
    if not pred or not gold:
        return False

    ds = (dataset or "").lower()
    if "gpqa" in ds:
        pred_choice = normalize_choice(pred)
        gold_choice = normalize_choice(gold)
        if pred_choice in ("A", "B", "C", "D", "E") and gold_choice in ("A", "B", "C", "D", "E"):
            return pred_choice == gold_choice

    try:
        return bool(check_is_correct(pred, gold, timeout=use_timeout))
    except Exception:
        return pred.strip() == gold.strip()


def infer_dataset(results_path, explicit_dataset=None):
    if explicit_dataset:
        return explicit_dataset
    meta_path = results_path.with_name("metadata.json")
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("dataset"):
                return str(meta["dataset"])
        except (OSError, json.JSONDecodeError):
            pass
    # Fallback to directory layout: outputs/<model>/<dataset>/<run_id>/results.jsonl
    if len(results_path.parents) >= 2:
        return results_path.parents[1].name
    return "math"


def dump_eval(obj, indent=2):
    pad = " " * indent
    lines = ["{"]
    items = list(obj.items())
    for i, (key, value) in enumerate(items):
        comma = "," if i < len(items) - 1 else ""
        if isinstance(value, list):
            rendered = json.dumps(value)
        else:
            rendered = json.dumps(value, ensure_ascii=False, indent=indent)
            rendered = rendered.replace("\n", "\n" + pad)
        lines.append(f"{pad}{json.dumps(key)}: {rendered}{comma}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def load_jsonl(path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def merge_judge(graded, judge_rows, confident_wrong_ids):
    by_index = {row["index"]: row for row in judge_rows}
    correct = 0
    for row in graded:
        if row["has_boxed"]:
            correct += row["ok"]
        else:
            correct += by_index.get(row["index"], {}).get("verdict") == "yes"
    judged = [row for row in judge_rows if row.get("verdict") in ("yes", "no", "unparsed")]
    block = {"scope": "no_boxed", "judged": len(judged), "correct": 0, "incorrect": 0, "unparsed": 0, "by_flag": {}}
    buckets = {name: {"judged": 0, "correct": 0} for name in FLAGS}
    for row in judged:
        verdict = row["verdict"]
        if verdict == "yes":
            block["correct"] += 1
        elif verdict == "no":
            block["incorrect"] += 1
        else:
            block["unparsed"] += 1
        bucket = buckets.get(row.get("flag"))
        if bucket is not None:
            bucket["judged"] += 1
            bucket["correct"] += verdict == "yes"
    block["acc"] = round(block["correct"] / block["judged"] * 100, 1) if block["judged"] else 0.0
    judged_indexes = set(by_index)
    block["pending"] = sum(not row["has_boxed"] and row["index"] not in judged_indexes for row in graded)
    for name, bucket in buckets.items():
        bucket["acc"] = round(bucket["correct"] / bucket["judged"] * 100, 1) if bucket["judged"] else 0.0
        block["by_flag"][name] = bucket
    kept = []
    for line in confident_wrong_ids:
        index = next(row["index"] for row in graded if row["line"] == line)
        if by_index.get(index, {}).get("verdict") != "yes":
            kept.append(line)
    total = len(graded)
    return {
        "llm_judge": block,
        "accuracy_with_judge": {
            "correct": correct,
            "total": total,
            "accuracy": round(correct / total * 100, 2) if total else 0.0,
        },
        "confident_but_wrong_after_judge": kept,
    }


def demo():
    # Boxed extraction
    assert extract_last_boxed(r"result \boxed{\frac{1}{2}}.") == r"\frac{1}{2}"
    assert extract_last_boxed(r"first \boxed{18}, final \boxed{91 \text{ trees}}") == r"91 \text{ trees}"
    assert extract_last_boxed(r"broken \boxed{91") is None
    assert extract_answer(r"Answer: $1,234.") is None

    # GSM8K
    assert is_correct(extract_answer(r"Total is \boxed{1,234}."), normalize_gold("1234"), "gsm8k")
    assert not is_correct(extract_answer("Total is 1234."), normalize_gold("1234"), "gsm8k")

    # MATH
    assert is_correct(extract_answer(r"\boxed{\dfrac{1}{2}}"), normalize_gold("0.5"), "math")
    assert is_correct(extract_answer(r"\boxed{\left( 3, \frac{\pi}{2} \right)}"), normalize_gold(r"(3, \pi/2)"), "math")
    assert is_correct(extract_answer(r"\boxed{2\sqrt{3}}"), normalize_gold(r"\sqrt{12}"), "math")
    assert is_correct(extract_answer(r"\boxed{x^2 + 1}"), normalize_gold("1 + x^2"), "math")

    # AIME
    assert is_correct(extract_answer(r"\boxed{042}"), normalize_gold("42"), "aime")
    assert is_correct(extract_answer(r"\boxed{113 \text{ ways}}"), normalize_gold("113"), "aime")

    # GPQA
    assert is_correct(extract_answer(r"\boxed{(A)}"), normalize_gold("A"), "gpqa")
    assert is_correct(extract_answer(r"\boxed{\text{B}}"), normalize_gold("B"), "gpqa")
    assert is_correct(extract_answer(r"\boxed{C. 10^-9 ev}"), normalize_gold("C"), "gpqa")
    assert not is_correct(extract_answer(r"\boxed{D}"), normalize_gold("A"), "gpqa")

    # Judge merge
    graded = [
        {"line": 0, "index": 10, "has_boxed": True, "ok": True},
        {"line": 1, "index": 20, "has_boxed": False, "ok": False},
        {"line": 2, "index": 21, "has_boxed": False, "ok": False},
        {"line": 3, "index": 22, "has_boxed": False, "ok": False},
    ]
    judge_rows = [
        {"index": 20, "flag": "high_prob", "verdict": "yes"},
        {"index": 21, "flag": "high_prob", "verdict": "unparsed"},
    ]
    merged = merge_judge(graded, judge_rows, [1, 2, 3])
    assert merged["accuracy_with_judge"]["correct"] == 2
    assert merged["llm_judge"]["judged"] == 2
    assert merged["llm_judge"]["correct"] == 1
    assert merged["llm_judge"]["unparsed"] == 1
    assert merged["llm_judge"]["pending"] == 1
    assert merged["confident_but_wrong_after_judge"] == [2, 3]


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze DEER results using check.py math/choice grading.")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS, help="Path to results.jsonl")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset name (gsm8k, math, aime, aime25, gpqa, ...). Auto-detected from metadata.json if omitted.")
    parser.add_argument("--tokenizer", type=str, default=None, help="Optional model path for exact token counting via AutoTokenizer.")
    parser.add_argument("--sympy_timeout", action="store_true", help="Enable per-expression multiprocessing timeout in utils/grader.py (slower on Windows).")
    return parser.parse_args()


def main():
    demo()
    args = parse_args()
    results_path = args.results.resolve()
    dataset = infer_dataset(results_path, args.dataset)

    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    content = results_path.read_text(encoding="utf-8").strip()
    data = [json.loads(line) for line in content.splitlines()] if content.startswith("{") else json.loads(content)

    stats = {
        "total": len(data),
        "correct": 0,
        "high_prob": {"count": 0, "correct": 0},
        "regular_end": {"count": 0, "correct": 0},
        "too_long": {"count": 0, "correct": 0},
        "rep_end": {"count": 0, "correct": 0},
        "af_triggered": {"count": 0, "correct": 0},
    }

    token_lens = []
    think_steps = []
    too_long_ids = []
    confident_wrong_ids = []
    graded = []

    for idx, item in enumerate(data):
        resp = item["generated_responses"][0] if item.get("generated_responses") else ""
        gold = normalize_gold(item.get("gold_answer", ""))
        pred = extract_answer(resp)
        ok = is_correct(pred, gold, dataset=dataset, use_timeout=args.sympy_timeout)

        if ok:
            stats["correct"] += 1

        if tokenizer is not None:
            token_lens.append(len(tokenizer(resp)["input_ids"]))
        else:
            token_lens.append(int(len(resp.split()) * 1.3))
        think_steps.append(item.get("thinking_steps", 0))

        for flag in FLAGS:
            if item.get(flag, 0) == 1:
                stats[flag]["count"] += 1
                if ok:
                    stats[flag]["correct"] += 1

        if item.get("af_triggered", 0) == 1:
            stats["af_triggered"]["count"] += 1
            if ok:
                stats["af_triggered"]["correct"] += 1

        if item.get("too_long", 0) == 1:
            too_long_ids.append(idx)
        if item.get("high_prob", 0) == 1 and not ok:
            confident_wrong_ids.append(idx)

        graded.append({
            "line": idx,
            "index": item.get("index", idx),
            "has_boxed": extract_last_boxed(resp) is not None,
            "ok": ok,
        })

    total = stats["total"]
    accuracy = (stats["correct"] / total * 100) if total else 0.0
    avg_tokens = mean(token_lens) if token_lens else 0.0
    avg_wait = mean(think_steps) if think_steps else 0.0

    by_flag = {}
    for flag in FLAGS:
        c = stats[flag]["count"]
        ok_c = stats[flag]["correct"]
        by_flag[flag] = {
            "count": c,
            "pct": (c / total * 100) if total else 0.0,
            "correct": ok_c,
            "acc": (ok_c / c * 100) if c else 0.0,
        }

    af_c = stats["af_triggered"]["count"]
    af_ok = stats["af_triggered"]["correct"]
    af_summary = {
        "count": af_c,
        "pct": round((af_c / total * 100) if total else 0.0, 1),
        "correct": af_ok,
        "acc": round((af_ok / af_c * 100) if af_c else 0.0, 1),
    }

    tok_label = "chính xác" if tokenizer is not None else "ước lượng"
    print(f"=== KẾT QUẢ TỔNG QUAN ({total} câu | dataset={dataset}) ===")
    print(f"Accuracy tổng (strict \\boxed{{}}): {accuracy:.2f}% ({stats['correct']}/{total})")
    print(f"Độ dài trung bình ({tok_label}): {avg_tokens:.1f} tokens/câu")
    print(f"Số lần kiểm tra 'Wait' trung bình: {avg_wait:.2f} lần/câu\n")
    print("=== PHÂN TÍCH THEO TRẠNG THÁI KẾT THÚC ===")
    for flag, row in by_flag.items():
        print(f"- {flag:12s}: {row['count']:4d} câu ({row['pct']:5.1f}%) | Acc nhóm này: {row['acc']:5.1f}%")
    if af_c:
        print(f"- {'af_triggered':12s}: {af_c:4d} câu ({af_summary['pct']:5.1f}%) | Acc nhóm này: {af_summary['acc']:5.1f}%")
    print(f"\nSố câu Confident-but-wrong (high_prob=1 nhưng SAI): {len(confident_wrong_ids)} câu")
    print(f"Ví dụ IDs confident-but-wrong: {confident_wrong_ids[:10]}")
    print(f"Ví dụ IDs chạm trần (too_long=1): {too_long_ids[:10]}")

    tok_key = "avg_tokens" if tokenizer is not None else "avg_tokens_est"
    rule_summary = {
        "dataset": dataset,
        "total": total,
        "correct": stats["correct"],
        "accuracy": round(accuracy, 2),
        tok_key: round(avg_tokens, 1),
        "avg_wait_checks": round(avg_wait, 2),
        "by_flag": {k: {kk: round(vv, 1) if isinstance(vv, float) else vv for kk, vv in row.items()} for k, row in by_flag.items()},
        "af_triggered": af_summary,
        "confident_but_wrong": len(confident_wrong_ids),
        "confident_but_wrong_ids": confident_wrong_ids,
        "too_long_ids": too_long_ids,
    }
    sections = [("analyze_res.py", rule_summary)]
    judge_rows = load_jsonl(results_path.with_name("llm_judge.jsonl"))
    if judge_rows:
        judge_summary = merge_judge(graded, judge_rows, confident_wrong_ids)
        judge = judge_summary["llm_judge"]
        combined = judge_summary["accuracy_with_judge"]
        print(f"\nLLM judge (no boxed): {judge['correct']}/{judge['judged']} đúng, unparsed {judge['unparsed']}, pending {judge['pending']}")
        print(f"Accuracy với judge: {combined['accuracy']:.2f}% ({combined['correct']}/{combined['total']})")
        sections.append(("llm_judge_res.py", judge_summary))

    out_path = results_path.with_name("evals.jsonl")
    out_path.write_text("\n\n".join(title + "\n\n" + dump_eval(body).rstrip() for title, body in sections) + "\n", encoding="utf-8")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
