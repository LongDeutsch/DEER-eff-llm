import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

DEER_ROOT = Path(r"C:/Users/Kiosk AI/Desktop/longpip/deer/DEER")
sys.path.insert(0, str(DEER_ROOT))
sys.path.insert(0, str(DEER_ROOT / "eda"))
from analyze_res import (  # noqa: E402
    extract_answer,
    extract_last_boxed,
    is_correct,
    load_jsonl,
    normalize_gold,
)

RUN_DIRS = [
    DEER_ROOT / "outputs" / "DeepSeek-R1-Distill-Qwen-1.5B" / "gsm8k" / "5eb1abfd9bc6",
    DEER_ROOT / "outputs" / "DeepSeek-R1-Distill-Qwen-1.5B" / "math" / "c2f671d96da2",
]
BASE_FLAGS = ("regular_end", "high_prob", "too_long", "rep_end")


def get_exit_flag(item):
    for f in ("high_prob", "regular_end", "too_long", "rep_end"):
        if item.get(f, 0) == 1:
            return f
    return "other"


def loop_metrics(think_text, min_para_chars=60, ngram_n=12):
    paras = [p.strip() for p in think_text.split("\n\n") if len(p.strip()) >= min_para_chars]
    max_para_rep = Counter(paras).most_common(1)[0][1] if paras else 0
    words = think_text.split()
    if len(words) >= ngram_n:
        ngs = Counter(tuple(words[i : i + ngram_n]) for i in range(len(words) - ngram_n + 1))
        max_ngram_rep = ngs.most_common(1)[0][1] if ngs else 0
    else:
        max_ngram_rep = 0
    return max_para_rep, max_ngram_rep, (max_para_rep >= 3 or max_ngram_rep >= 3)


def gold_appeared_in_text(gold_raw, text):
    g = str(gold_raw).strip()
    if not g or not text:
        return False
    if re.fullmatch(r"-?\d+(?:\.\d+)?", g.replace(",", "")):
        pat = rf"(?<!\d){re.escape(g.replace(',', ''))}(?!\d)"
        return bool(re.search(pat, text.replace(",", "")))
    return g in text


def load_run_dataframe(run_dir, dataset_name, tok_obj, use_timeout=False):
    rows = load_jsonl(Path(run_dir) / "results.jsonl")
    j_rows = load_jsonl(Path(run_dir) / "llm_judge.jsonl")
    j_map = {r["index"]: r for r in j_rows if "index" in r}
    has_j = len(j_map) > 0
    recs = []
    for line_no, item in enumerate(rows):
        idx = item.get("index", line_no)
        resp = item["generated_responses"][0] if item.get("generated_responses") else ""
        think_part, ans_part = (
            resp.split("</think>", 1) if "</think>" in resp else (resp, "")
        )
        gold_raw = item.get("gold_answer", "")
        gold = normalize_gold(gold_raw)
        pred = extract_answer(resp)
        ok_strict = is_correct(pred, gold, dataset=dataset_name, use_timeout=use_timeout)
        has_boxed_all = extract_last_boxed(resp) is not None
        has_boxed_ans = extract_last_boxed(ans_part) is not None
        boxed_only_in_think = (extract_last_boxed(think_part) is not None) and (
            not has_boxed_ans
        )
        j_row = j_map.get(idx)
        j_verdict = j_row.get("verdict") if j_row else None
        ok_with_judge = (
            (ok_strict if has_boxed_all else (j_verdict == "yes")) if has_j else ok_strict
        )
        tok_est = int(len(resp.split()) * 1.3)
        tokens = (
            len(tok_obj.encode(resp, add_special_tokens=False))
            if tok_obj is not None
            else tok_est
        )
        max_para_rep, max_ngram_rep, is_loop = loop_metrics(think_part)
        wait_upper = len(re.findall(r"\bWait\b", think_part))
        wait_lower = len(re.findall(r"\bwait\b", think_part))
        recs.append(
            {
                "index": idx,
                "exit_flag": get_exit_flag(item),
                "high_prob": int(item.get("high_prob", 0) == 1),
                "regular_end": int(item.get("regular_end", 0) == 1),
                "too_long": int(item.get("too_long", 0) == 1),
                "rep_end": int(item.get("rep_end", 0) or 0),
                "thinking_steps": int(item.get("thinking_steps", 0) or 0),
                "af_triggered": int(item.get("af_triggered", 0) == 1),
                "tokens": tokens,
                "tokens_est": tok_est,
                "ok_strict": bool(ok_strict),
                "ok_with_judge": bool(ok_with_judge),
                "has_boxed": bool(has_boxed_all),
                "boxed_only_in_think": bool(boxed_only_in_think),
                "judge_verdict": j_verdict,
                "max_para_rep": max_para_rep,
                "max_ngram_rep": max_ngram_rep,
                "is_loop": bool(is_loop),
                "wait_upper": wait_upper,
                "wait_lower": wait_lower,
                "gold_in_think": gold_appeared_in_text(gold_raw, think_part),
            }
        )
    return pd.DataFrame(recs), has_j


def main():
    from transformers import AutoTokenizer

    tok_path = DEER_ROOT / "DeepSeek-R1-Distill-Qwen-1.5B"
    tokenizer = AutoTokenizer.from_pretrained(str(tok_path), trust_remote_code=True)
    print("tokenizer ok", tok_path.exists())

    out = {}
    for run_dir in RUN_DIRS:
        meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        dataset = meta.get("dataset")
        df, _has_j = load_run_dataframe(run_dir, dataset, tokenizer, False)
        total_n = len(df)
        total_tokens = int(df["tokens"].sum())
        strict_correct = int(df["ok_strict"].sum())
        strict_acc = round(strict_correct / total_n * 100, 2)
        flags = BASE_FLAGS + (("other",) if (df["exit_flag"] == "other").any() else ())

        branch_rows = []
        for flag in flags:
            sub = df[df["exit_flag"] == flag]
            n = len(sub)
            branch_rows.append(
                {
                    "exit_flag": flag,
                    "count": n,
                    "question_share_pct": round(n / total_n * 100, 2) if total_n else 0,
                    "total_tokens": int(sub["tokens"].sum()),
                    "token_share_pct": round(sub["tokens"].sum() / total_tokens * 100, 2)
                    if total_tokens
                    else 0,
                    "avg_tokens": round(sub["tokens"].mean(), 1) if n else 0,
                    "avg_steps": round(sub["thinking_steps"].mean(), 2) if n else 0,
                    "af_triggered": int(sub["af_triggered"].sum()),
                    "strict_acc_pct": round(sub["ok_strict"].mean() * 100, 1) if n else 0,
                }
            )

        tl = df[df["too_long"] == 1]
        reg = df[df["regular_end"] == 1]
        tl_n = len(tl)
        max_judge = meta.get("max_judge_steps", 10)
        tl_summary = {
            "too_long_count": tl_n,
            "too_long_question_share_pct": round(tl_n / total_n * 100, 2) if total_n else 0,
            "too_long_token_share_pct": round(tl["tokens"].sum() / total_tokens * 100, 2)
            if total_tokens
            else 0,
            "too_long_avg_tokens": round(tl["tokens"].mean(), 1) if tl_n else 0,
            "ratio_vs_regular_avg": round(tl["tokens"].mean() / reg["tokens"].mean(), 2)
            if (tl_n and len(reg) and reg["tokens"].mean())
            else None,
            "degenerate_loop": f"{int(tl['is_loop'].sum())}/{tl_n}",
            "hit_max_judge": f"{int((tl['thinking_steps'] > max_judge).sum())}/{tl_n}",
            "gold_in_think": f"{int(tl['gold_in_think'].sum())}/{tl_n}",
            "strict_correct": f"{int(tl['ok_strict'].sum())}/{tl_n}",
            "af_triggered": f"{int(tl['af_triggered'].sum())}/{tl_n}",
        }

        af_all = df[df["af_triggered"] == 1]
        format_rows = []
        for flag in list(flags) + ["ALL"]:
            sub = df if flag == "ALL" else df[df["exit_flag"] == flag]
            n = len(sub)
            af_s = sub[sub["af_triggered"] == 1]
            af_n = len(af_s)
            still = int((~sub["has_boxed"]).sum())
            format_rows.append(
                {
                    "exit_flag": flag,
                    "total": n,
                    "af_triggered": af_n,
                    "af_rate_pct": round(af_n / n * 100, 1) if n else 0,
                    "af_boxed_recovered": int(af_s["has_boxed"].sum()) if af_n else 0,
                    "af_correct": int(af_s["ok_strict"].sum()) if af_n else 0,
                    "af_acc_pct": round(af_s["ok_strict"].mean() * 100, 1) if af_n else 0,
                    "still_no_boxed": still,
                    "still_no_boxed_pct": round(still / n * 100, 1) if n else 0,
                    "strict_acc_pct": round(sub["ok_strict"].mean() * 100, 2) if n else 0,
                }
            )

        non_tl = df[df["too_long"] == 0]
        diag = {
            "rep": meta.get("rep"),
            "af": meta.get("af"),
            "policy": meta.get("policy"),
            "threshold": meta.get("threshold"),
            "rep_end_nonzero": int((df["rep_end"] > 0).sum()),
            "loop_in_too_long": f"{int(tl['is_loop'].sum())}/{len(tl)}",
            "loop_in_non_too_long": f"{int(non_tl['is_loop'].sum())}/{len(non_tl)}",
            "too_long_steps_gt_max": f"{int((tl['thinking_steps'] > max_judge).sum())}/{len(tl)}",
        }

        hp = df[df["high_prob"] == 1]
        hp_n = len(hp)
        hp_ok = hp[hp["ok_strict"]]
        hp_cbw = hp[~hp["ok_strict"]]
        step_rows = []
        for label, mask in [
            ("1", hp["thinking_steps"] == 1),
            ("2", hp["thinking_steps"] == 2),
            ("3", hp["thinking_steps"] == 3),
            ("4+", hp["thinking_steps"] >= 4),
        ]:
            sub = hp[mask]
            n = len(sub)
            if n == 0:
                continue
            c = int(sub["ok_strict"].sum())
            cbw = n - c
            step_rows.append(
                {
                    "thinking_steps": label,
                    "count": n,
                    "correct": c,
                    "cbw": cbw,
                    "acc_pct": round(c / n * 100, 1),
                    "cbw_rate_pct": round(cbw / n * 100, 1),
                    "avg_tokens": round(sub["tokens"].mean(), 1),
                }
            )

        out[dataset] = {
            "run_dir": str(run_dir),
            "meta": {
                k: meta[k]
                for k in [
                    "script",
                    "dataset",
                    "threshold",
                    "policy",
                    "rep",
                    "af",
                    "max_judge_steps",
                    "af_reserve_tokens",
                    "af_max_tokens",
                ]
            },
            "overall": {
                "total": total_n,
                "strict_acc_pct": strict_acc,
                "avg_tokens": round(df["tokens"].mean(), 1),
                "total_tokens": total_tokens,
                "avg_thinking_steps": round(df["thinking_steps"].mean(), 2),
                "af_triggered": int(df["af_triggered"].sum()),
                "af_triggered_pct": round(df["af_triggered"].mean() * 100, 2),
                "af_acc_pct": round(af_all["ok_strict"].mean() * 100, 1)
                if len(af_all)
                else 0,
                "still_no_boxed": int((~df["has_boxed"]).sum()),
            },
            "branch": branch_rows,
            "too_long": tl_summary,
            "format": format_rows,
            "diag": diag,
            "cbw": {
                "high_prob_total": hp_n,
                "high_prob_acc_pct": round(hp["ok_strict"].mean() * 100, 1) if hp_n else 0,
                "cbw_count": len(hp_cbw),
                "cbw_rate_pct": round(len(hp_cbw) / hp_n * 100, 1) if hp_n else 0,
                "cbw_at_step_1": int((hp_cbw["thinking_steps"] == 1).sum()),
                "cbw_at_step_1_share_pct": round(
                    (hp_cbw["thinking_steps"] == 1).mean() * 100, 1
                )
                if len(hp_cbw)
                else 0,
                "avg_tokens_correct": round(hp_ok["tokens"].mean(), 1)
                if len(hp_ok)
                else None,
                "avg_tokens_cbw": round(hp_cbw["tokens"].mean(), 1)
                if len(hp_cbw)
                else None,
            },
            "cbw_by_steps": step_rows,
        }
        print("DONE", dataset, "n=", total_n, "acc=", strict_acc)

    out_path = DEER_ROOT / "eda" / "_stage1_dual_findings.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
