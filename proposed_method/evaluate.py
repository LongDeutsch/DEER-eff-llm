"""Paired 4-axis evaluation of a method run against vanilla M0."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eda.analyze_res import extract_answer, infer_dataset, is_correct, normalize_gold
from proposed_method.run_io import read_jsonl
from utils.exit_guards import has_complete_boxed

EXIT_FLAGS = (
    "regular_end",
    "verbatim_loop_exit",
    "novelty_exit",
    "oscillation_exit",
    "repetition_exit",
    "high_prob",
    "stagnation_fold",
    "low_fold",
    "tecd_churning_exit",
    "tecd_loop_collapse_exit",
    "tecd_budget_cap",
    "pace_commit_exit",
    "pace_stall_exit",
    "certaindex_exit",
    "too_long",
    "af_triggered",
)


def percentile(values, p):
    if not values:
        return 0.0
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    rank = (len(xs) - 1) * (p / 100.0)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return xs[lo]
    return xs[lo] * (hi - rank) + xs[hi] * (rank - lo)


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def n_tokens(text, tokenizer):
    if not text:
        return 0
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False))
    return len(text.split())


def grade_row(row, dataset, tokenizer=None):
    resp = ""
    if row.get("generated_responses"):
        resp = row["generated_responses"][0] or ""
    gold = normalize_gold(row.get("gold_answer", ""))
    pred = extract_answer(resp)
    ok = bool(is_correct(pred, gold, dataset=dataset, use_timeout=False)) if pred else False
    boxed = has_complete_boxed(resp)
    think_n = row.get("thinking_tokens")
    ans_n = row.get("answer_tokens")
    probe_n = int(row.get("probe_tokens") or 0)
    total_n = row.get("total_tokens")
    if think_n is None or ans_n is None or total_n is None:
        think, ans = (resp, "")
        if "</think>" in resp:
            think, ans = resp.rsplit("</think>", 1)
        think_n = n_tokens(think, tokenizer)
        ans_n = n_tokens(ans, tokenizer)
        total_n = think_n + ans_n + probe_n
    return {
        "index": row.get("index"),
        "ok": ok,
        "boxed": boxed,
        "thinking_tokens": int(think_n or 0),
        "answer_tokens": int(ans_n or 0),
        "probe_tokens": probe_n,
        "total_tokens": int(total_n or 0),
        "af_triggered": int(row.get("af_triggered") or 0),
        "too_long": int(row.get("too_long") or 0),
        "flags": {name: int(row.get(name) or 0) for name in EXIT_FLAGS},
        "W_k": float(row.get("W_k") or 0.0),
        "pred": pred,
    }


def mcnemar_p(b, c):
    """Two-sided mid-p McNemar using binomial tail; b,c = discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # exact binomial two-sided
    p = 0.0
    for i in range(0, k + 1):
        p += math.comb(n, i)
    p = 2.0 * p / (2 ** n)
    return min(1.0, p)


def load_meta(results_path: Path):
    meta_path = results_path.with_name("metadata.json")
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    return {}


def summarize(graded):
    n = len(graded)
    correct = sum(g["ok"] for g in graded)
    boxed = sum(g["boxed"] for g in graded)
    af = [g for g in graded if g["af_triggered"]]
    totals = [g["total_tokens"] for g in graded]
    thinks = [g["thinking_tokens"] for g in graded]
    answers = [g["answer_tokens"] for g in graded]
    probes = [g["probe_tokens"] for g in graded]
    by_flag = {}
    for name in EXIT_FLAGS:
        subset = [g for g in graded if g["flags"].get(name)]
        by_flag[name] = {
            "count": len(subset),
            "pct": (len(subset) / n * 100.0) if n else 0.0,
            "correct": sum(g["ok"] for g in subset),
            "acc": (sum(g["ok"] for g in subset) / len(subset) * 100.0) if subset else 0.0,
        }
    return {
        "n": n,
        "correct": correct,
        "strict_acc": (correct / n * 100.0) if n else 0.0,
        "boxed_rate": (boxed / n * 100.0) if n else 0.0,
        "af_count": len(af),
        "af_recovery_acc": (sum(g["ok"] for g in af) / len(af) * 100.0) if af else 0.0,
        "avg_thinking_tokens": mean(thinks),
        "avg_answer_tokens": mean(answers),
        "avg_probe_tokens": mean(probes),
        "avg_total_tokens": mean(totals),
        "p50_total_tokens": percentile(totals, 50),
        "p90_total_tokens": percentile(totals, 90),
        "p95_total_tokens": percentile(totals, 95),
        "p99_total_tokens": percentile(totals, 99),
        "probe_overhead_ratio": (mean(probes) / mean(totals)) if mean(totals) else 0.0,
        "ceiling_hit_rate": (sum(g["too_long"] for g in graded) / n * 100.0) if n else 0.0,
        "by_flag": by_flag,
        "acc_per_1k_tokens": (
            (correct / n * 100.0) / (mean(totals) / 1000.0) if n and mean(totals) else 0.0
        ),
    }


def pair_compare(method_g, base_g):
    by_m = {g["index"]: g for g in method_g}
    by_b = {g["index"]: g for g in base_g}
    keys = sorted(set(by_m) & set(by_b), key=lambda x: (x is None, x))
    rr = rw = wr = ww = 0
    early = 0
    precise = 0
    for idx in keys:
        m, b = by_m[idx], by_b[idx]
        if m["ok"] and b["ok"]:
            rr += 1
        elif (not m["ok"]) and b["ok"]:
            rw += 1
        elif m["ok"] and (not b["ok"]):
            wr += 1
        else:
            ww += 1
        early_stop = any(
            m["flags"].get(name)
            for name in (
                "verbatim_loop_exit",
                "novelty_exit",
                "oscillation_exit",
                "repetition_exit",
                "high_prob",
                "stagnation_fold",
                "low_fold",
                "tecd_churning_exit",
                "tecd_loop_collapse_exit",
                "pace_commit_exit",
                "pace_stall_exit",
                "certaindex_exit",
            )
        )
        if early_stop:
            early += 1
            same_ans = (m.get("pred") or "") == (b.get("pred") or "")
            if (not b["ok"]) or b["too_long"] or (same_ans and b["total_tokens"] >= 2 * max(1, m["total_tokens"])):
                precise += 1
    n_base_right = rr + rw
    n_base_wrong = wr + ww
    n = len(keys)
    m_acc = (rr + wr) / n * 100.0 if n else 0.0
    b_acc = (rr + rw) / n * 100.0 if n else 0.0
    m_tok = mean([by_m[i]["total_tokens"] for i in keys])
    b_tok = mean([by_b[i]["total_tokens"] for i in keys])
    cr = (1.0 - m_tok / b_tok) if b_tok else 0.0
    delta = m_acc - b_acc
    return {
        "n_paired": n,
        "both_right": rr,
        "right_to_wrong": rw,
        "wrong_to_right": wr,
        "both_wrong": ww,
        "regret": (rw / n_base_right) if n_base_right else 0.0,
        "rescue": (wr / n_base_wrong) if n_base_wrong else 0.0,
        "mcnemar_p": mcnemar_p(rw, wr),
        "delta_acc_pp": delta,
        "token_compression_ratio": cr,
        "pareto_ok_1pp": bool(delta >= -1.0),
        "trigger_precision": (precise / early) if early else 0.0,
        "early_stop_n": early,
        "method_acc_paired": m_acc,
        "baseline_acc_paired": b_acc,
        "method_avg_tokens_paired": m_tok,
        "baseline_avg_tokens_paired": b_tok,
    }


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate proposed_method results vs M0.")
    p.add_argument("--method_results", type=Path, required=True)
    p.add_argument("--baseline_results", type=Path, default=None)
    p.add_argument("--baseline_af_results", type=Path, default=None)
    p.add_argument("--dataset", type=str, default=None)
    p.add_argument("--tokenizer", type=str, default=None)
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    method_path = args.method_results.resolve()
    dataset = infer_dataset(method_path, args.dataset)
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    method_rows = read_jsonl(method_path)
    method_g = [grade_row(r, dataset, tokenizer) for r in method_rows]
    method_sum = summarize(method_g)
    method_meta = load_meta(method_path)

    report = {
        "dataset": dataset,
        "method_meta": {
            "mode": method_meta.get("mode"),
            "model": method_meta.get("model"),
            "split": method_meta.get("split"),
            "seed": method_meta.get("seed"),
            "run_id": method_meta.get("run_id"),
            "path": str(method_path),
        },
        "method": method_sum,
    }

    if args.baseline_results:
        base_rows = read_jsonl(args.baseline_results)
        base_g = [grade_row(r, dataset, tokenizer) for r in base_rows]
        report["baseline_m0"] = summarize(base_g)
        report["vs_m0"] = pair_compare(method_g, base_g)
        report["method"]["delta_acc_vs_m0"] = report["vs_m0"]["delta_acc_pp"]
        report["method"]["token_compression_ratio"] = report["vs_m0"]["token_compression_ratio"]

    if args.baseline_af_results:
        af_rows = read_jsonl(args.baseline_af_results)
        af_g = [grade_row(r, dataset, tokenizer) for r in af_rows]
        report["baseline_m0_af"] = summarize(af_g)
        vs_af = pair_compare(method_g, af_g)
        report["vs_m0_af"] = vs_af
        report["method"]["delta_acc_vs_m0_af"] = vs_af["delta_acc_pp"]

    print(f"dataset={dataset}  n={method_sum['n']}  mode={report['method_meta']['mode']}")
    print(f"strict_acc={method_sum['strict_acc']:.2f}%  boxed={method_sum['boxed_rate']:.1f}%")
    print(
        f"tokens avg={method_sum['avg_total_tokens']:.1f}  "
        f"p95={method_sum['p95_total_tokens']:.1f}  probe={method_sum['avg_probe_tokens']:.1f}"
    )
    if "vs_m0" in report:
        v = report["vs_m0"]
        print(
            f"vs M0: dAcc={v['delta_acc_pp']:+.2f}pp  CR={v['token_compression_ratio']:.3f}  "
            f"regret={v['regret']:.3f}  rescue={v['rescue']:.3f}  McNemar p={v['mcnemar_p']:.4f}"
        )
        print(f"trigger precision={v['trigger_precision']:.3f}  pareto_1pp={v['pareto_ok_1pp']}")
    print("exit mix:")
    for name, row in method_sum["by_flag"].items():
        if row["count"]:
            print(f"  {name:20s} {row['count']:5d} ({row['pct']:5.1f}%) acc={row['acc']:.1f}%")

    out = args.output or method_path.with_name("eval_summary.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
