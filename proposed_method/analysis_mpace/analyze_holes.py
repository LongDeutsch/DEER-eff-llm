"""Temporary checks for the three proposed m_pace flow holes.

Reads existing proposed_method outputs. Does not change m_pace itself.
Hole 2 uses m_pace step_trace when present; otherwise m3 trial_answer_probs
as a same-model/same-dataset proxy for per-step probe confidence.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROPOSED = HERE.parent
ROOT = PROPOSED.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eda.analyze_res import is_correct, normalize_gold
from proposed_method.evaluate import grade_row
from proposed_method.run_io import read_jsonl

OUT_DIR = HERE / "outputs"
METHOD_OUT = PROPOSED / "outputs"
TRACE_OUT = HERE / "trace_outputs"
SETTINGS = (
    ("Qwen3-0.6B", "math"),
    ("Qwen3-0.6B", "gsm8k"),
    ("DeepSeek-R1-Distill-Qwen-1.5B", "math"),
    ("DeepSeek-R1-Distill-Qwen-1.5B", "gsm8k"),
)


def latest_run(model: str, dataset: str, mode: str) -> Path | None:
    runs = []
    for root in (TRACE_OUT, METHOD_OUT):
        base = root / model / dataset / mode
        if base.is_dir():
            runs.extend(p for p in base.iterdir() if (p / "results.jsonl").exists())
    if not runs:
        return None
    traced = [p for p in runs if _has_step_trace(p / "results.jsonl")]
    pool = traced or runs
    return max(pool, key=lambda p: (p / "results.jsonl").stat().st_mtime)


def _has_step_trace(path: Path) -> bool:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            return bool(row.get("step_trace"))
    return False


def exit_label(row: dict) -> str:
    if int(row.get("pace_commit_exit") or 0):
        return "commit"
    if int(row.get("pace_stall_exit") or 0):
        return "stall"
    if int(row.get("regular_end") or 0):
        return "regular"
    if int(row.get("too_long") or 0):
        return "too_long"
    return "other"


def oscillation_steps(trials: list[str]) -> int:
    seen: set[str] = set()
    prev = None
    n = 0
    for t in trials:
        if not t:
            continue
        if prev is not None and t != prev and t in seen:
            n += 1
        seen.add(t)
        prev = t
    return n


def first_repeat(trials: list[str]) -> str | None:
    for i in range(1, len(trials)):
        if trials[i] and trials[i] == trials[i - 1]:
            return trials[i]
    return None


def trial_ok(trial: str | None, gold, dataset: str) -> bool:
    if not trial:
        return False
    g = normalize_gold(gold)
    try:
        return bool(is_correct(trial, g, dataset=dataset, use_timeout=False))
    except Exception:
        return str(trial).strip() == str(g or "").strip()


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def pct(n, d):
    return 100.0 * n / d if d else 0.0


def hole1(rows, dataset):
    osc = []
    replay_progress_on_osc = 0
    osc_steps = 0
    for row in rows:
        trials = [t for t in (row.get("trial_answers") or []) if t]
        n_osc = oscillation_steps(trials)
        if n_osc or int(row.get("oscillation_hits") or 0) > 0:
            osc.append(row)
        # Proposed flow: any answer change counts as progress, so W stays 0.
        seen = set()
        prev = None
        for t in trials:
            if prev is not None and t != prev and t in seen:
                osc_steps += 1
                replay_progress_on_osc += 1
            seen.add(t)
            prev = t
    stalls = [r for r in rows if exit_label(r) == "stall"]
    return {
        "n": len(rows),
        "osc_traces": len(osc),
        "osc_pct": pct(len(osc), len(rows)),
        "osc_exits": dict(Counter(exit_label(r) for r in osc)),
        "osc_avg_think": mean([int(r.get("thinking_tokens") or 0) for r in osc]),
        "osc_avg_W": mean([float(r.get("W_k") or 0) for r in osc]),
        "osc_W0": sum(1 for r in osc if float(r.get("W_k") or 0) == 0),
        "stall_n": len(stalls),
        "stall_kinds": dict(Counter(r.get("pace_kind") or "none" for r in stalls)),
        "stall_with_osc": sum(1 for r in stalls if oscillation_steps(r.get("trial_answers") or [])),
        "replay_osc_steps": osc_steps,
        "replay_osc_steps_counted_as_progress": replay_progress_on_osc,
        "hole_confirmed": bool(osc) and all((r.get("pace_kind") or "") != "oscillation" for r in stalls),
    }


def hole3(rows, dataset):
    stalls = [r for r in rows if exit_label(r) == "stall"]
    graded = {g["index"]: g for g in (grade_row(r, dataset) for r in rows)}
    first_right = first_wrong = first_missing = 0
    lock_would_match_final_wrong = 0
    for row in stalls:
        ans = first_repeat(row.get("trial_answers") or [])
        if ans is None:
            first_missing += 1
            continue
        ok = trial_ok(ans, row.get("gold_answer"), dataset)
        first_right += int(ok)
        first_wrong += int(not ok)
        if (not ok) and (not graded[row["index"]]["ok"]):
            lock_would_match_final_wrong += 1
    cs = [float(r.get("pace_c_k") or 0) for r in stalls]
    return {
        "stall_n": len(stalls),
        "stall_acc": pct(sum(graded[r["index"]]["ok"] for r in stalls), len(stalls)),
        "stall_avg_c": mean(cs),
        "stall_c_lt_050": sum(1 for c in cs if c < 0.50),
        "stall_c_lt_080": sum(1 for c in cs if c < 0.80),
        "stall_c_lt_095": sum(1 for c in cs if c < 0.95),
        "first_repeat_right": first_right,
        "first_repeat_wrong": first_wrong,
        "first_repeat_missing": first_missing,
        "first_repeat_wrong_pct": pct(first_wrong, first_right + first_wrong),
        "risk_confirmed": bool(stalls) and first_wrong > first_right,
    }


def _delta_stats(pairs):
    if not pairs:
        return {"n": 0}
    deltas = [b - a for a, b in pairs]
    abs_d = [abs(x) for x in deltas]
    n = len(deltas)
    return {
        "n": n,
        "pct_any_rise": pct(sum(1 for x in deltas if x > 0), n),
        "pct_rise_gt_001": pct(sum(1 for x in deltas if x > 0.01), n),
        "pct_drop": pct(sum(1 for x in deltas if x < 0), n),
        "pct_abs_le_001": pct(sum(1 for x in abs_d if x <= 0.01), n),
        "pct_abs_le_0005": pct(sum(1 for x in abs_d if x <= 0.005), n),
        "median_abs_delta": sorted(abs_d)[n // 2],
        "mean_abs_delta": mean(abs_d),
    }


def hole2_from_pace_traces(rows):
    repeat_pairs = []
    change_pairs = []
    n_traced = 0
    for row in rows:
        trace = row.get("step_trace") or []
        if not trace:
            continue
        n_traced += 1
        prev_c = None
        prev_a = None
        for step in trace:
            c = step.get("c_k")
            a = step.get("trial_norm") or ""
            if c is None:
                continue
            c = float(c)
            if prev_c is not None:
                if a and prev_a and a == prev_a:
                    repeat_pairs.append((prev_c, c))
                elif a and prev_a and a != prev_a:
                    change_pairs.append((prev_c, c))
            prev_c, prev_a = c, a
    return {
        "source": "m_pace_step_trace",
        "n_traced": n_traced,
        "repeat": _delta_stats(repeat_pairs),
        "answer_changed": _delta_stats(change_pairs),
    }


def hole2_from_m3(model, dataset):
    run = latest_run(model, dataset, "m3")
    if run is None:
        return {"source": "missing_m3", "n_traced": 0}
    rows = read_jsonl(run / "results.jsonl")
    repeat_pairs = []
    change_pairs = []
    n_traced = 0
    for row in rows:
        probs = row.get("trial_answer_probs") or []
        if len(probs) < 2:
            continue
        n_traced += 1
        prev_c = None
        prev_a = None
        for item in probs:
            if item.get("prob") is None:
                continue
            c = float(item["prob"])
            a = item.get("trial_norm") or ""
            if prev_c is not None:
                if a and prev_a and a == prev_a:
                    repeat_pairs.append((prev_c, c))
                elif a and prev_a and a != prev_a:
                    change_pairs.append((prev_c, c))
            prev_c, prev_a = c, a
    return {
        "source": "m3_trial_answer_probs_proxy",
        "run_id": run.name,
        "n_traced": n_traced,
        "repeat": _delta_stats(repeat_pairs),
        "answer_changed": _delta_stats(change_pairs),
        "note": "m3 probe geomean includes the first token; m_pace skips it. Use only for jitter, not absolute c.",
    }


def hole2(model, dataset, pace_rows):
    if any(r.get("step_trace") for r in pace_rows):
        out = hole2_from_pace_traces(pace_rows)
    else:
        out = hole2_from_m3(model, dataset)
    repeat = out.get("repeat") or {}
    # Hole stays open until we see real per-step movement.
    out["measurable"] = bool(repeat.get("n"))
    out["any_rise_would_block_settle"] = bool(repeat.get("n")) and repeat.get("pct_any_rise", 0) >= 20
    return out


def analyze_setting(model, dataset):
    pace_run = latest_run(model, dataset, "m_pace")
    if pace_run is None:
        raise FileNotFoundError(f"missing m_pace output for {model} {dataset}")
    rows = read_jsonl(pace_run / "results.jsonl")
    return {
        "model": model,
        "dataset": dataset,
        "pace_run": pace_run.name,
        "n": len(rows),
        "has_pace_step_trace": any(r.get("step_trace") for r in rows),
        "hole1": hole1(rows, dataset),
        "hole2": hole2(model, dataset, rows),
        "hole3": hole3(rows, dataset),
    }


def render(report: dict) -> str:
    lines = ["m_pace proposed-flow hole check", ""]
    for item in report["settings"]:
        h1, h2, h3 = item["hole1"], item["hole2"], item["hole3"]
        lines.append("=" * 72)
        lines.append(f"{item['model']} | {item['dataset']} | run={item['pace_run']} | n={item['n']}")
        lines.append(
            f"HOLE1 osc={h1['osc_traces']} ({h1['osc_pct']:.1f}%) exits={h1['osc_exits']} "
            f"avg_think={h1['osc_avg_think']:.0f} W0={h1['osc_W0']} "
            f"stall_kinds={h1['stall_kinds']} confirmed={h1['hole_confirmed']}"
        )
        r = h2.get("repeat") or {}
        lines.append(
            f"HOLE2 source={h2.get('source')} traced={h2.get('n_traced')} "
            f"repeat_steps={r.get('n', 0)} any_rise={r.get('pct_any_rise', 0):.1f}% "
            f"rise>0.01={r.get('pct_rise_gt_001', 0):.1f}% abs<=0.01={r.get('pct_abs_le_001', 0):.1f}% "
            f"median|dc|={r.get('median_abs_delta', 0):.4f} measurable={h2.get('measurable')}"
        )
        lines.append(
            f"HOLE3 stall={h3['stall_n']} acc={h3['stall_acc']:.1f} avg_c={h3['stall_avg_c']:.3f} "
            f"c<0.95={h3['stall_c_lt_095']} first_repeat wrong/right="
            f"{h3['first_repeat_wrong']}/{h3['first_repeat_right']} "
            f"wrong_pct={h3['first_repeat_wrong_pct']:.1f} risk={h3['risk_confirmed']}"
        )
        lines.append("")
    lines.append("VERDICT")
    lines.append(report["verdict"])
    return "\n".join(lines) + "\n"


def verdict(settings):
    h1 = all(s["hole1"]["hole_confirmed"] for s in settings)
    h3 = all(s["hole3"]["risk_confirmed"] for s in settings)
    pace_trace = all(s["has_pace_step_trace"] for s in settings)
    h2_meas = all(s["hole2"].get("measurable") for s in settings)
    parts = [
        f"Hole1 oscillation-as-progress: {'CONFIRMED' if h1 else 'NOT UNIFORM'} on current m_pace outputs.",
        (
            "Hole2 confidence jitter: measured on m_pace step_trace."
            if pace_trace
            else "Hole2 confidence jitter: m_pace has no step_trace; used m3 proxy. Re-run collect_traces.bat for a direct check."
        ),
        f"Hole2 measurable: {h2_meas}.",
        f"Hole3 low-confidence stable wrong repeats: {'RISK CONFIRMED' if h3 else 'NOT UNIFORM'} on stall traces.",
    ]
    return " ".join(parts)


def self_check():
    assert oscillation_steps(["5", "6", "5", "6"]) == 2
    assert oscillation_steps(["1", "1", "1"]) == 0
    assert first_repeat(["a", "b", "b"]) == "b"
    stats = _delta_stats([(0.90, 0.91), (0.91, 0.90)])
    assert stats["n"] == 2
    assert abs(stats["pct_any_rise"] - 50.0) < 1e-9


def main():
    self_check()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    settings = [analyze_setting(model, dataset) for model, dataset in SETTINGS]
    report = {"settings": settings, "verdict": verdict(settings)}
    (OUT_DIR / "hole_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    text = render(report)
    (OUT_DIR / "hole_report.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
