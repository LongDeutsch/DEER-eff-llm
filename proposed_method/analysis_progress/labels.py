"""Label trial-answer traces as progress vs answer flipping. CPU only."""

from __future__ import annotations

from pathlib import Path

from eda.analyze_res import is_correct, normalize_gold
from proposed_method.detectors import compute_trial_stagnation
from proposed_method.evaluate import grade_row
from proposed_method.run_io import read_jsonl

EARLY_FLAGS = {
    "m2": ("novelty_exit", "stagnation_fold", "low_fold"),
    "m3": ("oscillation_exit", "repetition_exit", "stagnation_fold", "low_fold"),
    "m5": ("tecd_churning_exit", "tecd_loop_collapse_exit"),
    "m_pace": ("pace_commit_exit", "pace_stall_exit"),
    "m_pace_opt": ("pace_commit_exit", "pace_stall_exit"),
}


def latest_results(root: Path, model: str, dataset: str, mode: str) -> Path | None:
    base = Path(root) / model / dataset / mode
    if not base.is_dir():
        return None
    runs = [p for p in base.iterdir() if (p / "results.jsonl").exists()]
    if not runs:
        return None
    return max(runs, key=lambda p: (p / "results.jsonl").stat().st_mtime) / "results.jsonl"


def trial_ok(trial: str, gold, dataset: str) -> bool:
    if not trial:
        return False
    g = normalize_gold(gold)
    try:
        return bool(is_correct(trial, g, dataset=dataset, use_timeout=False))
    except Exception:
        return str(trial).strip() == str(g or "").strip()


def is_early_stop(row: dict, mode: str) -> bool:
    return any(int(row.get(flag) or 0) for flag in EARLY_FLAGS.get(mode, ()))


def label_trace(trials, gold, dataset: str) -> dict:
    trials = [t for t in (trials or []) if t]
    steps = []
    hist: list[str] = []
    prev_ok = None
    for i, trial in enumerate(trials):
        ok = trial_ok(trial, gold, dataset)
        _w, kind = compute_trial_stagnation(trial, hist)
        if i == 0:
            event = "first_correct" if ok else "first_wrong"
        elif prev_ok is False and ok:
            event = "recover"
        elif prev_ok is True and not ok:
            event = "leave_correct"
        elif kind == "oscillation":
            event = "oscillate_correct" if ok else "oscillate_wrong"
        elif kind == "repetition":
            event = "repeat_correct" if ok else "repeat_wrong"
        elif ok:
            event = "new_correct"
        else:
            event = "new_wrong"
        steps.append({"k": i + 1, "trial": trial, "ok": ok, "kind": kind, "event": event})
        hist.append(trial)
        prev_ok = ok

    n = len(steps)
    n_ok = sum(int(s["ok"]) for s in steps)
    n_unique = len({s["trial"] for s in steps})
    last_ok = bool(steps[-1]["ok"]) if steps else False
    ever_ok = n_ok > 0
    has_osc = any(s["kind"] == "oscillation" for s in steps)
    has_recover = any(s["event"] == "recover" for s in steps)
    has_leave = any(s["event"] == "leave_correct" for s in steps)

    if n == 0:
        pattern = "no_trial"
    elif n_unique == 1 and last_ok:
        pattern = "lock_correct"
    elif n_unique == 1 and not last_ok:
        pattern = "lock_wrong"
    elif last_ok and has_recover:
        pattern = "recovered"
    elif last_ok:
        pattern = "ended_correct"
    elif has_leave:
        pattern = "left_correct"
    elif n_unique > 1 and not ever_ok:
        pattern = "flip_wrong"
    else:
        pattern = "other"

    return {
        "n_trials": n,
        "n_unique": n_unique,
        "n_ok": n_ok,
        "last_ok": last_ok,
        "ever_ok": ever_ok,
        "has_oscillation": has_osc,
        "has_recover": has_recover,
        "has_leave_correct": has_leave,
        "pattern": pattern,
        "progress": pattern in {"lock_correct", "recovered", "ended_correct"},
        "flip_only": pattern == "flip_wrong",
        "steps": steps,
        "trial_seq": " → ".join(trials),
    }


def load_m2_trials(path: Path) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    if path is None or not Path(path).exists():
        return out
    for row in read_jsonl(path):
        if "index" in row:
            out[int(row["index"])] = list(row.get("trial_answers") or [])
    return out


def analyze_mode(rows, m0_rows, dataset: str, mode: str, m2_trials=None) -> list[dict]:
    m0_by = {r.get("index"): r for r in m0_rows}
    m2_trials = m2_trials or {}
    packed = []
    for row in rows:
        idx = row.get("index")
        trials = row.get("trial_answers") or []
        if mode == "m2":
            trials = m2_trials.get(idx, trials)
        lab = label_trace(trials, row.get("gold_answer"), dataset)
        graded = grade_row(row, dataset)
        m0 = m0_by.get(idx)
        m0_g = grade_row(m0, dataset) if m0 else None
        early = is_early_stop(row, mode)
        cut_progress = bool(early and m0_g and (not graded["ok"]) and m0_g["ok"])
        good_stop = bool(early and graded["ok"] and m0_g and (not m0_g["ok"] or m0_g["total_tokens"] > graded["total_tokens"]))
        packed.append(
            {
                "index": idx,
                "mode": mode,
                "early_stop": int(early),
                "method_ok": int(graded["ok"]),
                "m0_ok": int(m0_g["ok"]) if m0_g else None,
                "method_tokens": graded["total_tokens"],
                "m0_tokens": m0_g["total_tokens"] if m0_g else None,
                "cut_progress": int(cut_progress),
                "good_stop": int(good_stop),
                **{k: lab[k] for k in lab if k != "steps"},
                "steps": lab["steps"],
            }
        )
    return packed


def summarize_analysis(rows: list[dict]) -> dict:
    n = len(rows)
    with_trial = [r for r in rows if r["n_trials"] > 0]
    early = [r for r in rows if r["early_stop"]]
    patterns = {}
    for r in with_trial:
        patterns[r["pattern"]] = patterns.get(r["pattern"], 0) + 1
    early_with = [r for r in early if r["n_trials"] > 0]
    return {
        "n": n,
        "n_with_trial": len(with_trial),
        "trial_coverage_pct": (100.0 * len(with_trial) / n) if n else 0.0,
        "n_early_stop": len(early),
        "progress_pct": (100.0 * sum(r["progress"] for r in with_trial) / len(with_trial)) if with_trial else 0.0,
        "flip_only_pct": (100.0 * sum(r["flip_only"] for r in with_trial) / len(with_trial)) if with_trial else 0.0,
        "oscillation_pct": (100.0 * sum(r["has_oscillation"] for r in with_trial) / len(with_trial)) if with_trial else 0.0,
        "early_last_trial_correct_pct": (
            100.0 * sum(r["last_ok"] for r in early_with) / len(early_with) if early_with else 0.0
        ),
        "early_flip_only_pct": (
            100.0 * sum(r["flip_only"] for r in early_with) / len(early_with) if early_with else 0.0
        ),
        "cut_progress_n": sum(r["cut_progress"] for r in rows),
        "cut_progress_among_early_pct": (
            100.0 * sum(r["cut_progress"] for r in early) / len(early) if early else 0.0
        ),
        "patterns": patterns,
    }
