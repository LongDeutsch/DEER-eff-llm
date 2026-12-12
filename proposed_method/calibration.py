"""Offline W_ref + CRC calibration. CPU only. Refuses test splits."""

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

from proposed_method.detectors import format_trial_boxed


def _grid(start, stop, step):
    if step <= 0:
        raise ValueError("grid_step must be positive")
    n_steps = int(round((stop - start) / step))
    if n_steps < 0:
        return []
    return [round(start + i * step, 10) for i in range(n_steps + 1)]


def _steps(trace):
    if "steps" in trace:
        return trace["steps"]
    return trace.get("prob_trace") or trace.get("step_trace") or []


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


def estimate_w_ref(traces, floor=300.0, p=90.0):
    """W_ref = max(floor, P_p(W) on fully-correct calibration traces)."""
    ws = []
    for trace in traces:
        if not trace.get("y_full"):
            continue
        steps = _steps(trace)
        if steps:
            last = steps[-1]
            ws.append(float(last.get("W_k", last.get("w_budget", 0.0)) or 0.0))
        else:
            ws.append(float(trace.get("W_k", 0.0) or 0.0))
    pctl = percentile(ws, p)
    return max(float(floor), pctl), pctl, len(ws)


def compute_lower_threshold(w_k, pred_prob, prev_prob, lambda_low, w_ref, beta):
    if prev_prob is not None and pred_prob <= prev_prob:
        psi = 1.0 + beta * (1.0 - pred_prob)
    else:
        psi = 1.0
    ratio = (w_k / w_ref) if w_ref else 1.0
    return lambda_low * min(1.0, ratio * psi)


def decide_corridor_exit(
    step_k, w_k, pred_prob, prev_prob, lambda_plus, lambda_low, w_ref, beta
):
    if pred_prob >= lambda_plus:
        return "high_prob"
    if step_k >= 2 and prev_prob is not None:
        lower = compute_lower_threshold(
            w_k, pred_prob, prev_prob, lambda_low, w_ref, beta
        )
        if pred_prob <= lower:
            return "stagnation_fold"
    return "continue"


def _crc_risk(losses):
    n = len(losses)
    return (sum(losses) + 1.0) / (n + 1.0)


def _loss_plus(trace, lambda_plus):
    if not trace.get("y_full"):
        return 0.0
    losses = [
        1.0 - float(step.get("y_trial", 0))
        for step in _steps(trace)
        if float(step.get("pred_prob", step.get("c_k", 0.0))) >= lambda_plus
    ]
    return max(losses) if losses else 0.0


def _loss_minus(trace, lambda_low, w_ref, beta):
    if not trace.get("y_full"):
        return 0.0
    losses = []
    prev = None
    for k, step in enumerate(_steps(trace), start=1):
        pred = float(step.get("pred_prob", step.get("c_k", 0.0)))
        w_k = float(step.get("W_k", 0.0) or 0.0)
        if k >= 2 and prev is not None:
            lower = compute_lower_threshold(w_k, pred, prev, lambda_low, w_ref, beta)
            if pred <= lower:
                losses.append(1.0 - float(step.get("y_trial", 0)))
        prev = pred
    return max(losses) if losses else 0.0


def _token_savings(traces, lambda_plus, lambda_low, w_ref, beta):
    if not traces:
        return 0.0
    saved = []
    for trace in traces:
        steps = _steps(trace)
        if not steps:
            saved.append(0.0)
            continue
        prev = None
        exit_tokens = None
        for k, step in enumerate(steps, start=1):
            decision = decide_corridor_exit(
                k,
                float(step.get("W_k", 0.0) or 0.0),
                float(step.get("pred_prob", step.get("c_k", 0.0))),
                prev,
                lambda_plus,
                lambda_low,
                w_ref,
                beta,
            )
            if decision != "continue":
                exit_tokens = float(step.get("thinking_tokens", 0) or 0.0)
                break
            prev = float(step.get("pred_prob", step.get("c_k", 0.0)))
        full_tokens = float(steps[-1].get("thinking_tokens", 0) or 0.0)
        if exit_tokens is None:
            exit_tokens = full_tokens
        saved.append(max(0.0, full_tokens - exit_tokens))
    return sum(saved) / len(saved)


def calibrate_conformal_thresholds(
    traces,
    eps_plus=0.03,
    eps_minus=0.02,
    w_ref=None,
    w_ref_floor=300,
    beta=1.5,
    grid_step=0.005,
    delta_margin=0.20,
    lambda_low_max=0.65,
):
    traces = list(traces)
    n = len(traces)
    auto_w_ref, w_p90, n_correct = estimate_w_ref(traces, floor=w_ref_floor)
    if w_ref is None:
        w_ref = auto_w_ref
    w_ref = float(w_ref)

    plus_grid = _grid(0.50, 1.0, grid_step)
    lambda_plus = None
    risk_plus = None
    for lam in plus_grid:
        risk = _crc_risk([_loss_plus(trace, lam) for trace in traces])
        if risk <= eps_plus:
            lambda_plus = lam
            risk_plus = risk
            break
    if lambda_plus is None:
        lambda_plus = 1.0
        risk_plus = _crc_risk([_loss_plus(trace, 1.0) for trace in traces])

    lambda_low = None
    risk_minus = None
    for lam in _grid(0.0, lambda_plus, grid_step):
        if lam >= lambda_plus - 1e-12:
            continue
        risk = _crc_risk([_loss_minus(trace, lam, w_ref, beta) for trace in traces])
        if risk <= eps_minus:
            lambda_low = lam
            risk_minus = risk
    if lambda_low is None:
        lambda_low = 0.0

    lambda_low = round(
        max(0.0, min(lambda_low, lambda_plus - delta_margin, lambda_low_max)),
        10,
    )
    risk_minus = _crc_risk([_loss_minus(trace, lambda_low, w_ref, beta) for trace in traces])

    return {
        "lambda_plus": lambda_plus,
        "lambda_low": lambda_low,
        "w_ref": w_ref,
        "w_ref_p90": w_p90,
        "w_ref_floor": w_ref_floor,
        "n_correct_for_w_ref": n_correct,
        "beta": beta,
        "eps_plus": eps_plus,
        "eps_minus": eps_minus,
        "delta_margin": delta_margin,
        "lambda_low_max": lambda_low_max,
        "n_calib": n,
        "calib_risk_plus": risk_plus,
        "calib_risk_minus": risk_minus,
        "est_token_savings": _token_savings(traces, lambda_plus, lambda_low, w_ref, beta),
    }


def _grade(pred_text, gold, dataset):
    pred = extract_answer(pred_text or "")
    try:
        return bool(is_correct(pred, gold, dataset=dataset, use_timeout=False))
    except Exception:
        return False


def _assert_not_test(trace_path, rows):
    meta_path = Path(trace_path).with_name("metadata.json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        split = str(meta.get("split") or "").lower()
        if split == "test":
            raise SystemExit(f"Refusing to calibrate on the test split ({meta_path}).")
    for row in rows:
        if str(row.get("split", "")).lower() == "test":
            raise SystemExit("Refusing to calibrate: a row is marked split=test.")


def load_traces(trace_path, dataset):
    rows = []
    with open(trace_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    _assert_not_test(trace_path, rows)

    traces = []
    for row in rows:
        responses = row.get("generated_responses") or [""]
        gold = normalize_gold(row.get("gold_answer", ""))
        y_full = int(_grade(responses[0], gold, dataset))
        steps = []
        for item in row.get("step_trace") or row.get("prob_trace") or []:
            boxed = format_trial_boxed(item.get("trial_text", ""))
            steps.append(
                {
                    "thinking_tokens": item.get("thinking_tokens", 0),
                    "pred_prob": item.get("pred_prob", item.get("c_k", 0.0)),
                    "c_k": item.get("c_k", item.get("pred_prob", 0.0)),
                    "W_k": item.get("W_k", 0.0),
                    "y_trial": int(_grade(boxed, gold, dataset)) if boxed else 0,
                }
            )
        traces.append({"y_full": y_full, "steps": steps, "W_k": row.get("W_k", 0.0)})
    return traces


def parse_args():
    parser = argparse.ArgumentParser(
        description="Calibrate W_ref and two-threshold CRC pacing (proposed_method)."
    )
    parser.add_argument("--trace_path", type=str, required=True)
    parser.add_argument("--output_config", type=str, default="")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--eps_plus", type=float, default=0.03)
    parser.add_argument("--eps_minus", type=float, default=0.02)
    parser.add_argument("--w_ref", type=float, default=None)
    parser.add_argument("--w_ref_floor", type=int, default=300)
    parser.add_argument("--beta", type=float, default=1.5)
    parser.add_argument("--grid_step", type=float, default=0.005)
    parser.add_argument("--delta_margin", type=float, default=0.20)
    parser.add_argument("--lambda_low_max", type=float, default=0.65)
    return parser.parse_args()


def main():
    args = parse_args()
    trace_path = Path(args.trace_path)
    if not trace_path.exists():
        raise SystemExit(f"Trace file not found: {trace_path}")
    dataset = infer_dataset(trace_path, args.dataset)
    traces = load_traces(trace_path, dataset)
    if not traces:
        raise SystemExit(f"No rows in {trace_path}")

    result = calibrate_conformal_thresholds(
        traces,
        eps_plus=args.eps_plus,
        eps_minus=args.eps_minus,
        w_ref=args.w_ref,
        w_ref_floor=args.w_ref_floor,
        beta=args.beta,
        grid_step=args.grid_step,
        delta_margin=args.delta_margin,
        lambda_low_max=args.lambda_low_max,
    )
    result["dataset"] = dataset
    width = max(len(k) for k in result)
    print("Proposed-method conformal calibration")
    for name, value in result.items():
        print(f"  {name:<{width}}  {value}")

    out = Path(args.output_config) if args.output_config else trace_path.with_name("conformal_params.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
