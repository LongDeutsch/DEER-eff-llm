"""Offline conformal calibration from a recorded prob_trace jsonl. CPU only."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eda.analyze_res import extract_answer, infer_dataset, is_correct, normalize_gold
from utils.exit_guards import close_unbalanced_boxed_tail

from conformal_pacing import calibrate_conformal_thresholds


def format_trial_boxed(trial_text):
    """Wrap a prob-check completion as ``\\boxed{...}`` without doubling the brace.

    DEER's answer prompt ends at ``\\boxed``, so ``trial_text`` usually already
    starts with ``{``. ``close_unbalanced_boxed_tail`` sees the text after that
    opening brace and appends any missing ``}``.
    """
    text = (trial_text or "").strip()
    if not text:
        return ""
    tail = close_unbalanced_boxed_tail(text[1:] if text.startswith("{") else text)
    if not tail:
        return ""
    return "\\boxed{" + tail


def _grade(pred_text, gold, dataset):
    pred = extract_answer(pred_text or "")
    try:
        return bool(is_correct(pred, gold, dataset=dataset, use_timeout=False))
    except Exception:
        return False


def load_traces(trace_path, dataset):
    rows = []
    with open(trace_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    meta_path = Path(trace_path).with_name("metadata.json")
    split = None
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        split = meta.get("split") or (meta.get("rq3") or {}).get("split")
    if split is not None and str(split).lower() == "test":
        raise SystemExit(f"Refusing to calibrate on the test split ({meta_path}).")
    for row in rows:
        if str(row.get("split", "")).lower() == "test":
            raise SystemExit("Refusing to calibrate: a row is marked split=test.")

    traces = []
    for row in rows:
        responses = row.get("generated_responses") or [""]
        gold = normalize_gold(row.get("gold_answer", ""))
        y_full = int(_grade(responses[0], gold, dataset))
        steps = []
        for item in row.get("prob_trace") or []:
            boxed = format_trial_boxed(item.get("trial_text", ""))
            steps.append(
                {
                    "thinking_tokens": item.get("thinking_tokens", 0),
                    "pred_prob": item.get("pred_prob", 0.0),
                    "y_trial": int(_grade(boxed, gold, dataset)) if boxed else 0,
                }
            )
        traces.append({"y_full": y_full, "steps": steps})
    return traces


def parse_args():
    parser = argparse.ArgumentParser(description="Calibrate two-threshold conformal pacing.")
    parser.add_argument("--trace_path", type=str, required=True)
    parser.add_argument(
        "--output_config",
        type=str,
        default="./rq3_calibration_only/conformal_params.json",
    )
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--eps_plus", type=float, default=0.03)
    parser.add_argument("--eps_minus", type=float, default=0.02)
    parser.add_argument("--t_ref", type=int, default=2000)
    parser.add_argument("--beta", type=float, default=1.5)
    parser.add_argument("--grid_step", type=float, default=0.005)
    parser.add_argument("--delta_margin", type=float, default=0.20, help="Minimum gap λ_+ - λ_low")
    parser.add_argument("--lambda_low_max", type=float, default=0.65, help="Hard cap on λ_low")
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
        t_ref=args.t_ref,
        beta=args.beta,
        grid_step=args.grid_step,
        delta_margin=args.delta_margin,
        lambda_low_max=args.lambda_low_max,
    )
    labels = (
        ("n_calib", result["n_calib"]),
        ("dataset", dataset),
        ("lambda_plus", result["lambda_plus"]),
        ("lambda_low", result["lambda_low"]),
        ("t_ref", result["t_ref"]),
        ("beta", result["beta"]),
        ("eps_plus", result["eps_plus"]),
        ("eps_minus", result["eps_minus"]),
        ("delta_margin", result["delta_margin"]),
        ("lambda_low_max", result["lambda_low_max"]),
        ("calib_risk_plus", result["calib_risk_plus"]),
        ("calib_risk_minus", result["calib_risk_minus"]),
        ("est_token_savings", result["est_token_savings"]),
    )
    width = max(len(name) for name, _ in labels)
    print("Conformal calibration")
    for name, value in labels:
        print(f"  {name:<{width}}  {value}")

    out = Path(args.output_config)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
