"""Checks for the two-threshold conformal pacing math and the calib script."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from conformal_pacing import (
    _grid,
    _loss_minus,
    _loss_plus,
    calibrate_conformal_thresholds,
    compute_lower_threshold,
    decide_corridor_exit,
)


def test_lower_threshold():
    # pred <= prev: ψ = 1 + 1.5 * (1 - 0.4) = 1.9
    # scale = min(1, 1000/2000 * 1.9) = 0.95 → 0.5 * 0.95
    accelerated = compute_lower_threshold(1000, 0.4, 0.8, 0.5, 2000, 1.5)
    assert abs(accelerated - 0.475) < 1e-12, accelerated

    # pred > prev: ψ = 1, scale = min(1, 0.5) = 0.5 → 0.25
    flat = compute_lower_threshold(1000, 0.9, 0.4, 0.5, 2000, 1.5)
    assert abs(flat - 0.25) < 1e-12, flat

    # equal confidence still accelerates (c_k <= c_{k-1})
    tied = compute_lower_threshold(2000, 0.4, 0.4, 0.5, 2000, 1.5)
    assert abs(tied - 0.5) < 1e-12, tied


def test_decide():
    assert decide_corridor_exit(1, 10, 0.95, None, 0.95, 0.5, 2000, 1.5) == "high_prob"
    assert decide_corridor_exit(1, 99999, 0.0, None, 0.99, 1.0, 2000, 1.5) == "continue"
    assert decide_corridor_exit(2, 2000, 0.1, 0.8, 0.95, 0.5, 2000, 1.5) == "low_fold"
    assert decide_corridor_exit(2, 2000, 0.6, 0.8, 0.95, 0.5, 2000, 1.5) == "continue"
    # accept wins when both edges would match
    assert decide_corridor_exit(2, 2000, 0.2, 0.9, 0.1, 0.9, 2000, 1.5) == "high_prob"


def test_psi_changes_lower_loss():
    # t=1000 < T_ref, confidence fell, trial is wrong.
    # ψ=1.9 → λ_-(0.5)=0.475, so c=0.4 is inside the fold and the loss is 1.
    # ψ=1 would give λ_-=0.25 and the loss would stay 0.
    trace = {
        "y_full": 1,
        "steps": [
            {"thinking_tokens": 100, "pred_prob": 0.8, "y_trial": 1},
            {"thinking_tokens": 1000, "pred_prob": 0.4, "y_trial": 0},
        ],
    }
    assert _loss_minus(trace, 0.5, 2000, 1.5) == 1.0
    assert _loss_minus(trace, 0.4, 2000, 1.5) == 0.0


def test_exact_solution_and_savings():
    # One wrong full-correct trace. L+ drops to 0 only for λ+ > 0.90.
    # With grid 0.005 the inf on the grid is 0.905.
    # L- becomes 1 once λ_low >= 0.90 (k=3 trial is wrong, t = T_ref so ψ does not
    # lift λ- above λ_low). Largest feasible grid point below 0.905 is 0.895.
    censored = {
        "y_full": 1,
        "steps": [
            {"thinking_tokens": 2000, "pred_prob": 0.70, "y_trial": 0},
            {"thinking_tokens": 2000, "pred_prob": 0.40, "y_trial": 1},
            {"thinking_tokens": 2000, "pred_prob": 0.90, "y_trial": 0},
        ],
    }
    # Early correct trial, so the fitted corridor exits at the first check.
    early = {
        "y_full": 1,
        "steps": [
            {"thinking_tokens": 100, "pred_prob": 0.99, "y_trial": 1},
            {"thinking_tokens": 5000, "pred_prob": 0.99, "y_trial": 1},
        ],
    }
    # y_full = 0 never contributes loss.
    wrong_full = {
        "y_full": 0,
        "steps": [
            {"thinking_tokens": 100, "pred_prob": 0.99, "y_trial": 0},
            {"thinking_tokens": 100, "pred_prob": 0.1, "y_trial": 0},
        ],
    }

    bare = dict(delta_margin=0.0, lambda_low_max=1.0)
    fitted = calibrate_conformal_thresholds(
        [censored], eps_plus=0.6, eps_minus=0.6, t_ref=2000, beta=1.5, grid_step=0.005, **bare
    )
    assert fitted["lambda_plus"] == 0.905, fitted
    assert fitted["lambda_low"] == 0.895, fitted
    assert abs(fitted["calib_risk_plus"] - 0.5) < 1e-12
    assert abs(fitted["calib_risk_minus"] - 0.5) < 1e-12
    assert fitted["est_token_savings"] == 0.0
    assert fitted["n_calib"] == 1

    saved = calibrate_conformal_thresholds(
        [early, wrong_full],
        eps_plus=0.6,
        eps_minus=0.6,
        t_ref=2000,
        beta=1.5,
        grid_step=0.005,
        **bare,
    )
    # Both traces have L=0 everywhere, so the inf is the left edge of the grid.
    # 1/(2+1) = 0.333... <= 0.6. Mean savings: early exits at t=100 (save 4900),
    # wrong_full never clears λ+=0.50 on a later step... c0=0.99 exits immediately, save 0.
    assert saved["lambda_plus"] == 0.5, saved
    assert saved["lambda_low"] == 0.495, saved
    assert abs(saved["est_token_savings"] - 2450.0) < 1e-9, saved


def test_monotone_and_fallback():
    trace = {
        "y_full": 1,
        "steps": [
            {"thinking_tokens": 400 * k, "pred_prob": round(0.95 - 0.1 * k, 2), "y_trial": int(k == 5)}
            for k in range(1, 6)
        ],
    }
    prev_plus = None
    prev_minus = None
    for lam in _grid(0.50, 1.0, 0.05):
        plus = _loss_plus(trace, lam)
        minus = _loss_minus(trace, lam if lam < 1 else 0.99, 2000, 1.5)
        if prev_plus is not None:
            assert plus <= prev_plus + 1e-12
        prev_plus = plus
        if lam < 1:
            if prev_minus is not None:
                assert minus + 1e-12 >= prev_minus
            prev_minus = minus

    fallen = calibrate_conformal_thresholds(
        [trace], eps_plus=0.01, eps_minus=0.01, t_ref=2000, beta=1.5, grid_step=0.005
    )
    # 1/(n+1) = 0.5 already exceeds 0.01, so both edges fall back.
    assert fallen["lambda_plus"] == 1.0
    assert fallen["lambda_low"] == 0.0


def test_corridor_margin():
    # Highest wrong trial is c=0.815, so CRC picks λ+=0.82 and λ_low=0.815.
    # min(0.815, 0.82 - 0.20, 0.65) = 0.62.
    trace = {
        "y_full": 1,
        "steps": [
            {"thinking_tokens": 2000, "pred_prob": 0.815, "y_trial": 0},
            {"thinking_tokens": 2000, "pred_prob": 0.10, "y_trial": 1},
        ],
    }
    fitted = calibrate_conformal_thresholds(
        [trace], eps_plus=0.6, eps_minus=0.6, t_ref=2000, beta=1.5, grid_step=0.005
    )
    assert fitted["lambda_plus"] == 0.82, fitted
    assert fitted["lambda_low"] == 0.62, fitted
    assert fitted["calib_risk_minus"] <= 0.6


def test_mock_calibrate_script():
    from calibrate_conformal import format_trial_boxed

    assert format_trial_boxed("{42}") == "\\boxed{42}"
    assert format_trial_boxed("42") == "\\boxed{42}"
    assert format_trial_boxed(r"{\frac{1}{2}}") == r"\boxed{\frac{1}{2}}"
    assert format_trial_boxed("{42") == "\\boxed{42}"

    script = Path(__file__).resolve().parent / "calibrate_conformal.py"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        trace = tmp / "results.jsonl"
        out = tmp / "conformal_params.json"
        row = {
            "index": 0,
            "gold_answer": "42",
            "generated_responses": ["work\n</think>\n\n\\boxed{42}"],
            "prob_trace": [
                {"step": 1, "thinking_tokens": 10, "pred_prob": 0.4, "trial_text": "{7}"},
                {"step": 2, "thinking_tokens": 30, "pred_prob": 0.2, "trial_text": "{42}"},
            ],
        }
        trace.write_text(json.dumps(row) + "\n", encoding="utf-8")
        subprocess.check_call(
            [
                sys.executable,
                str(script),
                "--trace_path",
                str(trace),
                "--output_config",
                str(out),
                "--dataset",
                "math",
            ],
            cwd=str(script.parent.parent),
        )
        saved = json.loads(out.read_text(encoding="utf-8"))
        assert saved["n_calib"] == 1
        assert saved["lambda_plus"] == 1.0
        assert saved["lambda_low"] == 0.0
        assert "calib_risk_plus" in saved

        leaked = tmp / "leaked"
        leaked.mkdir()
        (leaked / "results.jsonl").write_text(trace.read_text(encoding="utf-8"), encoding="utf-8")
        (leaked / "metadata.json").write_text(json.dumps({"split": "test"}) + "\n", encoding="utf-8")
        blocked = subprocess.run(
            [
                sys.executable,
                str(script),
                "--trace_path",
                str(leaked / "results.jsonl"),
                "--output_config",
                str(tmp / "should_not_write.json"),
            ],
            cwd=str(script.parent.parent),
            capture_output=True,
            text=True,
        )
        assert blocked.returncode != 0, blocked.stdout + blocked.stderr
        assert "test" in (blocked.stderr + blocked.stdout).lower()


def main():
    test_lower_threshold()
    test_decide()
    test_psi_changes_lower_loss()
    test_exact_solution_and_savings()
    test_monotone_and_fallback()
    test_corridor_margin()
    test_mock_calibrate_script()
    print("ok")


if __name__ == "__main__":
    main()
