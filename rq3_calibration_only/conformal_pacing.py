"""Instance-wise two-threshold conformal pacing (calibration only, no training)."""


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
    return trace.get("prob_trace") or []


def compute_lower_threshold(thinking_tokens, pred_prob, prev_prob, lambda_low, t_ref, beta):
    """Dynamic lower edge λ_-(t_k; x) = λ_low * min(1, (t_k / T_ref) * ψ_k)."""
    if prev_prob is not None and pred_prob <= prev_prob:
        psi = 1.0 + beta * (1.0 - pred_prob)
    else:
        psi = 1.0
    ratio = (thinking_tokens / t_ref) if t_ref else 1.0
    return lambda_low * min(1.0, ratio * psi)


def decide_corridor_exit(
    step_k, thinking_tokens, pred_prob, prev_prob, lambda_plus, lambda_low, t_ref, beta
):
    """Return 'high_prob', 'low_fold', or 'continue'."""
    if pred_prob >= lambda_plus:
        return "high_prob"
    if step_k >= 2 and prev_prob is not None:
        lower = compute_lower_threshold(
            thinking_tokens, pred_prob, prev_prob, lambda_low, t_ref, beta
        )
        if pred_prob <= lower:
            return "low_fold"
    return "continue"


def _loss_plus(trace, lambda_plus):
    if not trace.get("y_full"):
        return 0.0
    losses = [
        1.0 - float(step.get("y_trial", 0))
        for step in _steps(trace)
        if float(step["pred_prob"]) >= lambda_plus
    ]
    return max(losses) if losses else 0.0


def _loss_minus(trace, lambda_low, t_ref, beta):
    if not trace.get("y_full"):
        return 0.0
    losses = []
    prev = None
    for k, step in enumerate(_steps(trace), start=1):
        pred = float(step["pred_prob"])
        if k >= 2 and prev is not None:
            lower = compute_lower_threshold(
                float(step["thinking_tokens"]), pred, prev, lambda_low, t_ref, beta
            )
            if pred <= lower:
                losses.append(1.0 - float(step.get("y_trial", 0)))
        prev = pred
    return max(losses) if losses else 0.0


def _crc_risk(losses):
    n = len(losses)
    return (sum(losses) + 1.0) / (n + 1.0)


def _token_savings(traces, lambda_plus, lambda_low, t_ref, beta):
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
                float(step["thinking_tokens"]),
                float(step["pred_prob"]),
                prev,
                lambda_plus,
                lambda_low,
                t_ref,
                beta,
            )
            if decision != "continue":
                exit_tokens = float(step["thinking_tokens"])
                break
            prev = float(step["pred_prob"])
        full_tokens = float(steps[-1]["thinking_tokens"])
        if exit_tokens is None:
            exit_tokens = full_tokens
        saved.append(max(0.0, full_tokens - exit_tokens))
    return sum(saved) / len(saved)


def calibrate_conformal_thresholds(
    traces,
    eps_plus=0.03,
    eps_minus=0.02,
    t_ref=2000,
    beta=1.5,
    grid_step=0.005,
    delta_margin=0.20,
    lambda_low_max=0.65,
):
    """Grid search for the CRC pair (λ̂_+, λ̂_low).

    λ̂_+ is the smallest grid point in [0.50, 1] whose upper-tail risk is <= eps_plus
    (fallback 1.0). λ̂_low is the largest grid point in [0, λ̂_+) whose lower-tail
    risk is <= eps_minus (fallback 0.0). The lower edge is then clamped to
    min(λ̂_low, λ̂_+ − δ_margin, λ_low,max). Lowering it cannot increase L^-.
    """
    traces = list(traces)
    n = len(traces)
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
        risk = _crc_risk([_loss_minus(trace, lam, t_ref, beta) for trace in traces])
        if risk <= eps_minus:
            lambda_low = lam
            risk_minus = risk
    if lambda_low is None:
        lambda_low = 0.0

    # Corridor margin: L^- is non-decreasing in λ_low, so a smaller value stays inside ε_-.
    lambda_low = round(
        max(0.0, min(lambda_low, lambda_plus - delta_margin, lambda_low_max)),
        10,
    )
    risk_minus = _crc_risk([_loss_minus(trace, lambda_low, t_ref, beta) for trace in traces])

    return {
        "lambda_plus": lambda_plus,
        "lambda_low": lambda_low,
        "t_ref": t_ref,
        "beta": beta,
        "eps_plus": eps_plus,
        "eps_minus": eps_minus,
        "delta_margin": delta_margin,
        "lambda_low_max": lambda_low_max,
        "n_calib": n,
        "calib_risk_plus": risk_plus,
        "calib_risk_minus": risk_minus,
        "est_token_savings": _token_savings(traces, lambda_plus, lambda_low, t_ref, beta),
    }
