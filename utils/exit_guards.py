"""Helper guards for Stage 1 DEER improvements (2-stage Answer Forcing + reserve buffer)."""

from typing import Tuple


def close_open_think(text: str) -> str:
    """Close an unfinished ``<think>`` span so Answer Forcing can emit a final answer."""
    text = text or ""
    if "</think>" in text:
        return text
    return text.rstrip() + "\n</think>\n\n"


def has_complete_boxed(text: str) -> bool:
    """Return True if ``text`` contains at least one balanced, non-empty ``\\boxed{...}``."""
    if not text:
        return False

    needle = "\\boxed{"
    pos = 0
    while True:
        idx = text.find(needle, pos)
        if idx == -1:
            return False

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
            inner = text[start : i - 1].strip()
            if inner:
                return True
            pos = i
        else:
            pos = start


def close_unbalanced_boxed_tail(generated_after_open_brace: str) -> str:
    """Normalize text generated immediately after a prefilled ``\\boxed{``.

    Truncates right at the matching closing ``}`` if balanced, or appends the
    missing closing ``}`` characters if truncated at the token/newline boundary.
    Returns ``""`` if the generated content has no non-whitespace answer.
    """
    if not generated_after_open_brace:
        return ""

    depth = 1
    for i, ch in enumerate(generated_after_open_brace):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                inner = generated_after_open_brace[:i].strip()
                if not inner:
                    return ""
                return generated_after_open_brace[: i + 1]

    trimmed = generated_after_open_brace.rstrip()
    if not trimmed:
        return ""
    return trimmed + ("}" * depth)


def compute_answer_budget(
    total_max_len: int,
    model_context_len: int,
    initial_prompt_len: int,
    answer_prompt_len: int,
    af_enabled: bool,
    af_reserve_tokens: int,
    af_suffix_tokens: int,
) -> Tuple[str, int]:
    """Decide how to spend remaining budget at the start of the answer phase.

    Returns ``(mode, max_new_tokens)`` where ``mode`` is one of:
    - ``"answer"``: run normal answer generation with ``max_new_tokens``
    - ``"answer_forcing"``: skip normal answer and jump directly to ``answer_forcing``
    - ``"skip"``: not enough budget left to generate anything
    """
    used_before_answer = max(0, answer_prompt_len - initial_prompt_len)
    remaining_total_budget = total_max_len - used_before_answer
    remaining_context_window = model_context_len - answer_prompt_len
    avail = min(remaining_total_budget, remaining_context_window)

    if not af_enabled:
        if avail <= 0:
            return ("skip", 0)
        return ("answer", avail)

    reserve = max(0, af_reserve_tokens)
    answer_budget = avail - reserve
    if answer_budget > 0:
        return ("answer", answer_budget)

    if avail > af_suffix_tokens:
        return ("answer_forcing", 0)

    return ("skip", 0)


def compute_af_budget(
    total_max_len: int,
    model_context_len: int,
    initial_prompt_len: int,
    af_prompt_len: int,
    af_max_tokens: int,
) -> int:
    """Compute safe ``max_tokens`` for the ``answer_forcing`` generation call."""
    used_before_af = max(0, af_prompt_len - initial_prompt_len)
    remaining_total_budget = total_max_len - used_before_af
    remaining_context_window = model_context_len - af_prompt_len
    return min(af_max_tokens, remaining_total_budget, remaining_context_window)
