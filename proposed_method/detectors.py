"""Independent stagnation detectors (M1–M5). No DEER RQ3 imports."""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.exit_guards import close_unbalanced_boxed_tail
from utils.parser import extract_answer

NGRAM_N = 15
NGRAM_OVERLAP_THR = 0.60
OSCILLATION_WEIGHT = 0.8
CONF_GEO_WEIGHT = 0.7
CONF_MIN_WEIGHT = 0.3
DRIFT_SCALE = 0.5

# M5: Token-Effort vs. Confidence Divergence (TECD) defaults
TECD_ALPHA = 0.30
TECD_GAMMA = 1.0
TECD_DELTA_MIN = 0.01
TECD_T_MIN = 512
TECD_W_MAX = 512.0
TECD_M_STAG = 3
TECD_TAU_VOL = 0.08

_NUM_PATTERN = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_INT_RE = re.compile(r"(?<![\w.\\])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?!\.\d)(?!,\d{3})")
_DEC_RE = re.compile(r"(?<![\w.\\])-?(?:\d{1,3}(?:,\d{3})+|\d+)\.\d+")
_FRAC_LATEX_RE = re.compile(r"\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
_FRAC_LATEX_START_RE = re.compile(r"\\(?:d|t)?frac\s*\{")
_FRAC_ASCII_RE = re.compile(r"(?<![\w.\\])(-?\d+)\s*/\s*(-?\d+)(?!\d)")
_OP_PATTERN = r"(?:\\times|\\cdot|\\div|[+\-*/×÷·])"
_TERM_PATTERN = rf"(?:\\?\$)?\s*{_NUM_PATTERN}\s*(?:\\?%)?"
_EQ_RE = re.compile(
    rf"(?<![\w.\\])({_TERM_PATTERN}(?:\s*{_OP_PATTERN}\s*{_TERM_PATTERN})+)\s*=\s*({_TERM_PATTERN})"
)
_TERM_RE = re.compile(_TERM_PATTERN)
_OP_RE = re.compile(_OP_PATTERN)
_LATEX_SPAN_RE = re.compile(
    r"(\\\[.*?\\\]|\\\(.*?\\\)|\$\$.*?\$\$|(?<!\\)\$(?!\$)(?!\s*\d)(?:[^$\n]{1,120})(?<!\\)\$)",
    re.DOTALL,
)
_ALG_LHS_TOKEN = r"(?:(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)?[A-Za-z](?:_[A-Za-z0-9]+|\{[A-Za-z0-9]+\})?|\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?|√\d+)"
_ALG_EQ_RE = re.compile(
    rf"(?<![A-Za-z0-9_\\])({_ALG_LHS_TOKEN}(?:\s*(?:[+\-*/×÷·^]|\\times|\\cdot|\\div)\s*[\(\[]?{_ALG_LHS_TOKEN}[\)\]]?)*)\s*=\s*([\-+]?[\(\[]?{_ALG_LHS_TOKEN}(?:\s*(?:[+\-*/×÷·^]|\\times|\\cdot|\\div)\s*[\(\[]?{_ALG_LHS_TOKEN}[\)\]]?)*[\)\]]?)"
)
_LATEX_NOISE_RE = re.compile(
    r"\\(?:left|right|displaystyle|textstyle|quad|qquad|big|Big|bigg|Bigg)\b|\\[,;! ]"
)
_PLAIN_NUM_RE = re.compile(rf"^\s*(?:\\?\$)?\s*{_NUM_PATTERN}\s*(?:\\?%)?\s*$")
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")


def _tokens(text: str) -> list[str]:
    return [t for t in (text or "").split() if t]


def _ngrams(tokens: Sequence[str], n: int) -> list[tuple]:
    if n <= 0 or len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def compute_verbatim_loop_weight(
    chunk_text: str,
    history_text: str,
    n: int = NGRAM_N,
    threshold: float = NGRAM_OVERLAP_THR,
) -> Tuple[float, float]:
    """M1: consecutive n-gram overlap of chunk vs prior history.

    Returns ``(w1, overlap_ratio)``. ``w1`` is 1.0 iff overlap >= threshold.
    """
    chunk_grams = _ngrams(_tokens(chunk_text), n)
    if not chunk_grams:
        return 0.0, 0.0
    hist_grams = set(_ngrams(_tokens(history_text), n))
    if not hist_grams:
        return 0.0, 0.0
    overlap = sum(1 for g in chunk_grams if g in hist_grams)
    ratio = overlap / len(chunk_grams)
    w1 = 1.0 if ratio >= threshold else 0.0
    return w1, ratio


def _read_braced(text: str, open_idx: int) -> Tuple[str, int]:
    """Read balanced ``{...}`` starting at ``open_idx``. Returns ``(inner, next_idx)``."""
    if open_idx >= len(text) or text[open_idx] != "{":
        return "", -1
    depth = 0
    for i in range(open_idx, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i], i + 1
    return "", -1


def _iter_latex_fractions(text: str):
    """Yield ``(numerator, denominator)`` for ``\\frac``, ``\\dfrac``, ``\\tfrac`` (including nested braces)."""
    for m in _FRAC_LATEX_START_RE.finditer(text):
        num, pos = _read_braced(text, m.end() - 1)
        if pos == -1:
            continue
        while pos < len(text) and text[pos].isspace():
            pos += 1
        den, end_pos = _read_braced(text, pos)
        if end_pos != -1:
            yield num, den


def _canon_op(op: str) -> str:
    op = (op or "").strip()
    if op in ("\\times", "\\cdot", "×", "·", "*"):
        return "*"
    if op in ("\\div", "÷", "/"):
        return "/"
    return op


def _strip_currency_pct(raw: str) -> str:
    return (raw or "").replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "").strip()


def _canon_arith_eq(lhs: str, rhs: str) -> str:
    """Canonicalize multi-operand arithmetic equation ``a op b [op c ...] = r``."""
    terms = [_canon_number(_strip_currency_pct(m.group(0))) for m in _TERM_RE.finditer(lhs)]
    # Extract operators between consecutive terms
    spans = [(m.start(), m.end()) for m in _TERM_RE.finditer(lhs)]
    if len(terms) < 2:
        return ""
    parts = [terms[0]]
    for idx in range(len(spans) - 1):
        between = lhs[spans[idx][1] : spans[idx + 1][0]]
        op_m = _OP_RE.search(between)
        if not op_m:
            return ""
        parts.append(_canon_op(op_m.group(0)))
        parts.append(terms[idx + 1])
    rhs_norm = _canon_number(_strip_currency_pct(rhs))
    if not rhs_norm:
        return ""
    return "".join(parts) + "=" + rhs_norm


def _canon_math_expr(raw: str) -> str:
    """Lightweight canonicalization for LaTeX / algebraic math expressions."""
    s = (raw or "").strip()
    if not s:
        return ""
    s = _LATEX_NOISE_RE.sub("", s)
    s = re.sub(r"\\(?:d|t)frac\b", r"\\frac", s)
    s = re.sub(r"\\(?:times|cdot)\b", "*", s)
    s = re.sub(r"\\div\b", "/", s)
    s = s.replace("×", "*").replace("·", "*").replace("÷", "/")
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "%")
    s = re.sub(r"(\d),(\d{3})\b", r"\1\2", s)
    s = re.sub(r"\s+", "", s)
    return s


def extract_math_entities(text: str) -> set[str]:
    """Integers, decimals, fractions, arithmetic/algebraic equations, and LaTeX math expressions."""
    text = text or ""
    entities: set[str] = set()

    # 1. Decimals and integers (supports thousand-separator commas like 50,000)
    used: list[Tuple[int, int]] = []
    for m in _DEC_RE.finditer(text):
        entities.add(_canon_number(m.group(0)))
        used.append((m.start(), m.end()))

    def _covered(start: int, end: int) -> bool:
        return any(not (end <= a or start >= b) for a, b in used)

    for m in _INT_RE.finditer(text):
        if not _covered(m.start(), m.end()):
            entities.add(_canon_number(m.group(0)))

    # 2. LaTeX fractions (\frac, \dfrac, \tfrac, including nested braces) & ASCII fractions
    if "frac" in text:
        for num, den in _iter_latex_fractions(text):
            entities.add(_canon_fraction(num, den))
    if "/" in text:
        for m in _FRAC_ASCII_RE.finditer(text):
            entities.add(_canon_fraction(m.group(1), m.group(2)))

    # 3. Multi-operand arithmetic equations (supports $, %, commas, \times, \cdot, ×, ÷)
    has_eq = "=" in text
    if has_eq:
        for m in _EQ_RE.finditer(text):
            eq_norm = _canon_arith_eq(m.group(1), m.group(2))
            if eq_norm:
                entities.add(eq_norm)

    # 4. LaTeX math spans (\[...\], \(...\), $$...$$, and non-currency $...$)
    if "\\" in text or "$" in text:
        for m in _LATEX_SPAN_RE.finditer(text):
            span = m.group(0)
            inner = span[2:-2].strip() if span.startswith(("\\[", "\\(", "$$")) else span[1:-1].strip()
            if not inner:
                continue
            # Skip single plain numbers or simple numeric fractions (already canonicalized above)
            if _PLAIN_NUM_RE.match(inner):
                continue
            if _FRAC_LATEX_RE.fullmatch(inner):
                continue
            expr = _canon_math_expr(inner)
            if expr:
                entities.add(expr)

    # 5. Plain-text algebraic / power equations (e.g. x = 18, 3^2 = 9, 2x + 3 = 7)
    if has_eq:
        for m in _ALG_EQ_RE.finditer(text):
            lhs_raw, rhs_raw = m.group(1), m.group(2)
            # Skip pure numeric equality without operators/exponents (e.g. "12 = 12")
            combined = f"{lhs_raw}={rhs_raw}"
            if not re.search(r"[A-Za-z^√+\-*/×÷·]", combined):
                continue
            expr = _canon_math_expr(combined)
            if expr:
                entities.add(expr)

    entities.discard("")
    return entities


def _word_trigrams(text: str) -> set[tuple]:
    words = [w.lower() for w in _WORD_RE.findall(text or "")]
    return set(_ngrams(words, 3))


def compute_novelty_weight(
    chunk_text: str,
    seen_entities: Optional[set[str]] = None,
    seen_trigrams: Optional[set[tuple]] = None,
) -> Tuple[float, float, set[str], set[tuple]]:
    """M2: entity (or 3-gram) novelty. Returns ``(w2, nu, new_entities, new_trigrams)``."""
    seen_entities = set(seen_entities or ())
    seen_trigrams = set(seen_trigrams or ())
    ents = extract_math_entities(chunk_text)
    trigrams = _word_trigrams(chunk_text)

    if ents:
        novel = ents - seen_entities
        nu = len(novel) / len(ents)
        updated_e = seen_entities | ents
        updated_t = seen_trigrams | trigrams
    else:
        if not trigrams:
            return 0.0, 1.0, seen_entities, seen_trigrams | trigrams
        novel_t = trigrams - seen_trigrams
        nu = len(novel_t) / len(trigrams)
        updated_e = seen_entities
        updated_t = seen_trigrams | trigrams

    w2 = 1.0 if nu == 0.0 else 0.0
    return w2, nu, updated_e, updated_t


def _canon_number(raw: str) -> str:
    s = (raw or "").strip().replace(",", "")
    if not s:
        return ""
    try:
        v = float(s)
    except ValueError:
        return s
    if math.isfinite(v) and abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return format(v, ".12g")


def _canon_fraction(num: str, den: str) -> str:
    n = _canon_number(num)
    d = _canon_number(den)
    try:
        nf, df = float(n), float(d)
        if df != 0 and math.isfinite(nf / df):
            return _canon_number(str(nf / df))
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    return f"{_canon_math_expr(n)}/{_canon_math_expr(d)}"


def format_trial_boxed(trial_text: str) -> str:
    text = (trial_text or "").strip()
    if not text:
        return ""
    tail = close_unbalanced_boxed_tail(text[1:] if text.startswith("{") else text)
    if not tail:
        return ""
    return "\\boxed{" + tail


def canonicalize_answer(text: str) -> str:
    raw = (text or "").strip()
    if not raw:
        return ""
    boxed = extract_answer(raw) if "boxed" in raw else raw
    boxed = (boxed or "").strip()
    if not boxed:
        return ""
    frac = _FRAC_LATEX_RE.search(boxed)
    if frac:
        return _canon_fraction(frac.group(1), frac.group(2))
    ascii_frac = _FRAC_ASCII_RE.fullmatch(boxed.replace(" ", ""))
    if ascii_frac:
        return _canon_fraction(ascii_frac.group(1), ascii_frac.group(2))
    cleaned = re.sub(r"\\text\{([^}]*)\}", r"\1", boxed)
    cleaned = cleaned.replace("$", "").strip()
    as_num = _canon_number(cleaned)
    if as_num and re.fullmatch(r"-?\d+(?:\.\d+)?", cleaned.replace(",", "")):
        return as_num
    return re.sub(r"\s+", "", cleaned).lower()


def normalize_trial_answer(trial_text: str, dataset: str = "") -> str:
    """Canonical trial answer from a probe completion (often starts with ``{``)."""
    del dataset  # grading dataset does not change numeric canonicalization
    boxed = format_trial_boxed(trial_text)
    if boxed:
        return canonicalize_answer(boxed)
    return canonicalize_answer(trial_text or "")


def compute_trial_stagnation(
    norm_ans: str,
    answer_history: Sequence[str],
    weight: float = OSCILLATION_WEIGHT,
) -> Tuple[float, str]:
    """M3: classify current trial answer as ``'oscillation'``, ``'repetition'``, or ``'none'``.

    - ``'oscillation'`` (ping-pong): ``norm_ans != prev`` and ``norm_ans`` appeared earlier.
    - ``'repetition'``: ``norm_ans == prev`` (consecutive repeat of the previous trial answer).
    - ``'none'``: empty answer, empty history, or a genuinely new answer.
    """
    if not norm_ans:
        return 0.0, "none"
    hist = [a for a in answer_history if a]
    if not hist:
        return 0.0, "none"
    if norm_ans == hist[-1]:
        return weight, "repetition"
    if norm_ans in hist[:-1]:
        return weight, "oscillation"
    return 0.0, "none"


def compute_oscillation_weight(
    norm_ans: str,
    answer_history: Sequence[str],
    weight: float = OSCILLATION_WEIGHT,
) -> Tuple[float, bool]:
    """M3 compatibility wrapper returning ``(w3, is_stagnant)``."""
    w, kind = compute_trial_stagnation(norm_ans, answer_history, weight=weight)
    return w, (kind != "none")


def _token_probs_from_logprobs(logprobs_list) -> list[float]:
    probs = []
    if not logprobs_list:
        return probs
    for i, entry in enumerate(logprobs_list):
        if i == 0:
            continue
        if not entry:
            continue
        try:
            obj = list(entry.values())[0]
            logp = obj.logprob if hasattr(obj, "logprob") else float(obj)
            probs.append(math.exp(logp))
        except (TypeError, ValueError, AttributeError, IndexError):
            continue
    return probs


def compute_bottom_penalized_confidence(
    logprobs_list=None,
    probs: Optional[Iterable[float]] = None,
    geo_weight: float = CONF_GEO_WEIGHT,
    min_weight: float = CONF_MIN_WEIGHT,
) -> float:
    """M4: ``geo_weight * geomean(p) + min_weight * min(p)`` on probe tokens."""
    values = list(probs) if probs is not None else _token_probs_from_logprobs(logprobs_list)
    values = [max(min(float(p), 1.0), 1e-12) for p in values]
    if not values:
        return 0.0
    geomean = math.exp(sum(math.log(p) for p in values) / len(values))
    return geo_weight * geomean + min_weight * min(values)


def compute_drift_weight(
    c_k: float,
    c_prev: Optional[float],
    drift_scale: float = DRIFT_SCALE,
) -> Tuple[float, Optional[float]]:
    """M4 drift: if confidence did not rise, ``drift_scale * (1 - c_k)``."""
    if c_prev is None:
        return 0.0, None
    delta = c_k - c_prev
    if delta <= 0:
        return drift_scale * (1.0 - c_k), delta
    return 0.0, delta


def combine_weights(weights: dict[str, float], active: Iterable[str]) -> float:
    active_set = set(active)
    vals = [float(weights[k]) for k in active_set if k in weights]
    return max(vals) if vals else 0.0


# ---------------------------------------------------------------------------
# M5: Token-Effort vs. Confidence Divergence (TECD)
# ---------------------------------------------------------------------------

_LOG_PROB_FLOOR = math.log(1e-12)


def _extract_logprobs(
    logprobs_list,
    token_ids: Optional[Sequence[int]] = None,
    skip_first: bool = False,
) -> list[float]:
    """Extract per-token log-probabilities from vLLM ``completion.logprobs``.

    Prefers the entry matching ``token_ids[i]`` when available, falling back
    to the first entry in each step dict.
    """
    vals: list[float] = []
    if not logprobs_list:
        return vals
    for i, entry in enumerate(logprobs_list):
        if skip_first and i == 0:
            continue
        if entry is None:
            continue
        try:
            if isinstance(entry, dict):
                if not entry:
                    continue
                obj = None
                if token_ids is not None and i < len(token_ids):
                    obj = entry.get(token_ids[i])
                if obj is None:
                    obj = next(iter(entry.values()))
                logp = float(obj.logprob) if hasattr(obj, "logprob") else float(obj)
            elif hasattr(entry, "logprob"):
                logp = float(entry.logprob)
            else:
                logp = float(entry)
        except (TypeError, ValueError, AttributeError, IndexError, StopIteration):
            continue
        if not math.isfinite(logp):
            continue
        vals.append(max(min(logp, 0.0), _LOG_PROB_FLOOR))
    return vals


def compute_logprob_volatility(
    logprobs_list=None,
    logprobs: Optional[Iterable[float]] = None,
    token_ids: Optional[Sequence[int]] = None,
    skip_first: bool = False,
) -> float:
    """Population standard deviation of token log-probabilities."""
    if logprobs is not None:
        vals = [
            max(min(float(lp), 0.0), _LOG_PROB_FLOOR)
            for lp in logprobs
            if math.isfinite(float(lp))
        ]
    else:
        vals = _extract_logprobs(logprobs_list, token_ids=token_ids, skip_first=skip_first)
    if len(vals) <= 1:
        return 0.0
    mean_lp = sum(vals) / len(vals)
    var = sum((lp - mean_lp) ** 2 for lp in vals) / len(vals)
    return math.sqrt(max(0.0, var))


def compute_think_volatility(
    logprobs_list=None,
    logprobs: Optional[Iterable[float]] = None,
    token_ids: Optional[Sequence[int]] = None,
    min_tokens: int = 2,
) -> Optional[float]:
    """M5 thinking-chunk volatility ``sigma_think,k``.

    Returns ``None`` when fewer than ``min_tokens`` logprobs are available so
    empty or single-token chunks cannot falsely trigger Loop Collapse.
    """
    if logprobs is not None:
        vals = [
            max(min(float(lp), 0.0), _LOG_PROB_FLOOR)
            for lp in logprobs
            if math.isfinite(float(lp))
        ]
    else:
        vals = _extract_logprobs(logprobs_list, token_ids=token_ids, skip_first=False)
    if len(vals) < min_tokens:
        return None
    return compute_logprob_volatility(logprobs=vals)


def compute_tecd_information_value(
    logprobs_list=None,
    logprobs: Optional[Iterable[float]] = None,
    probs: Optional[Iterable[float]] = None,
    token_ids: Optional[Sequence[int]] = None,
    alpha: float = TECD_ALPHA,
    gamma: float = TECD_GAMMA,
    skip_first: bool = True,
) -> Tuple[float, float, float]:
    """M5 Information Value ``V_k = c_k * exp(-gamma * sigma_trial,k)``.

    Returns ``(V_k, c_k, sigma_trial_k)``.
    """
    if probs is not None:
        p_vals = [max(min(float(p), 1.0), 1e-12) for p in probs]
        lp_vals = [math.log(p) for p in p_vals]
    elif logprobs is not None:
        lp_vals = [
            max(min(float(lp), 0.0), _LOG_PROB_FLOOR)
            for lp in logprobs
            if math.isfinite(float(lp))
        ]
        p_vals = [math.exp(lp) for lp in lp_vals]
    else:
        lp_vals = _extract_logprobs(logprobs_list, token_ids=token_ids, skip_first=skip_first)
        p_vals = [math.exp(lp) for lp in lp_vals]

    if not p_vals:
        return 0.0, 0.0, 0.0

    mean_lp = sum(lp_vals) / len(lp_vals)
    geomean = math.exp(mean_lp)
    c_k = (1.0 - alpha) * geomean + alpha * min(p_vals)
    sigma_trial = compute_logprob_volatility(logprobs=lp_vals)
    v_k = c_k * math.exp(-gamma * sigma_trial)
    return v_k, c_k, sigma_trial


def update_tecd_divergence(
    v_k: float,
    v_prev: Optional[float],
    delta_t: int,
    w_prev: float,
    m_stag_prev: int,
    delta_min: float = TECD_DELTA_MIN,
) -> Tuple[float, int, Optional[float], Optional[float], float]:
    """M5 divergence and stagnation-budget update.

    Returns ``(W_k, m_stag, delta_V_k, eta_k, w5)``:
    - Step ``k == 1`` (``v_prev is None``): ``W_1 = 0.0, m_stag = 0``.
    - Progress (``delta_V_k > delta_min``): reset ``m_stag = 0``, keep ``W_k = W_{k-1}``.
    - Divergence (``delta_V_k <= delta_min``): ``W_k = W_{k-1} + delta_t``,
      ``m_stag = m_stag_prev + 1``.
    """
    if v_prev is None:
        return 0.0, 0, None, None, 0.0

    delta_v = float(v_k) - float(v_prev)
    dt = max(0, int(delta_t))
    eta_k = (delta_v / dt) if dt > 0 else 0.0
    if delta_v > delta_min:
        return float(w_prev), 0, delta_v, eta_k, 0.0
    return float(w_prev) + float(dt), int(m_stag_prev) + 1, delta_v, eta_k, 1.0


def decide_tecd_exit(
    t_k: int,
    w_k: float,
    m_stag: int,
    sigma_think_k: Optional[float],
    sigma_think_prev: Optional[float],
    t_min: int = TECD_T_MIN,
    w_max: float = TECD_W_MAX,
    m_stag_stop: int = TECD_M_STAG,
    tau_vol: float = TECD_TAU_VOL,
    b_max: Optional[int] = None,
) -> Optional[str]:
    """M5 online stopping decision.

    Returns one of ``"tecd_churning_exit"``, ``"tecd_loop_collapse_exit"``,
    ``"tecd_budget_cap"``, or ``None`` to continue reasoning.
    """
    if t_k >= t_min and w_k >= w_max and m_stag >= m_stag_stop:
        return "tecd_churning_exit"
    if (
        sigma_think_k is not None
        and sigma_think_prev is not None
        and sigma_think_k < tau_vol
        and sigma_think_prev < tau_vol
    ):
        return "tecd_loop_collapse_exit"
    if b_max is not None and t_k >= b_max:
        return "tecd_budget_cap"
    return None
