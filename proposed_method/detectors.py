"""Independent stagnation detectors (M1–M4). No DEER RQ3 imports."""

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


def compute_oscillation_weight(
    norm_ans: str,
    answer_history: Sequence[str],
    weight: float = OSCILLATION_WEIGHT,
) -> Tuple[float, bool]:
    """M3: ping-pong if current ≠ previous but current appeared earlier."""
    if not norm_ans:
        return 0.0, False
    hist = [a for a in answer_history if a]
    if len(hist) < 2:
        return 0.0, False
    prev = hist[-1]
    earlier = hist[:-1]
    oscillating = norm_ans != prev and norm_ans in earlier
    return (weight if oscillating else 0.0), oscillating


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
