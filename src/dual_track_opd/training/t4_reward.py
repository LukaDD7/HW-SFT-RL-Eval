"""Binary verifiable reward for the targeted T4 continuation."""
from __future__ import annotations

import re
import unicodedata
from decimal import Decimal
from functools import lru_cache
from threading import current_thread, main_thread

from dual_track_opd.eval.answer_extraction import extract_answer_tag

LETTER = re.compile(r"(?:\(([A-J])\)|([A-J])\.?)", re.IGNORECASE)
NUMBER = re.compile(r"[+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?")
BOOLEAN = {"yes": True, "true": True, "no": False, "false": False}
ANSWER_MARKUP = re.compile(r"</?answer>", re.IGNORECASE)
MATH_SYNTAX = re.compile(r"[0-9\\=+*/^_<>]|[π∞]")
AMBIGUOUS = re.compile(r"\b(?:or|maybe|either)\b", re.IGNORECASE)


def text_value(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().strip().removesuffix(".").split())


def unbox(value: str) -> str:
    value = value.strip().strip("$").strip()
    if value.startswith(r"\boxed{") and value.endswith("}"):
        return value[len(r"\boxed{"):-1].strip()
    return value


def option_letter(value: str) -> str:
    match = LETTER.fullmatch(unbox(value))
    return (match[1] or match[2]).upper() if match else ""


def math_text(value: str) -> str:
    return unicodedata.normalize("NFKC", unbox(value)).replace("−", "-").strip()


def decimal_value(value: str) -> Decimal | None:
    if re.fullmatch(r"[+\-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", value):
        value = value.replace(",", "")
    if NUMBER.fullmatch(value):
        return Decimal(value)
    return None


@lru_cache(maxsize=4096)
def parse_math(value: str, timeout: int | None):
    from math_verify import LatexExtractionConfig, parse

    return parse(
        r"\boxed{" + value + "}",
        extraction_config=(LatexExtractionConfig(boxed_match_priority=0),),
        fallback_mode="no_fallback",
        extraction_mode="first_match",
        parsing_timeout=timeout,
        raise_on_error=True,
    )


def math_matches(candidate: str, reference: str) -> bool:
    candidate, reference = math_text(candidate), math_text(reference)
    if not candidate or not reference or AMBIGUOUS.search(candidate):
        return False
    if candidate == reference:
        return True
    pred = decimal_value(candidate)
    gold = decimal_value(reference)
    if pred is not None and gold is not None:
        return pred == gold
    if not MATH_SYNTAX.search(candidate) or not MATH_SYNTAX.search(reference):
        return False
    # veRL can score in a thread pool, where math-verify cannot install alarm handlers.
    # Limit the size of inputs before sending them through symbolic verification.
    if (max(len(candidate), len(reference)) > 140
            or re.search(r"(?<![\\A-Za-z])[A-Za-z]{3,}\s+[A-Za-z]{2,}", candidate)
            or re.search(r"\^\s*\{?\s*[+-]?\d{3,}", candidate + " " + reference)):
        return False
    from math_verify import verify
    from math_verify.errors import TimeoutException

    timeout = 1 if current_thread() is main_thread() else None
    try:
        return bool(verify(parse_math(reference, timeout), parse_math(candidate, timeout),
                           timeout_seconds=timeout, raise_on_error=True))
    except (ArithmeticError, ValueError, TypeError, TimeoutException):
        return False


def score_answer(candidate: str, ground_truth: str, mode: str) -> bool:
    if mode == "choice":
        return bool(option_letter(ground_truth) and option_letter(candidate) == option_letter(ground_truth))
    if mode == "boolean":
        gold = BOOLEAN.get(text_value(unbox(ground_truth)))
        return gold is not None and BOOLEAN.get(text_value(unbox(candidate))) == gold
    if mode == "math":
        return math_matches(candidate, ground_truth)
    if mode == "exact":
        return bool(text_value(ground_truth) and text_value(unbox(candidate)) == text_value(ground_truth))
    return False


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **_kwargs):
    """veRL callback with a binary accuracy metric for group filtering."""
    response = str(solution_str or "").strip()
    tags = ANSWER_MARKUP.findall(response)
    answer = extract_answer_tag(response, complete=True) if len(tags) == 2 else None
    format_ok = bool(answer and len(answer) <= 256 and response.lower().endswith("</answer>"))
    mode = (extra_info or {}).get("reward_type", "")
    score = float(bool(format_ok and score_answer(answer, str(ground_truth or ""), mode)))
    return {"score": score, "acc": score, "format_ok": float(format_ok)}
