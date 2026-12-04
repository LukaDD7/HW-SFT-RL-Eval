"""Shared answer extraction for v2 tasks and native Think scoring."""

from __future__ import annotations

import ast
import re

ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)
_COMPLETE_ANSWER_TAG_RE = re.compile(r"<answer>\s*((?:(?!</?answer>).)*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
STANDALONE_LETTER_RE = re.compile(r"\b([A-Z])\b")


def extract_answer_tag(response: str, *, complete=False) -> str | None:
    """Return the content of the last ``<answer>`` tag, if any."""

    pattern = _COMPLETE_ANSWER_TAG_RE if complete else ANSWER_TAG_RE
    matches = list(pattern.finditer(str(response or "")))
    return matches[-1].group(1).strip() if matches else None


_FINAL_OPTION = re.compile(
    r"(?:(?:the )?(?:final )?answer\s*(?:is\s+|[:：]\s*))?(?:option\s+)?"
    r"(?:\(([A-Z])\)\.?|([A-Z])(?:[.)：:][^\n]*)?)",
    re.IGNORECASE | re.DOTALL,
)
_THINK_CLOSE = re.compile(r"</think>", re.IGNORECASE)
_REASONING_OR_ANSWER_MARKUP = re.compile(r"</?(?:think|answer)\b", re.IGNORECASE)


def final_answer_text(response: str) -> str:
    """Extract explicit final text, or use a plain answer without markup."""
    tail = _THINK_CLOSE.split(response)[-1]
    answer = extract_answer_tag(tail, complete=True)
    if answer is not None:
        return answer
    if _REASONING_OR_ANSWER_MARKUP.search(tail):
        return ""
    return tail.strip()


def scienceqa_option(response: str, option_count: int) -> str:
    """Normalize an explicit ScienceQA answer to a valid option letter."""
    match = _FINAL_OPTION.fullmatch(final_answer_text(response))
    if not match:
        return ""
    option = (match[1] or match[2]).upper()
    return option if 0 <= ord(option) - ord("A") < option_count else ""


def extract_option_letter(text: str) -> str | None:
    """Return the first standalone option letter (``A``-``Z``) in ``text``."""

    match = STANDALONE_LETTER_RE.search(str(text or ""))
    return match.group(1) if match else None


def mcq_answer(response: str, *, fallback: str | None = None) -> str | None:
    """Extract an MCQ letter with ``<answer>``-tag priority.

    Order: ``<answer>`` tag content -> ``fallback`` (task-specific legacy
    extraction over the raw response, e.g. last-line letter).
    """

    tag = extract_answer_tag(response)
    if tag is not None:
        return extract_option_letter(tag)
    return fallback


def last_line_option_letter(response: str) -> str | None:
    """Legacy ViewSpatial extraction: standalone letter on the last line."""

    lines = [line for line in str(response or "").split("\n") if line.strip()]
    if not lines:
        return None
    return extract_option_letter(lines[-1])


def normalize_word(text: str) -> str:
    """GQA-style normalization: lowercase, drop punctuation, collapse spaces."""

    lowered = str(text or "").strip().lower()
    stripped = re.sub(r"[^\w\s]", "", lowered)
    return " ".join(stripped.split())


def short_answer(response: str) -> str:
    """GQA-style extraction: ``<answer>`` tag content, else the full response."""

    tag = extract_answer_tag(response)
    return tag if tag is not None else str(response or "").strip()


def gqa_v2_process_results(doc, results):
    # GQA gold answers are single words/phrases.  Model may answer directly
    # (short-response checkpoints) or finish chain-of-thought and emit an
    # <answer> tag (long-CoT checkpoints) — both are valid here.
    # exact_match is aggregated with `mean`, which sums the per-doc values,
    # so this must return the numeric 0/1 comparison (normalized exact match
    # with ignore_case/ignore_punctuation semantics), not the prediction
    # string — returning a string made `mean` raise TypeError after all
    # docs were processed and the run die with rc=0 and no results.json.
    pred = short_answer(results[0])
    gold = doc["answer"]
    return {"exact_match": 1.0 if normalize_word(pred) == normalize_word(gold) else 0.0}


def viewspatial_v2_process_results(doc, results):
    grounded_output = doc["answer"]
    grounded_option = extract_option_letter(grounded_output)
    pred = mcq_answer(results[0], fallback=last_line_option_letter(results[0]))
    score = 1.0 if pred == grounded_option else 0.0
    return {"overall_accuracy": {"score": score, "pred": pred}}


def _deterministic_candidate_found(response: str, all_choices, index2ans) -> bool:
    """Replicate the official parser's candidate scans without its random branch.

    parse_mmmu_multi_choice_response calls random.choice(all_choices) when no
    candidate matched; the return value is then indistinguishable from a real
    parse.  Running the same scans here lets us skip the parser exactly when
    it would be random.
    """
    for char in [",", ".", "!", "?", ";", ":", "'"]:
        response = response.strip(char)
    response = " " + response + " "
    for choice in all_choices:
        if f"({choice})" in response:
            return True
    for choice in all_choices:
        if f"{choice} " in response:
            return True
    for choice in all_choices:
        if f"{choice}." in response:
            return True
    if len(response.split()) > 5:
        for ans in index2ans.values():
            if str(ans).lower() in response.lower():
                return True
    return False


def mmmu_pro_v2_extract_pred(pred, all_choices, index2ans):
    """Deterministic extraction: <answer> tag first, official parser fallback.

    The official parser's random.choice branch (used when nothing parses) is
    replaced by an empty prediction so scores stay reproducible.
    """
    tag = extract_answer_tag(pred)
    if tag is not None:
        letter = extract_option_letter(tag)
        if letter in all_choices:
            return letter
        # Tag present but no valid option letter inside — treat as unparsed
        # rather than letting a stray CoT letter win.
        return ""
    if not _deterministic_candidate_found(pred, all_choices, index2ans):
        # No candidate matched: the upstream random.choice fallback would
        # inject noise, so return an explicit unparsed marker instead.
        return ""
    from lmms_eval.tasks._task_utils.mmmu_mcq_utils import parse_mmmu_multi_choice_response

    return parse_mmmu_multi_choice_response(pred, all_choices, index2ans)


def mmmu_pro_v2_process_results(doc, results):
    from lmms_eval.tasks._task_utils.mmmu_mcq_utils import get_multi_choice_info

    pred = results[0]
    index2ans, all_choices = get_multi_choice_info(ast.literal_eval(doc["options"]))
    parsed_pred = mmmu_pro_v2_extract_pred(pred, all_choices, index2ans)
    mmmu_acc = {"id": doc["id"], "subject": doc["subject"], "answer": doc["answer"], "parsed_pred": parsed_pred}
    return {"mmmu_acc": mmmu_acc}


def strip_stale_answer_tags(pred: str) -> str:
    """Delete every <answer>...</answer> block except the last one.

    compute_score's extract_anwser_tag takes the *first* <answer> match and
    format_reward fullmatch wants a think-then-answer shape.  Stripping the
    earlier tags and leaving the final one intact makes both behave on
    multi-block directed responses.
    """
    import re as _re

    matches = list(_re.finditer(r"<answer>.*?</answer>", pred, _re.DOTALL))
    if len(matches) <= 1:
        return pred
    out = []
    pos = 0
    for m in matches[:-1]:
        out.append(pred[pos : m.start()])
        pos = m.end()
    out.append(pred[pos:])
    return "".join(out)
