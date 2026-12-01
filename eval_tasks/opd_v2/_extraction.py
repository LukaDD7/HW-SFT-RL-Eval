"""Compatibility imports for the v2 task helpers."""

from dual_track_opd.eval.answer_extraction import (  # noqa: F401
    ANSWER_TAG_RE,
    STANDALONE_LETTER_RE,
    extract_answer_tag,
    extract_option_letter,
    last_line_option_letter,
    mcq_answer,
    normalize_word,
    short_answer,
)
