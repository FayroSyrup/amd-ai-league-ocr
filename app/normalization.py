"""Scoring-normalization helper used for diagnostics and regression tests only.

Do not apply this function to the submitted transcription. The evaluator
normalizes both sides; our output should remain a faithful transcription.
"""

import re

_REMOVED_CHARACTERS = str.maketrans("", "", "-.·_")
_WHITESPACE = re.compile(r"\s+")


def normalize_for_scoring(text: str) -> str:
    """Mirror the Match 2 comparison normalization from the challenge brief."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return _WHITESPACE.sub("", text.upper()).translate(_REMOVED_CHARACTERS)
