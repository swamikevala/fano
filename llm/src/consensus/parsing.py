"""Parse structured reviews and labelled prose for the consensus engine."""

from __future__ import annotations

import json
import math
import re

from shared.models import ParsedResponse, Verdict

_ERROR_PATTERNS = re.compile(
    r"I apologize|I cannot|I'm sorry|I am sorry|I'm unable|I am unable",
    re.IGNORECASE,
)
_JSON_BLOCK = re.compile(r"```json\s*\n?(.*?)\n?\s*```", re.DOTALL | re.IGNORECASE)
_VERDICT_PATTERN = re.compile(
    r"\b(?:verdict|rating|decision)\s*[:\-]\s*(\S+)", re.IGNORECASE,
)
_SCORE_TEMPLATE = r"(?<!\w){name}\s*[:\-]\s*([^\s/,;]*)(?:[ \t]*/[ \t]*([^\s,;]*))?"

_ACCEPT_TERMS = {"accept", "approve", "bless", "\u26a1"}
_REJECT_TERMS = {"reject", "discard", "\u2717"}
_UNCERTAIN_TERMS = {"uncertain", "unsure", "?"}


def normalize_verdict(raw: str) -> Verdict | None:
    """Normalize a verdict string to a Verdict enum value.

    Returns None if the string is not recognized.
    """
    cleaned = raw.strip().lower()
    if cleaned in _ACCEPT_TERMS:
        return Verdict.ACCEPT
    if cleaned in _REJECT_TERMS:
        return Verdict.REJECT
    if cleaned in _UNCERTAIN_TERMS:
        return Verdict.UNCERTAIN
    return None


def parse_review_response(text: str, criteria_names: list[str]) -> ParsedResponse:
    """Keep structured replies separate from the labelled prose fallback."""
    if not text or not text.strip():
        return _invalid("Empty response")

    text = text.strip()
    if text.startswith(("{", "[", '"')):
        return _parse_json(text, criteria_names)
    match = _JSON_BLOCK.search(text)
    if match:
        return _parse_json(match.group(1), criteria_names)
    if _ERROR_PATTERNS.search(text):
        return _invalid("Error message detected")
    if any(marker in text for marker in ('```', '{', '}', '"verdict"', '"reasoning"')):
        return _invalid("Malformed structured response")

    return _parse_labels(text, criteria_names)


def _invalid(error: str) -> ParsedResponse:
    return ParsedResponse(is_valid=False, verdict=None, scores={}, reasoning=None, error=error)


def _score(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError("Invalid score")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite score")
    return number


def _parse_json(text: str, criteria_names: list[str]) -> ParsedResponse:
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return _invalid("Malformed JSON")
    if not isinstance(data, dict) or not isinstance(data.get("verdict"), str):
        return _invalid("Missing verdict")
    verdict = normalize_verdict(data["verdict"])
    if verdict is None:
        return _invalid("Unknown verdict")

    raw_scores = data.get("scores", {})
    if not isinstance(raw_scores, dict):
        return _invalid("Invalid scores")
    try:
        scores = {name: _score(raw_scores[name]) for name in criteria_names if name in raw_scores}
    except (ValueError, OverflowError):
        return _invalid("Invalid score")

    return ParsedResponse(
        is_valid=True, verdict=verdict, scores=scores,
        reasoning=str(data.get("reasoning", "")), error=None,
    )


def _parse_labels(text: str, criteria_names: list[str]) -> ParsedResponse:
    """Do not count verdicts quoted inside a reasoning field."""
    labels = re.split(r"\breasoning\s*:", text, maxsplit=1, flags=re.IGNORECASE)[0]
    verdict_match = _VERDICT_PATTERN.search(labels)
    if not verdict_match:
        return _invalid("Could not parse verdict")
    verdict = normalize_verdict(verdict_match.group(1))
    if verdict is None:
        return _invalid("Unknown verdict")

    scores: dict[str, float] = {}
    for name in criteria_names:
        pattern = _SCORE_TEMPLATE.format(name=re.escape(name))
        match = re.search(pattern, labels, re.IGNORECASE)
        if match:
            if match.group(2) not in (None, "10"):
                return _invalid("Invalid score denominator")
            try:
                scores[name] = _score(match.group(1))
            except (ValueError, OverflowError):
                return _invalid("Invalid score")

    return ParsedResponse(
        is_valid=True, verdict=verdict, scores=scores,
        reasoning=text, error=None,
    )
