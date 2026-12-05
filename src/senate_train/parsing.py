"""Turn a free-text model answer into a vote. No torch here, so this file can be tested anywhere."""

from __future__ import annotations

import re

SYNONYMS = {"yea": "Yea", "yes": "Yea", "aye": "Yea", "nay": "Nay", "no": "Nay"}

_FINAL_RE = re.compile(r"final\s+answer\s*[:\-]?\s*\**\s*\(?([A-Za-z]+)", re.IGNORECASE)
_WORD_RE = re.compile(r"\b(yea|nay|aye)\b", re.IGNORECASE)


def _norm(word: str, choices) -> str | None:
    v = SYNONYMS.get(word.lower())
    return v if v in choices else None


def parse_vote(text: str, choices=("Yea", "Nay")) -> str | None:
    """Return the vote in `text`, or None.

    1. The last "Final answer: X" (case-insensitive; markdown bold allowed; Yes/No/Aye accepted).
    2. Otherwise, a short answer (<= 3 words) that is just a vote word, e.g. "Yea." or "Nay".
    3. Otherwise, the last standalone Yea / Nay / Aye in the text ("no"/"yes" are too common in
       ordinary prose to trust here).
    """
    if not text:
        return None
    finals = [_norm(m.group(1), choices) for m in _FINAL_RE.finditer(text)]
    finals = [f for f in finals if f]
    if finals:
        return finals[-1]
    words = re.findall(r"[A-Za-z]+", text)
    if 0 < len(words) <= 3:
        for w in words:
            v = _norm(w, choices)
            if v:
                return v
    hits = [_norm(m.group(1), choices) for m in _WORD_RE.finditer(text)]
    hits = [h for h in hits if h]
    return hits[-1] if hits else None
