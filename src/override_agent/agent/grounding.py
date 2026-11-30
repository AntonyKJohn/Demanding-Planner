"""Grounding: every number an agent states must appear in something a tool returned.

This is the "cite your source" rule from the reference factory, made mechanical. It cannot prove a
sentence is *right*, but it catches invented figures, the most dangerous failure for an agent that talks
about cases and percentages. Dates, item numbers and list markers are ignored.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b")
_KEYLIKE = re.compile(r"\bD\d{3,5}\|\d+\b|\b\d{7}\b")             # market|item keys and 7-digit item numbers
_NUM = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?%?")
_LIST_MARKER = re.compile(r"^\s*\d+[.)]\s", re.M)


@dataclass
class GroundingResult:
    checked: int = 0
    ungrounded: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.ungrounded


def numbers_in(text: str) -> list[tuple[str, float, bool]]:
    """(token, value, is_percent) for each number in free text, skipping dates, ids and list markers."""
    t = _LIST_MARKER.sub("", text)
    t = _DATE.sub(" ", t)
    t = _KEYLIKE.sub(" ", t)
    out = []
    for m in _NUM.finditer(t):
        tok = m.group(0)
        pct = tok.endswith("%")
        try:
            val = float(tok.replace(",", "").replace("%", "").replace("+", ""))
        except ValueError:
            continue
        out.append((tok, val, pct))
    return out


def _tool_numbers(tool_outputs: list[str]) -> list[float]:
    vals: list[float] = []

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, bool):
            return
        elif isinstance(o, (int, float)):
            vals.append(float(o))
        elif isinstance(o, str):
            # numbers embedded in strings (engine rationale, finding messages)
            for _, v, _p in numbers_in(o):
                vals.append(v)

    for s in tool_outputs:
        try:
            walk(json.loads(s))
        except (ValueError, TypeError):
            continue
    return vals


def _close(a: float, b: float, abs_tol: float, rel_tol: float) -> bool:
    return abs(a - b) <= max(abs_tol, rel_tol * max(abs(a), abs(b)))


def check_grounding(text: str, tool_outputs: list[str], abs_tol: float = 0.011, rel_tol: float = 0.005,
                    always_ok_below: float = 0) -> GroundingResult:
    pool = _tool_numbers(tool_outputs)
    res = GroundingResult()
    for tok, val, pct in numbers_in(text):
        res.checked += 1
        if abs(val) <= always_ok_below:
            continue
        candidates = [val, val / 100.0] if pct else [val, abs(val)]
        ok = any(_close(c, p, abs_tol, rel_tol) or _close(c, abs(p), abs_tol, rel_tol)
                 for c in candidates for p in pool)
        if not ok and pct:                                          # "35%" for a ratio stored as 1.35 or 0.35
            ok = any(_close(val / 100.0 + 1, p, abs_tol, rel_tol) or _close(1 - val / 100.0, p, abs_tol, rel_tol)
                     for p in pool)
        if not ok:
            res.ungrounded.append(tok)
    return res
