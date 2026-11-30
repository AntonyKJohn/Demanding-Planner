"""Small shared helpers: week math, tolerant numeric parsing, validation issues."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd


# ------------------------------------------------------------------ weeks (Sunday start)
def to_date(x) -> date:
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, date):
        return x
    return pd.to_datetime(x).date()


def week_start(d) -> date:
    """Sunday on or before d (Blue Yonder export weeks start on Sunday)."""
    d = to_date(d)
    return d - timedelta(days=(d.weekday() + 1) % 7)


def add_weeks(d, n: int) -> date:
    return to_date(d) + timedelta(weeks=n)


# ------------------------------------------------------------------ parsing
_BLANKS = {"", "nan", "none", "null", "n/a", "na", "-"}


def norm_header(h) -> str:
    return re.sub(r"\s+", " ", str(h)).strip().lower()


def to_num(value) -> float:
    """Parse '16,634', '86.17%', ' ', None, 12 -> float (NaN when blank). Percents become fractions."""
    if value is None:
        return math.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    s = str(value).strip()
    if s.lower() in _BLANKS:
        return math.nan
    pct = s.endswith("%")
    s = s.replace(",", "").replace("%", "").strip()
    try:
        v = float(s)
    except ValueError:
        return math.nan
    return v / 100.0 if pct else v


def num_series(s: pd.Series) -> pd.Series:
    """Vectorised to_num: plain numbers take the fast path, only odd strings ('16,634', '86%') go one by one."""
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return s.astype(float)
    fast = pd.to_numeric(s, errors="coerce").astype(float)
    slow = fast.isna() & s.notna()
    if slow.any():
        fast[slow] = s[slow].map(to_num).astype(float)
    return fast


def clean_str(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    s = str(value).strip()
    return "" if s.lower() == "nan" else s


def norm_item(value) -> str:
    """Item numbers appear as 755124 / '0755124' / 1000054.0 -> 7-digit zero-padded string."""
    s = clean_str(value)
    if not s:
        return ""
    s = re.sub(r"\.0+$", "", s)
    return s.zfill(7) if s.isdigit() else s


# ------------------------------------------------------------------ market codes
# Item-level file: market = 'D3230'.   Blue Yonder export: Loc = 'D3230-KANSAS CITY/6I'.
# Both are reduced to the 'D' + 4 digits code and joined on it.
MARKET_RE = re.compile(r"(?<![A-Z0-9])(D\d{4})(?!\d)", re.IGNORECASE)


def market_code(value) -> str:
    """'D3230-KANSAS CITY/6I' -> 'D3230'; ' d3230 ' -> 'D3230'; '3230' -> 'D3230'. '' when no code can be found."""
    s = clean_str(value)
    if not s:
        return ""
    m = MARKET_RE.search(s)
    if m:
        return m.group(1).upper()
    digits = re.sub(r"\.0+$", "", s)
    return f"D{digits}" if re.fullmatch(r"\d{4}", digits) else ""


def market_codes(s: pd.Series) -> pd.Series:
    """Vectorised market_code over a column (each distinct value parsed once)."""
    uniq = {v: market_code(v) for v in pd.unique(s.astype(object))}
    return s.astype(object).map(uniq)


# ------------------------------------------------------------------ validation issues
@dataclass
class Issue:
    level: str          # "ERROR" | "WARN" | "INFO"
    source: str         # "item_file" | "by_export" | "fa_report" | "join"
    message: str
    count: int = 1

    def __str__(self) -> str:
        n = f" (x{self.count})" if self.count > 1 else ""
        return f"[{self.level}] {self.source}: {self.message}{n}"


@dataclass
class IssueLog:
    issues: list[Issue] = field(default_factory=list)

    def add(self, level: str, source: str, message: str, count: int = 1) -> None:
        self.issues.append(Issue(level, source, message, count))

    @property
    def has_errors(self) -> bool:
        return any(i.level == "ERROR" for i in self.issues)

    def extend(self, other: "IssueLog") -> None:
        self.issues.extend(other.issues)

    def as_lines(self) -> list[str]:
        return [str(i) for i in self.issues]
