"""Per-candidate ranking signals s_i(q, d) in [0, 1] plus availability masks."""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone

import numpy as np

_YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
_DATE = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|october|november|december|"
    r"century|decade|\d{1,2}(st|nd|rd|th))\b",
    re.I,
)
_NUMBER = re.compile(r"\b\d[\d,.]*\b|\b(hundred|thousand|million|billion|percent|dozen)\b", re.I)
_NAME = re.compile(r"\b[A-Z][a-z]+ (?:[A-Z]\.? )?[A-Z][a-z]+\b")
_PLACE = re.compile(r"\b(in|at|near|from|located|city|country|state|province|region|river|capital)\b", re.I)
_REASON = re.compile(r"\b(because|due to|since|as a result|therefore|caused|reason|led to)\b", re.I)
_PROC = re.compile(r"\b(by|using|through|first|then|step|process|method|via)\b", re.I)
_DEF = re.compile(r"\b(is a|is an|refers to|defined as|are a|known as|means)\b", re.I)


def intent_compatibility(intent: str, text: str) -> float:
    """Does the passage contain the *type* of content the query's answer-type intent asks for?"""
    n = max(len(text.split()), 1)
    if intent == "time":
        return min(1.0, 0.5 * len(_YEAR.findall(text)) + 0.3 * len(_DATE.findall(text)))
    if intent == "quantity":
        return min(1.0, 0.25 * len(_NUMBER.findall(text)))
    if intent == "person":
        return min(1.0, 0.34 * len(_NAME.findall(text)))
    if intent == "location":
        return min(1.0, 0.1 * len(_PLACE.findall(text)) + 0.2 * len(_NAME.findall(text)))
    if intent == "reason":
        return min(1.0, 0.5 * len(_REASON.findall(text)))
    if intent == "procedure":
        return min(1.0, 15 * len(_PROC.findall(text)) / n)
    if intent == "definition":
        return min(1.0, 0.6 * len(_DEF.findall(text)))
    return 0.5


def parse_date(value) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    s = str(value).strip().replace("Z", "+00:00")
    for fmt in (None, "%Y-%m-%d", "%Y/%m/%d", "%d %B %Y", "%B %d, %Y", "%Y"):
        try:
            dt = datetime.fromisoformat(s) if fmt is None else datetime.strptime(s[: len(s)], fmt)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def freshness(published, half_life_days: float = 365.0, now: datetime | None = None) -> float | None:
    dt = parse_date(published)
    if dt is None:
        return None
    now = now or datetime.now(timezone.utc)
    age = max((now - dt).total_seconds() / 86400, 0.0)
    return float(math.exp(-math.log(2) * age / half_life_days))


def minmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)


def compute_signals(
    signal_names: list[str],
    intent: str,
    temporal_intent: str,
    texts: list[str],
    bm25: np.ndarray,
    dense: np.ndarray,
    quality: list[float | None],
    published: list,
    rerank: np.ndarray | None = None,
    evidence: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (signals, availability) arrays of shape (N, S)."""
    n, s = len(texts), len(signal_names)
    sig = np.zeros((n, s), np.float32)
    av = np.zeros((n, s), np.float32)
    col = {name: i for i, name in enumerate(signal_names)}

    def put(name: str, values, mask=None) -> None:
        if name in col:
            sig[:, col[name]] = values
            av[:, col[name]] = 1.0 if mask is None else mask

    put("semantic", minmax(dense))
    put("keyword", minmax(bm25))
    q = np.array([v if v is not None else 0.0 for v in quality], np.float32)
    put("quality", q, np.array([v is not None for v in quality], np.float32))
    fr = [freshness(p) for p in published]
    tval = np.array([f if f is not None else 0.0 for f in fr], np.float32)
    tmask = np.array([f is not None for f in fr], np.float32)
    if temporal_intent == "historical":
        tval = 1.0 - tval  # older sources are not penalised for historical questions
    put("temporal", tval, tmask)
    put("completeness", np.array([min(len(t.split()) / 150, 1.0) for t in texts], np.float32))
    put("intent", np.array([intent_compatibility(intent, t) for t in texts], np.float32))
    if evidence is not None:
        put("evidence", evidence)
    if rerank is not None:
        put("rerank", rerank)
    return sig, av
