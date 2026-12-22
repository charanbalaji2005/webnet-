"""Small text utilities shared across WebNet (no ML dependencies)."""

from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter

STOPWORDS = frozenset(
    """
a about above after again against all am an and any are as at be because been before being below between both
but by can could did do does doing down during each few for from further had has have having he her here hers
herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on
once only or other our ours ourselves out over own same she should so some such than that the their theirs them
themselves then there these they this those through to too under until up very was we were what when where which
while who whom why will with you your yours yourself yourselves also many much may might would shall one two
""".split()
)

_WORD_RE = re.compile(r"\w+(?:[-']\w+)*", re.UNICODE)
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_SENT_RE = re.compile(r"[^.!?。！？]+(?:[.!?。！？]+|$)", re.UNICODE)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def words(text: str, lower: bool = True) -> list[str]:
    ws = _WORD_RE.findall(text)
    return [w.lower() for w in ws] if lower else ws


def content_words(text: str) -> list[str]:
    return [w for w in words(text) if w not in STOPWORDS and not w.isdigit() and len(w) > 1]


def split_sentences(text: str) -> list[tuple[int, int, str]]:
    """Return (char_start, char_end, sentence) triples covering the text."""
    out = []
    for m in _SENT_RE.finditer(text):
        s, e = m.span()
        raw = m.group()
        lead = len(raw) - len(raw.lstrip())
        trail = len(raw) - len(raw.rstrip())
        if raw.strip():
            out.append((s + lead, e - trail, raw.strip()))
    return out


def normalize_answer(s: str) -> str:
    """SQuAD answer normalisation (lowercase, strip punctuation/articles/whitespace)."""
    s = s.lower().translate(_PUNCT_TABLE)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def edit_distance(a: str, b: str, cap: int = 3) -> int:
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# --------------------------------------------------------------- language identification

_SCRIPT_RANGES = [
    ("zh", (0x4E00, 0x9FFF)),
    ("ja", (0x3040, 0x30FF)),
    ("ko", (0xAC00, 0xD7AF)),
    ("ar", (0x0600, 0x06FF)),
    ("hi", (0x0900, 0x097F)),
    ("ru", (0x0400, 0x04FF)),
    ("el", (0x0370, 0x03FF)),
    ("he", (0x0590, 0x05FF)),
    ("th", (0x0E00, 0x0E7F)),
    ("bn", (0x0980, 0x09FF)),
    ("ta", (0x0B80, 0x0BFF)),
    ("te", (0x0C00, 0x0C7F)),
]
_LATIN_STOPS = {
    "en": {"the", "and", "of", "to", "is", "in", "what", "how", "who", "when", "which", "for"},
    "es": {"el", "la", "de", "que", "y", "en", "los", "las", "es", "por", "qué", "cómo", "para"},
    "fr": {"le", "la", "les", "de", "des", "et", "est", "en", "que", "qui", "pour", "comment", "une"},
    "de": {"der", "die", "das", "und", "ist", "nicht", "ein", "eine", "wie", "was", "wer", "mit", "für"},
    "pt": {"o", "a", "os", "de", "que", "e", "é", "do", "da", "em", "para", "como", "não"},
    "it": {"il", "la", "di", "che", "e", "è", "per", "un", "una", "come", "cosa", "chi", "non"},
}


def detect_language(text: str) -> tuple[str, float]:
    """Heuristic language id: Unicode script ranges, then stop-word votes for Latin script.

    Returns (ISO-639-1 code or 'unk', confidence in [0, 1]). This is a lightweight
    heuristic, not a trained classifier; it is adequate for routing and filtering.
    """
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "unk", 0.0
    counts: Counter[str] = Counter()
    for c in letters:
        cp = ord(c)
        for lang, (lo, hi) in _SCRIPT_RANGES:
            if lo <= cp <= hi:
                counts[lang] += 1
                break
        else:
            if cp < 0x250:
                counts["latin"] += 1
    if counts:
        top, n = counts.most_common(1)[0]
        if top != "latin":
            return top, n / len(letters)
    ws = set(words(text))
    votes = {lang: len(ws & stops) for lang, stops in _LATIN_STOPS.items()}
    best = max(votes, key=votes.get)
    total = sum(votes.values())
    if votes[best] == 0:
        return "en", 0.3  # Latin script with no stop words (e.g. keyword queries)
    return best, votes[best] / total
