"""Preprocessing: deduplication, quality filtering, language filtering, splits and
train/test contamination detection."""

from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from collections.abc import Iterable

import numpy as np

from ..textutils import detect_language, normalize_text, words

# ------------------------------------------------------------------ deduplication

_MERSENNE = (1 << 61) - 1


class MinHashDeduplicator:
    """Near-duplicate detection with MinHash over word 5-shingles + LSH banding."""

    def __init__(self, num_perm: int = 64, bands: int = 16, shingle: int = 5, threshold: float = 0.8, seed: int = 1) -> None:
        if num_perm % bands:
            raise ValueError("num_perm must be divisible by bands")
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, _MERSENNE, num_perm, dtype=np.uint64)
        self.b = rng.integers(0, _MERSENNE, num_perm, dtype=np.uint64)
        self.bands, self.rows = bands, num_perm // bands
        self.shingle, self.threshold = shingle, threshold
        self.buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
        self.signatures: list[np.ndarray] = []

    def signature(self, text: str) -> np.ndarray:
        ws = words(text)
        sh = {" ".join(ws[i : i + self.shingle]) for i in range(max(len(ws) - self.shingle + 1, 1))}
        hv = np.array(
            [int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little") % _MERSENNE for s in sh],
            dtype=np.uint64,
        )
        # (a*x + b) mod p computed in float-safe pieces via Python ints would be slow; uint64 wraps
        # consistently, which still yields a valid family of hash permutations for MinHash.
        return ((hv[:, None] * self.a[None, :] + self.b[None, :]) % np.uint64(_MERSENNE)).min(0)

    def add(self, text: str) -> int | None:
        """Add a document; return the index of a near-duplicate already seen, else None."""
        sig = self.signature(text)
        cands: set[int] = set()
        for band in range(self.bands):
            key = (band, sig[band * self.rows : (band + 1) * self.rows].tobytes())
            cands.update(self.buckets.get(key, ()))
        for c in cands:
            if float((self.signatures[c] == sig).mean()) >= self.threshold:
                return c
        idx = len(self.signatures)
        self.signatures.append(sig)
        for band in range(self.bands):
            self.buckets[(band, sig[band * self.rows : (band + 1) * self.rows].tobytes())].append(idx)
        return None


def deduplicate(texts: Iterable[str], near: bool = True, threshold: float = 0.8) -> list[int]:
    """Indices of documents to keep (first occurrence wins)."""
    seen: set[str] = set()
    mh = MinHashDeduplicator(threshold=threshold) if near else None
    keep = []
    for i, t in enumerate(texts):
        h = hashlib.sha1(normalize_text(t).lower().encode(), usedforsecurity=False).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        if mh is not None and mh.add(t) is not None:
            continue
        keep.append(i)
    return keep


# ----------------------------------------------------------------- quality filter


def quality_ok(
    text: str,
    min_words: int = 20,
    max_words: int = 100_000,
    min_alpha: float = 0.6,
    max_symbol_ratio: float = 0.1,
    max_dup_line_ratio: float = 0.3,
) -> tuple[bool, str]:
    """Gopher/C4-style heuristics. Returns (ok, reason)."""
    ws = text.split()
    if not (min_words <= len(ws) <= max_words):
        return False, "length"
    alpha = sum(any(c.isalpha() for c in w) for w in ws) / len(ws)
    if alpha < min_alpha:
        return False, "non_alpha"
    if (text.count("#") + text.count("...") + text.count("{")) / len(ws) > max_symbol_ratio:
        return False, "symbols"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines and 1 - len(set(lines)) / len(lines) > max_dup_line_ratio:
        return False, "dup_lines"
    if re.search(r"lorem ipsum", text, re.I):
        return False, "boilerplate"
    return True, "ok"


def language_filter(texts: list[str], allowed: set[str] | None, min_conf: float = 0.3) -> list[int]:
    if not allowed:
        return list(range(len(texts)))
    keep = []
    for i, t in enumerate(texts):
        lang, conf = detect_language(t)
        if lang in allowed and conf >= min_conf:
            keep.append(i)
    return keep


# ---------------------------------------------------------- splits & contamination


def group_split(
    groups: list[str], fractions: tuple[float, float, float] = (0.9, 0.1, 0.0), seed: int = 13
) -> dict[str, set[str]]:
    """Split by group key (e.g. article title) so no group appears in two splits."""
    uniq = sorted(set(groups))
    random.Random(seed).shuffle(uniq)
    n = len(uniq)
    a = int(round(fractions[0] * n))
    b = a + int(round(fractions[1] * n))
    return {"train": set(uniq[:a]), "validation": set(uniq[a:b]), "test": set(uniq[b:])}


def ngrams(text: str, n: int = 13) -> set[int]:
    ws = words(text)
    return {hash(" ".join(ws[i : i + n])) for i in range(len(ws) - n + 1)}


def contamination_report(train_texts: Iterable[str], test_texts: list[str], n: int = 13) -> dict:
    """GPT-3-style n-gram overlap: fraction of test items sharing any n-gram with training text."""
    train_grams: set[int] = set()
    for t in train_texts:
        train_grams |= ngrams(t, n)
    flagged = [i for i, t in enumerate(test_texts) if ngrams(t, n) & train_grams]
    return {
        "ngram": n,
        "test_items": len(test_texts),
        "contaminated_items": len(flagged),
        "contamination_rate": len(flagged) / max(len(test_texts), 1),
        "examples": flagged[:20],
    }


def validate_relevance_labels(records: list[dict]) -> dict:
    """Sanity checks for retrieval records {query, positive, negatives}: no positive also listed as negative,
    no empty texts, no duplicate negatives."""
    issues = defaultdict(int)
    for r in records:
        if not r.get("query", "").strip():
            issues["empty_query"] += 1
        if not r.get("positive", "").strip():
            issues["empty_positive"] += 1
        negs = r.get("negatives", [])
        if r.get("positive") in negs:
            issues["positive_in_negatives"] += 1
        if len(set(negs)) != len(negs):
            issues["duplicate_negatives"] += 1
    return {"records": len(records), "issues": dict(issues), "ok": not issues}
