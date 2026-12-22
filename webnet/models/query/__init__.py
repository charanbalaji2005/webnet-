"""WebNet-Query: query understanding built on ``WebNetQueryModel``."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from ...textutils import STOPWORDS, detect_language, edit_distance, words
from ...utils import read_json, select_device, write_json
from ..modeling_webnet import WebNetQueryModel

_CONJ_SPLIT = re.compile(r"\s*(?:,|;|\band also\b|\band then\b|\bas well as\b|\bversus\b|\bvs\.?\b|\band\b)\s*", re.I)
_TEMPORAL_RULES = [
    (
        "recent",
        re.compile(r"\b(latest|recent(ly)?|current(ly)?|today|now|this (week|month|year)|new(est)?|upcoming|20[2-9]\d)\b", re.I),
    ),
    (
        "specific_date",
        re.compile(
            r"\b(1[0-9]{3}|20[01]\d)\b|\b(january|february|march|april|may|june|july|august|september|october|november|december)\b",
            re.I,
        ),
    ),
    (
        "historical",
        re.compile(r"\b(history|historical|ancient|medieval|origin(s|ally)?|founded|first|century|era|was|were|did)\b", re.I),
    ),
]


@dataclass
class QueryAnalysis:
    query: str
    language: str
    language_confidence: float
    intent: str
    intent_scores: dict[str, float]
    temporal_intent: str
    temporal_scores: dict[str, float]
    ambiguity: float
    is_ambiguous: bool
    entities: list[str]
    keywords: list[str]
    expansion_terms: list[str]
    corrected_query: str
    corrections: dict[str, str]
    reformulated_query: str
    sub_queries: list[str]
    complexity: float
    source: str = "model"  # "model" or "rules"
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def feature_vector(self, intent_labels: list[str], temporal_labels: list[str]) -> list[float]:
        """16-dim descriptor consumed by AMRA's gating network."""
        iv = [self.intent_scores.get(lbl, 0.0) for lbl in intent_labels][:8]
        iv += [0.0] * (8 - len(iv))
        tv = [self.temporal_scores.get(lbl, 0.0) for lbl in temporal_labels][:4]
        tv += [0.0] * (4 - len(tv))
        n = len(self.query.split())
        return (
            iv
            + tv
            + [self.ambiguity, min(n / 20, 1.0), float(any(c.isdigit() for c in self.query)), min(len(self.keywords) / 10, 1.0)]
        )


def rule_intent(q: str) -> str:
    ql = q.lower().strip()
    if re.match(r"^(who|whom|whose)\b", ql):
        return "person"
    if re.match(r"^(when|what year|what date|what century|in what year|in which year)\b", ql) or "what year" in ql:
        return "time"
    if re.match(r"^(where|in what (country|city|state|region|place))\b", ql):
        return "location"
    if re.match(r"^(how (many|much|long|far|old|big|large|tall|often))\b", ql) or "how many" in ql:
        return "quantity"
    if re.match(r"^why\b", ql) or "reason" in ql:
        return "reason"
    if re.match(r"^how\b", ql):
        return "procedure"
    if re.match(r"^(what|which) (is|are|was|were) (a|an|the)?\s*\w+\??$", ql) or ql.startswith(("define", "meaning of")):
        return "definition"
    return "other"


def rule_temporal(q: str) -> str:
    for label, rx in _TEMPORAL_RULES:
        if rx.search(q):
            return label
    return "none"


def rule_entities(q: str) -> list[str]:
    toks = q.split()
    ents, cur = [], []
    for i, t in enumerate(toks):
        w = t.strip("?,.!\"'()")
        if (
            w
            and w[0].isupper()
            and (i > 0 or w.lower() not in STOPWORDS)
            and w.lower() not in {"what", "who", "when", "where", "how", "which", "why"}
        ):
            cur.append(w)
        else:
            if cur:
                ents.append(" ".join(cur))
            cur = []
    if cur:
        ents.append(" ".join(cur))
    return ents


class SpellingCorrector:
    """Edit-distance candidate generation over a corpus word list, ranked by frequency
    and (optionally) by the query model's contextual expansion scores."""

    def __init__(self, word_freq: dict[str, int], min_len: int = 4) -> None:
        self.freq = word_freq
        self.min_len = min_len
        self._by_len: dict[int, list[str]] = {}
        for w in word_freq:
            self._by_len.setdefault(len(w), []).append(w)

    @classmethod
    def from_texts(cls, texts, min_count: int = 3) -> SpellingCorrector:
        c: Counter[str] = Counter()
        for t in texts:
            c.update(w for w in words(t) if w.isalpha())
        return cls({w: n for w, n in c.items() if n >= min_count})

    def candidates(self, word: str, max_dist: int = 2) -> list[tuple[str, int]]:
        out = []
        for length in range(len(word) - max_dist, len(word) + max_dist + 1):
            for cand in self._by_len.get(length, ()):
                if cand[0] != word[0] and cand[-1] != word[-1]:
                    continue  # cheap prune: most typos keep the first or last letter
                d = edit_distance(word, cand, max_dist)
                if d <= max_dist:
                    out.append((cand, d))
        return out

    def correct(self, query: str, context_score=None) -> tuple[str, dict[str, str]]:
        corrections: dict[str, str] = {}

        def fix(m: re.Match) -> str:
            w = m.group(0)
            wl = w.lower()
            if len(wl) < self.min_len or not wl.isalpha() or wl in self.freq:
                return w
            cands = self.candidates(wl)
            if not cands:
                return w
            best = max(
                cands, key=lambda cd: (-cd[1], math.log(self.freq[cd[0]] + 1) + (context_score(cd[0]) if context_score else 0.0))
            )[0]
            corrections[w] = best
            return best.capitalize() if w[0].isupper() else best

        return re.sub(r"[A-Za-z]+", fix, query), corrections

    def save(self, path: str | Path) -> None:
        write_json(path, self.freq)

    @classmethod
    def load(cls, path: str | Path) -> SpellingCorrector:
        return cls(read_json(path))


def decompose_rules(query: str) -> list[str]:
    parts = [p.strip(" ?") for p in _CONJ_SPLIT.split(query) if p and len(p.strip().split()) >= 2]
    return parts if len(parts) > 1 else [query]


class QueryAnalyzer:
    """High-level query understanding. Falls back to transparent rules if no model is loaded."""

    def __init__(
        self,
        model: WebNetQueryModel | None = None,
        tokenizer=None,
        speller: SpellingCorrector | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.speller = speller
        self.device = select_device(str(device) if device else None)
        if self.model is not None:
            self.model.to(self.device).eval()

    @classmethod
    def from_pretrained(cls, path: str | Path, device: str | None = None) -> QueryAnalyzer:
        from ...tokenizer import load_tokenizer

        model = WebNetQueryModel.from_pretrained(str(path))
        speller_path = Path(path) / "word_freq.json"
        return cls(model, load_tokenizer(path), SpellingCorrector.load(speller_path) if speller_path.exists() else None, device)

    def _rules(self, query: str) -> QueryAnalysis:
        lang, lconf = detect_language(query)
        intent = rule_intent(query)
        temporal = rule_temporal(query)
        corrected, corr = self.speller.correct(query) if self.speller else (query, {})
        kws = [w for w in words(corrected) if w not in STOPWORDS and len(w) > 2]
        subs = decompose_rules(corrected)
        amb = 1.0 if len(query.split()) <= 2 else 0.0
        return QueryAnalysis(
            query=query,
            language=lang,
            language_confidence=lconf,
            intent=intent,
            intent_scores={intent: 1.0},
            temporal_intent=temporal,
            temporal_scores={temporal: 1.0},
            ambiguity=amb,
            is_ambiguous=amb > 0.5,
            entities=rule_entities(query),
            keywords=kws,
            expansion_terms=[],
            corrected_query=corrected,
            corrections=corr,
            reformulated_query=" ".join(dict.fromkeys(kws)) or corrected,
            sub_queries=subs,
            complexity=min(1.0, 0.1 * len(kws) + 0.3 * (len(subs) - 1)),
            source="rules",
        )

    @torch.inference_mode()
    def analyze(self, query: str, top_expansions: int = 8, early_exit: bool = False) -> QueryAnalysis:
        if self.model is None or self.tokenizer is None:
            return self._rules(query)
        cfg = self.model.config
        enc = self.tokenizer(
            query, return_tensors="pt", truncation=True, max_length=cfg.max_position_embeddings, return_offsets_mapping=True
        )
        offsets = enc.pop("offset_mapping")[0].tolist()
        enc = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        out = self.model(**enc, early_exit=early_exit)
        ip = out.intent_logits.softmax(-1)[0].tolist()
        tp = out.temporal_logits.softmax(-1)[0].tolist()
        amb = float(torch.sigmoid(out.ambiguity_logits)[0])
        ner = out.ner_logits.argmax(-1)[0].tolist()
        kw = torch.sigmoid(out.keyword_logits)[0].tolist()
        sp = torch.sigmoid(out.split_logits)[0].tolist()

        def spans(flags: list[bool]) -> list[str]:
            res, cur = [], None
            for (s, e), f in zip(offsets, flags):
                if s == e:
                    continue
                if f:
                    cur = [s, e] if cur is None else [cur[0], e]
                elif cur is not None:
                    res.append(query[cur[0] : cur[1]].strip())
                    cur = None
            if cur is not None:
                res.append(query[cur[0] : cur[1]].strip())
            return [r for r in res if r]

        entities = spans([cfg.ner_labels[t] != "O" for t in ner])
        keywords = [k for k in spans([p > 0.5 for p in kw]) if k.lower() not in STOPWORDS]
        qwords = set(words(query))
        exp_scores = out.expansion_logits[0]
        top = exp_scores.topk(min(200, exp_scores.numel())).indices.tolist()
        expansions: list[str] = []
        for tid in top:
            w = self.tokenizer.decode([tid]).strip().lower()
            if w.isalpha() and len(w) > 2 and w not in STOPWORDS and w not in qwords and w not in expansions:
                expansions.append(w)
            if len(expansions) >= top_expansions:
                break

        def ctx_score(word: str) -> float:
            ids = self.tokenizer(" " + word, add_special_tokens=False)["input_ids"]
            return float(exp_scores[ids[0]]) * 0.1 if ids else 0.0

        corrected, corr = self.speller.correct(query, ctx_score) if self.speller else (query, {})
        # decomposition: model split points, confirmed against conjunction rules
        cut_chars = [offsets[i][0] for i, p in enumerate(sp) if p > 0.5 and offsets[i][0] != offsets[i][1]]
        subs = [query]
        if cut_chars:
            pieces, prev = [], 0
            for c in cut_chars:
                pieces.append(query[prev:c])
                prev = c
            pieces.append(query[prev:])
            pieces = [re.sub(r"^\s*(and|,|;)\s*", "", p).strip(" ?,") for p in pieces]
            pieces = [p for p in pieces if len(p.split()) >= 2]
            if len(pieces) > 1:
                subs = pieces
        if len(subs) == 1:
            subs = decompose_rules(corrected)
        lang, lconf = detect_language(query)
        kw_terms = keywords or [w for w in words(corrected) if w not in STOPWORDS and len(w) > 2]
        reform = " ".join(dict.fromkeys([*(corr.get(k, k) for k in kw_terms), *expansions[:3]]))
        return QueryAnalysis(
            query=query,
            language=lang,
            language_confidence=lconf,
            intent=cfg.intent_labels[int(torch.tensor(ip).argmax())],
            intent_scores=dict(zip(cfg.intent_labels, ip)),
            temporal_intent=cfg.temporal_labels[int(torch.tensor(tp).argmax())],
            temporal_scores=dict(zip(cfg.temporal_labels, tp)),
            ambiguity=amb,
            is_ambiguous=amb > 0.5,
            entities=entities,
            keywords=kw_terms,
            expansion_terms=expansions,
            corrected_query=corrected,
            corrections=corr,
            reformulated_query=reform or corrected,
            sub_queries=subs,
            complexity=float(min(1.0, 0.08 * len(kw_terms) + 0.3 * (len(subs) - 1) + 0.3 * amb)),
            extra={"exited_at_layer": out.exited_at_layer},
        )
