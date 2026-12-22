"""Batch construction for each WebNet task (dynamic padding to the longest item)."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterator

import numpy as np
import torch

from ..models.extract import build_qa_features
from ..models.formatting import format_doc, format_query, format_trust_input
from ..textutils import content_words, split_sentences

IGNORE = -100


class BatchIterator:
    """Endless shuffled mini-batches. With ``difficulty`` set, uses competence-based
    curriculum sampling (Platanios et al., 2019): at progress t only the easiest
    c(t) = sqrt(t(1-c0^2)/T + c0^2) fraction of examples is eligible."""

    def __init__(
        self,
        rows: list,
        batch_size: int,
        collate: Callable[[list], dict],
        seed: int = 0,
        difficulty: list[float] | None = None,
        curriculum_steps: int = 0,
        c0: float = 0.3,
    ) -> None:
        if not rows:
            raise ValueError("no training rows")
        self.rows, self.batch_size, self.collate = rows, batch_size, collate
        self.rng = random.Random(seed)
        self.order = np.argsort(difficulty) if difficulty is not None else None
        self.curriculum_steps, self.c0 = curriculum_steps, c0
        self.step = 0

    def competence(self) -> float:
        if self.order is None or not self.curriculum_steps:
            return 1.0
        t = min(self.step / self.curriculum_steps, 1.0)
        return min(1.0, math.sqrt(t * (1 - self.c0**2) + self.c0**2))

    def __iter__(self) -> Iterator[dict]:
        idx: list[int] = []
        while True:
            if self.order is not None and self.curriculum_steps:
                pool = self.order[: max(self.batch_size, int(self.competence() * len(self.rows)))]
                batch = [self.rows[i] for i in self.rng.sample(list(pool), min(self.batch_size, len(pool)))]
            else:
                if len(idx) < self.batch_size:
                    fresh = list(range(len(self.rows)))
                    self.rng.shuffle(fresh)
                    idx += fresh
                batch = [self.rows[i] for i in idx[: self.batch_size]]
                idx = idx[self.batch_size :]
            self.step += 1
            yield self.collate(batch)


# ---------------------------------------------------------------------- MLM
class MLMCollator:
    def __init__(self, tokenizer, max_len: int = 256, mlm_prob: float = 0.15) -> None:
        self.tok, self.max_len, self.p = tokenizer, max_len, mlm_prob
        self.special = set(tokenizer.all_special_ids)

    def __call__(self, rows: list[dict]) -> dict:
        enc = self.tok([r["text"] for r in rows], padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")
        ids = enc["input_ids"].clone()
        labels = ids.clone()
        special = torch.tensor([[t in self.special for t in row] for row in ids.tolist()])
        prob = torch.full(ids.shape, self.p)
        prob[special] = 0.0
        masked = torch.bernoulli(prob).bool()
        labels[~masked] = IGNORE
        replace = torch.bernoulli(torch.full(ids.shape, 0.8)).bool() & masked
        ids[replace] = self.tok.mask_token_id
        rand = torch.bernoulli(torch.full(ids.shape, 0.5)).bool() & masked & ~replace
        ids[rand] = torch.randint(len(self.special), self.tok.vocab_size, ids.shape)[rand]
        return {"input_ids": ids, "attention_mask": enc["attention_mask"], "labels": labels}


# -------------------------------------------------------------------- Query
class QueryCollator:
    def __init__(self, tokenizer, config, max_len: int = 64) -> None:
        self.tok, self.cfg, self.max_len = tokenizer, config, max_len
        self.intent = {lbl: i for i, lbl in enumerate(config.intent_labels)}
        self.temporal = {lbl: i for i, lbl in enumerate(config.temporal_labels)}
        self._word_cache: dict[str, int | None] = {}

    def _word_id(self, w: str) -> int | None:
        if w not in self._word_cache:
            ids = self.tok(" " + w, add_special_tokens=False)["input_ids"]
            self._word_cache[w] = ids[0] if ids else None
        return self._word_cache[w]

    def __call__(self, rows: list[dict]) -> dict:
        enc = self.tok(
            [r["query"] for r in rows],
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offs = enc.pop("offset_mapping").tolist()
        mask = enc["attention_mask"]
        B, L = enc["input_ids"].shape
        ner = torch.full((B, L), IGNORE)
        kw = torch.full((B, L), IGNORE)
        split = torch.full((B, L), IGNORE)
        exp = torch.zeros((B, self.cfg.vocab_size))
        intent = torch.full((B,), IGNORE)
        temporal = torch.full((B,), IGNORE)
        amb = torch.full((B,), IGNORE)
        for b, r in enumerate(rows):
            real = [i for i in range(L) if mask[b, i] and offs[b][i][1] > offs[b][i][0]]
            if r.get("entity_spans") is not None:
                prev_in = None
                for i in real:
                    s, e = offs[b][i]
                    hit = next((sp for sp in r["entity_spans"] if s < sp[1] and e > sp[0]), None)
                    ner[b, i] = 0 if hit is None else (2 if hit is prev_in else 1)
                    prev_in = hit
            if r.get("keyword_spans") is not None:
                for i in real:
                    s, e = offs[b][i]
                    kw[b, i] = int(any(s < sp[1] and e > sp[0] for sp in r["keyword_spans"]))
            cuts = r.get("split_chars") or []
            for i in real:
                split[b, i] = 0
            for c in cuts:
                tgt = next((i for i in real if offs[b][i][0] >= c - 1 and offs[b][i][1] > c), None)
                if tgt is not None:
                    split[b, tgt] = 1
            if r.get("intent") is not None:
                intent[b] = self.intent.get(r["intent"], self.intent.get("other", 0))
            if r.get("temporal") is not None:
                temporal[b] = self.temporal.get(r["temporal"], 0)
            if r.get("ambiguity") is not None:
                amb[b] = int(r["ambiguity"])
            words = r.get("expansion") or []
            if words:
                for w in words:
                    tid = self._word_id(w)
                    if tid is not None and tid < exp.shape[1]:
                        exp[b, tid] = 1.0
            else:
                exp[b, :] = 0
                exp[b, 0] = -1  # ignored row
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": mask,
            "labels": {
                "intent": intent,
                "temporal": temporal,
                "ambiguity": amb,
                "ner": ner,
                "keyword": kw,
                "split": split,
                "expansion": exp,
            },
        }


# -------------------------------------------------------------------- Embed
class EmbedCollator:
    def __init__(self, tokenizer, max_query_len: int = 64, max_doc_len: int = 256, num_negatives: int = 1, seed: int = 0) -> None:
        self.tok, self.mq, self.md, self.k = tokenizer, max_query_len, max_doc_len, num_negatives
        self.rng = random.Random(seed)

    def __call__(self, rows: list[dict]) -> dict:
        q = self.tok(
            [format_query(r["query"]) for r in rows], padding=True, truncation=True, max_length=self.mq, return_tensors="pt"
        )
        docs = [format_doc(r["positive"], r.get("positive_title")) for r in rows]
        for r in rows:
            if self.k:
                picks = self.rng.sample(range(len(r["negatives"])), min(self.k, len(r["negatives"])))
                docs += [format_doc(r["negatives"][j], (r.get("negative_titles") or [None] * 99)[j]) for j in picks]
        d = self.tok(docs, padding=True, truncation=True, max_length=self.md, return_tensors="pt")
        return {
            "query_input_ids": q["input_ids"],
            "query_attention_mask": q["attention_mask"],
            "doc_input_ids": d["input_ids"],
            "doc_attention_mask": d["attention_mask"],
        }


# --------------------------------------------------------------------- Rank
def rank_features(
    bm25: list[float], docs: list[str], freshness: list[float | None] | None = None, trust: list[float | None] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Feature matrix [bm25_norm, freshness, trust, doc_length] + availability mask."""
    n = len(docs)
    b = np.asarray(bm25, dtype=np.float32)
    rng = b.max() - b.min() if n else 0
    bn = (b - b.min()) / rng if rng > 0 else np.zeros(n, np.float32)
    f = np.zeros((n, 4), np.float32)
    m = np.zeros((n, 4), np.float32)
    f[:, 0], m[:, 0] = bn, 1
    for i in range(n):
        if freshness and freshness[i] is not None:
            f[i, 1], m[i, 1] = freshness[i], 1
        if trust and trust[i] is not None:
            f[i, 2], m[i, 2] = trust[i], 1
        f[i, 3], m[i, 3] = min(len(docs[i].split()) / 300, 1.0), 1
    return f, m


class RankCollator:
    def __init__(
        self,
        tokenizer,
        max_len: int = 320,
        group_size: int = 8,
        feature_dropout: float = 0.3,
        loss_type: str = "hybrid",
        seed: int = 0,
    ) -> None:
        self.tok, self.max_len, self.g, self.fd, self.loss_type = tokenizer, max_len, group_size, feature_dropout, loss_type
        self.rng = random.Random(seed)

    def __call__(self, rows: list[dict]) -> dict:
        qs, ds, labels, feats, fmask, lex, evid, comp = [], [], [], [], [], [], [], []
        for r in rows:
            n = self.g - 1
            picks = self.rng.sample(range(len(r["negatives"])), min(n, len(r["negatives"])))
            texts = [r["positive"]] + [r["negatives"][j] for j in picks]
            titles = [r.get("positive_title")] + [(r.get("negative_titles") or [None] * 99)[j] for j in picks]
            bm = [r.get("positive_bm25", 0.0)] + [(r.get("negative_bm25") or [0.0] * 99)[j] for j in picks]
            f, m = rank_features(bm, texts)
            if self.rng.random() < self.fd:  # teach the model to cope with missing features
                m[:, 0] = 0
            qset = set(content_words(r["query"]))
            for i, (t, ti) in enumerate(zip(texts, titles)):
                qs.append(format_query(r["query"]))
                ds.append(format_doc(t, ti))
                labels.append(1.0 if i == 0 else 0.0)
                dset = set(content_words(t))
                lex.append(len(qset & dset) / max(len(qset), 1))
                evid.append(float(any(a and a in t.lower() for a in r.get("answers", []))) if i == 0 else 0.0)
                comp.append(min(len(t.split()) / 150, 1.0))
            feats.append(f)
            fmask.append(m)
        enc = self.tok(qs, ds, padding=True, truncation="only_second", max_length=self.max_len, return_tensors="pt")
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "features": torch.tensor(np.concatenate(feats)),
            "feature_mask": torch.tensor(np.concatenate(fmask)),
            "labels": torch.tensor(labels),
            "group_size": self.g,
            "loss_type": self.loss_type,
            "aux_labels": {"lexical": torch.tensor(lex), "evidence": torch.tensor(evid), "completeness": torch.tensor(comp)},
        }


# -------------------------------------------------------------------- Trust
class TrustCollator:
    def __init__(self, tokenizer, max_len: int = 384) -> None:
        self.tok, self.max_len = tokenizer, max_len

    def __call__(self, rows: list[dict]) -> dict:
        enc = self.tok(
            [format_trust_input(r["text"], r.get("url"), r.get("title")) for r in rows],
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "features": torch.tensor([r["features"] for r in rows], dtype=torch.float32),
            "signal_labels": torch.tensor([r["signals"] for r in rows], dtype=torch.float32),
            "quality_labels": torch.tensor([r["quality"] for r in rows], dtype=torch.float32),
        }


# ------------------------------------------------------------------ Extract
class ExtractCollator:
    """One training window per example: the window containing the answer (if any)."""

    def __init__(self, tokenizer, max_len: int = 384, stride: int = 128) -> None:
        self.tok, self.max_len, self.stride = tokenizer, max_len, stride

    def __call__(self, rows: list[dict]) -> dict:
        enc = build_qa_features(self.tok, [r["question"] for r in rows], [r["context"] for r in rows], self.max_len, self.stride)
        sample_map = enc["overflow_to_sample_mapping"]
        chosen: dict[int, tuple[int, int, int]] = {}
        for w in range(len(enc["input_ids"])):
            b = sample_map[w]
            r = rows[b]
            offs, cm = enc["offset_mapping"][w], enc["context_mask"][w]
            st = en = 0
            if not r["is_impossible"] and r["answers"]:
                a = r["answers"][0]
                cs, ce = a["answer_start"], a["answer_start"] + len(a["text"])
                ctx_tok = [i for i, c in enumerate(cm) if c]
                if ctx_tok and offs[ctx_tok[0]][0] <= cs and offs[ctx_tok[-1]][1] >= ce:
                    st = next((i for i in ctx_tok if offs[i][1] > cs), 0)  # first token ending after start
                    en = next((i for i in reversed(ctx_tok) if offs[i][0] < ce), 0)  # last token starting before end
                    if en < st:
                        st = en = 0
            if b not in chosen or (st > 0 and chosen[b][1] == 0):
                chosen[b] = (w, st, en)
        windows = [chosen[b] for b in range(len(rows))]
        L = max(len(enc["input_ids"][w]) for w, _, _ in windows)
        pad = self.tok.pad_token_id
        B = len(rows)
        ids = torch.full((B, L), pad, dtype=torch.long)
        mask = torch.zeros((B, L), dtype=torch.long)
        cmask = torch.zeros((B, L), dtype=torch.long)
        sent = torch.full((B, L), IGNORE, dtype=torch.long)
        starts, ends, ans = [], [], []
        for b, (w, st, en) in enumerate(windows):
            n = len(enc["input_ids"][w])
            ids[b, :n] = torch.tensor(enc["input_ids"][w])
            mask[b, :n] = 1
            cmask[b, :n] = torch.tensor(enc["context_mask"][w])
            starts.append(st)
            ends.append(en)
            ans.append(int(st > 0))
            r = rows[b]
            gold_sent = None
            if st > 0:
                a0 = r["answers"][0]["answer_start"]
                gold_sent = next(((s, e) for s, e, _ in split_sentences(r["context"]) if s <= a0 < e), None)
            for i in range(n):
                if enc["context_mask"][w][i]:
                    s, e = enc["offset_mapping"][w][i]
                    sent[b, i] = int(gold_sent is not None and s >= gold_sent[0] and e <= gold_sent[1])
        return {
            "input_ids": ids,
            "attention_mask": mask,
            "context_mask": cmask,
            "start_positions": torch.tensor(starts),
            "end_positions": torch.tensor(ends),
            "answerable": torch.tensor(ans),
            "sentence_labels": sent,
        }
