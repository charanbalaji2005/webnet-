"""WebNet-Extract: extractive evidence selection with exact source attribution.

Every answer is a verbatim span of a source document. Each ``Evidence`` keeps the
source URL, document id and character offsets; nothing is generated or paraphrased.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from ...textutils import normalize_answer, split_sentences, token_f1
from ...utils import select_device
from ..formatting import format_query
from ..modeling_webnet import WebNetExtractionModel


def build_qa_features(tokenizer, questions: list[str], contexts: list[str], max_len: int = 384, stride: int = 128):
    """Tokenise (question, context) pairs into overlapping windows.

    Returns the tokenizer BatchEncoding plus ``context_mask`` and
    ``overflow_to_sample_mapping``; ``offset_mapping`` is kept for span decoding.
    """
    enc = tokenizer(
        [format_query(q) for q in questions],
        contexts,
        truncation="only_second",
        max_length=max_len,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=False,
    )
    ctx_masks = []
    for i in range(len(enc["input_ids"])):
        seq_ids = enc.sequence_ids(i)
        ctx_masks.append([1 if s == 1 else 0 for s in seq_ids])
    enc["context_mask"] = ctx_masks
    return enc


@dataclass
class Citation:
    url: str | None
    title: str | None
    doc_id: str | None
    char_start: int
    char_end: int
    sentence_index: int | None
    quote: str


@dataclass
class Evidence:
    answer: str | None
    confidence: float
    answerable_probability: float
    span_probability: float
    citation: Citation | None
    supporting_sentences: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EvidenceResult:
    query: str
    answers: list[Evidence]
    unanswerable: bool
    conflicts: list[dict]

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "answers": [a.to_dict() for a in self.answers],
            "unanswerable": self.unanswerable,
            "conflicts": self.conflicts,
        }


class EvidenceExtractor:
    def __init__(
        self,
        model: WebNetExtractionModel,
        tokenizer,
        device: str | None = None,
        max_len: int = 384,
        stride: int = 128,
        max_answer_tokens: int = 30,
        answerable_threshold: float = 0.5,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = select_device(device)
        self.model.to(self.device).eval()
        self.max_len = max_len
        self.stride = stride
        self.max_answer_tokens = max_answer_tokens
        self.answerable_threshold = answerable_threshold

    @classmethod
    def from_pretrained(cls, path: str | Path, device: str | None = None, **kw) -> EvidenceExtractor:
        import json

        from ...tokenizer import load_tokenizer

        cfg_file = Path(path) / "extract_config.json"  # e.g. a no-answer threshold tuned on validation data
        if cfg_file.exists() and "answerable_threshold" not in kw:
            kw["answerable_threshold"] = float(json.loads(cfg_file.read_text())["answerable_threshold"])
        return cls(WebNetExtractionModel.from_pretrained(str(path)), load_tokenizer(path), device, **kw)

    @torch.inference_mode()
    def _run(self, question: str, context: str):
        enc = build_qa_features(self.tokenizer, [question], [context], self.max_len, self.stride)
        n = len(enc["input_ids"])
        width = max(len(x) for x in enc["input_ids"])
        pad = self.tokenizer.pad_token_id
        ids = torch.full((n, width), pad, dtype=torch.long)
        mask = torch.zeros((n, width), dtype=torch.long)
        cmask = torch.zeros((n, width), dtype=torch.long)
        for i in range(n):
            L = len(enc["input_ids"][i])
            ids[i, :L] = torch.tensor(enc["input_ids"][i])
            mask[i, :L] = 1
            cmask[i, :L] = torch.tensor(enc["context_mask"][i])
        out = self.model(ids.to(self.device), mask.to(self.device), context_mask=cmask.to(self.device))
        return enc, cmask, out

    @torch.inference_mode()
    def score_batch(self, questions: list[str], contexts: list[str], batch_size: int = 32) -> list[dict]:
        """Fast batched scoring: best span (text, confidence) and answerable probability per
        (question, context) pair, maximised over windows. Used for ranking signals and
        large-scale evaluation; ``extract`` adds sentences and citations."""
        enc = build_qa_features(self.tokenizer, questions, contexts, self.max_len, self.stride)
        smap = enc["overflow_to_sample_mapping"]
        best: list[dict] = [{"answer": "", "confidence": 0.0, "answerable": 0.0, "span_logit": -1e9} for _ in questions]
        pad = self.tokenizer.pad_token_id
        for i in range(0, len(enc["input_ids"]), batch_size):
            rows = list(range(i, min(i + batch_size, len(enc["input_ids"]))))
            L = max(len(enc["input_ids"][r]) for r in rows)
            ids = torch.full((len(rows), L), pad, dtype=torch.long)
            mask = torch.zeros((len(rows), L), dtype=torch.long)
            cm = torch.zeros((len(rows), L), dtype=torch.long)
            for k, r in enumerate(rows):
                n = len(enc["input_ids"][r])
                ids[k, :n] = torch.tensor(enc["input_ids"][r])
                mask[k, :n] = 1
                cm[k, :n] = torch.tensor(enc["context_mask"][r])
            out = self.model(ids.to(self.device), mask.to(self.device), context_mask=cm.to(self.device))
            s, e = out.start_logits.float().cpu(), out.end_logits.float().cpu()
            ctx = cm.bool()
            s_ctx = s.masked_fill(~ctx, -1e4)
            e_ctx = e.masked_fill(~ctx, -1e4)
            pair = s_ctx[:, :, None] + e_ctx[:, None, :]
            band = torch.triu(torch.ones(L, L, dtype=torch.bool)) & ~torch.triu(
                torch.ones(L, L, dtype=torch.bool), diagonal=self.max_answer_tokens
            )
            pair = pair.masked_fill(~band, -1e9)
            flat = pair.view(len(rows), -1).max(-1)
            ans_p = torch.sigmoid(out.answerable_logits.float().cpu())
            # span probability under start/end softmax over context + CLS
            allow = ctx.clone()
            allow[:, 0] = True
            ps = s.masked_fill(~allow, -1e4).softmax(-1)
            pe = e.masked_fill(~allow, -1e4).softmax(-1)
            for k, r in enumerate(rows):
                si, ei = divmod(int(flat.indices[k]), L)
                b = smap[r]
                if float(flat.values[k]) > best[b]["span_logit"] or float(ans_p[k]) > best[b]["answerable"]:
                    offs = enc["offset_mapping"][r]
                    span_p = float(ps[k, si] * pe[k, ei])
                    a = float(ans_p[k])
                    if float(flat.values[k]) > best[b]["span_logit"]:
                        best[b].update(
                            answer=contexts[b][offs[si][0] : offs[ei][1]].strip(),
                            span_logit=float(flat.values[k]),
                            span_probability=span_p,
                        )
                    best[b]["answerable"] = max(best[b]["answerable"], a)
        for b in best:
            b["confidence"] = float((b["answerable"] * b.get("span_probability", 0.0)) ** 0.5)
            if b["answerable"] < self.answerable_threshold:
                b["prediction"] = ""
            else:
                b["prediction"] = b["answer"]
        return best

    def extract(
        self,
        question: str,
        context: str,
        url: str | None = None,
        title: str | None = None,
        doc_id: str | None = None,
        top_sentences: int = 2,
    ) -> Evidence:
        enc, cmask, out = self._run(question, context)
        start = out.start_logits.float().cpu().numpy()
        end = out.end_logits.float().cpu().numpy()
        ans_p = torch.sigmoid(out.answerable_logits.float()).cpu().numpy()
        sent_logits = out.sentence_logits.float().cpu().numpy()
        best = (-np.inf, None)
        for w in range(start.shape[0]):
            offs = enc["offset_mapping"][w]
            ctx = np.where(cmask[w].numpy() == 1)[0]
            if len(ctx) == 0:
                continue
            s_log, e_log = start[w], end[w]
            # probability over context positions plus the null (CLS) slot
            allowed = np.concatenate([[0], ctx])
            ps = np.exp(s_log[allowed] - s_log[allowed].max())
            ps /= ps.sum()
            pe = np.exp(e_log[allowed] - e_log[allowed].max())
            pe /= pe.sum()
            pos = {int(t): k for k, t in enumerate(allowed)}
            # exact best span: maximise start+end logits over context pairs with
            # start <= end < start + max_answer_tokens
            n = len(s_log)
            ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            cm = cmask[w].numpy().astype(bool)
            valid = cm[:, None] & cm[None, :] & (jj >= ii) & (jj - ii < self.max_answer_tokens)
            pair = np.where(valid, s_log[:, None] + e_log[None, :], -np.inf)
            flat = int(np.argmax(pair))
            si, ei = divmod(flat, n)
            sc = pair[si, ei]
            if np.isfinite(sc) and sc > best[0]:
                span_p = float(ps[pos[si]] * pe[pos[ei]])
                best = (sc, (w, si, ei, span_p, offs))
        # evidence sentences: average token sentence-logit per sentence over all windows
        sents = split_sentences(context)
        sent_scores = np.full(len(sents), -np.inf)
        for w in range(start.shape[0]):
            offs = enc["offset_mapping"][w]
            for si, (cs, ce, _) in enumerate(sents):
                toks = [t for t, (a, b) in enumerate(offs) if cmask[w, t] == 1 and a >= cs and b <= ce and b > a]
                if toks:
                    sent_scores[si] = max(sent_scores[si], float(np.mean(sent_logits[w, toks])))
        order = [i for i in np.argsort(-sent_scores) if np.isfinite(sent_scores[i])][:top_sentences]
        supporting = [
            {
                "sentence_index": int(i),
                "char_start": sents[i][0],
                "char_end": sents[i][1],
                "text": sents[i][2],
                "score": float(1 / (1 + np.exp(-sent_scores[i]))),
                "url": url,
            }
            for i in order
        ]
        answerable = float(ans_p.max())
        if best[1] is None or answerable < self.answerable_threshold:
            return Evidence(None, float(1 - answerable), answerable, 0.0, None, supporting)
        w, si, ei, span_p, offs = best[1]
        cs, ce = offs[si][0], offs[ei][1]
        while cs < ce and context[cs].isspace():
            cs += 1
        sent_idx = next((k for k, (a, b, _) in enumerate(sents) if a <= cs < b), None)
        cit = Citation(url, title, doc_id, cs, ce, sent_idx, context[cs:ce])
        assert context[cit.char_start : cit.char_end] == cit.quote  # attribution invariant
        return Evidence(context[cs:ce], float(answerable * span_p) ** 0.5, answerable, span_p, cit, supporting)

    def extract_multi(
        self, question: str, documents: list[dict], conflict_threshold: float = 0.35, top_k: int = 5
    ) -> EvidenceResult:
        """Run extraction over several documents (dicts with text/url/title/doc_id)."""
        evs = [self.extract(question, d["text"], d.get("url"), d.get("title"), d.get("doc_id")) for d in documents]
        answered = sorted([e for e in evs if e.answer], key=lambda e: -e.confidence)
        conflicts: list[dict] = []
        strong = [e for e in answered if e.confidence >= conflict_threshold]
        for i in range(len(strong)):
            for j in range(i + 1, len(strong)):
                a, b = strong[i], strong[j]
                if normalize_answer(a.answer) != normalize_answer(b.answer) and token_f1(a.answer, b.answer) < 0.5:
                    conflicts.append(
                        {
                            "answer_a": a.answer,
                            "url_a": a.citation.url,
                            "answer_b": b.answer,
                            "url_b": b.citation.url,
                            "confidence_a": a.confidence,
                            "confidence_b": b.confidence,
                            "note": "Sources give different answers; verify before relying on either.",
                        }
                    )
        return EvidenceResult(question, answered[:top_k], unanswerable=not answered, conflicts=conflicts[:5])
