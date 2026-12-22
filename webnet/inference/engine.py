"""WebNet — the unified search pipeline ("WebNet-Base").

    engine = WebNet.from_pretrained("USERNAME/WebNet-Base")   # or a local folder
    engine.index("./documents")                                  # build/extend a local index
    for r in engine.search("How does GPU kernel optimization work?", top_k=5):
        print(r.title, r.url, r.relevance_score, r.evidence)

Pipeline: query understanding -> BM25 (Tantivy) + dense (FAISS) retrieval -> cheap
signals -> AMRA (adaptive weights, early exit, candidate selection) -> cross-encoder
reranking and evidence extraction on selected candidates -> source-quality estimates.
Every component loads lazily and the engine degrades gracefully (e.g. rules-based query
analysis, RRF ranking) when a component is absent.

Live web search needs either a configured index (``index`` / crawler output) or an
external search provider; the model weights themselves cannot access the internet.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..models.amra import AMRA
from ..retrieval.fusion import fixed_weight_hybrid, reciprocal_rank_fusion
from ..utils import logger, read_json, select_device, write_json
from .signals import compute_signals

COMPONENTS = ("query", "embed", "rank", "trust", "extract")
PIPELINE_FILE = "webnet_pipeline.json"


@dataclass
class SearchResult:
    title: str
    url: str | None
    doc_id: str
    passage: str
    relevance_score: float
    semantic_score: float | None
    lexical_score: float | None
    rerank_score: float | None
    source_quality: float | None
    source_quality_uncertainty: float | None
    published: str | None
    evidence: dict | None
    citation: dict
    confidence: float
    uncertainty: float | None = None
    signals: dict = field(default_factory=dict)
    signal_weights: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def __repr__(self) -> str:
        return f"SearchResult(title={self.title!r}, url={self.url!r}, score={self.relevance_score:.3f})"


class WebNet:
    def __init__(
        self,
        model_dir: str | Path | None = None,
        index_dir: str | Path | None = None,
        device: str | None = None,
        provider=None,
        components: tuple[str, ...] = COMPONENTS,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir else None
        self.device = str(select_device(device))
        self.components = components
        self._cache: dict[str, object] = {}
        self._index = None
        self.index_dir = Path(index_dir) if index_dir else None
        self.provider = provider
        self.pipeline_cfg = (
            read_json(self.model_dir / PIPELINE_FILE) if self.model_dir and (self.model_dir / PIPELINE_FILE).exists() else {}
        )

    # ---------------------------------------------------------------- loading
    @classmethod
    def from_pretrained(
        cls,
        name_or_path: str,
        index_dir: str | None = None,
        device: str | None = None,
        revision: str | None = None,
        provider=None,
        **kw,
    ) -> WebNet:
        p = Path(name_or_path)
        if not p.exists():
            from huggingface_hub import snapshot_download

            p = Path(snapshot_download(name_or_path, revision=revision))
        return cls(p, index_dir=index_dir, device=device, provider=provider, **kw)

    def _component_dir(self, name: str) -> Path | None:
        if self.model_dir is None or name not in self.components:
            return None
        d = self.model_dir / name
        return d if (d / "config.json").exists() else None

    def _get(self, name: str):
        if name in self._cache:
            return self._cache[name]
        obj = None
        d = self._component_dir(name)
        if name == "query":
            from ..models.query import QueryAnalyzer

            obj = QueryAnalyzer.from_pretrained(d, self.device) if d else QueryAnalyzer()
        elif d is not None:
            if name == "embed":
                from ..models.embed import Embedder

                obj = Embedder.from_pretrained(d, self.device)
            elif name == "rank":
                from ..models.rank import Reranker

                obj = Reranker.from_pretrained(d, self.device)
            elif name == "trust":
                from ..models.trust import TrustEstimator

                obj = TrustEstimator.from_pretrained(d, self.device)
            elif name == "extract":
                from ..models.extract import EvidenceExtractor

                obj = EvidenceExtractor.from_pretrained(d, self.device)
        elif name == "trust":
            from ..models.trust import TrustEstimator

            obj = TrustEstimator()  # transparent rules fallback
        elif name == "amra" and self.model_dir and (self.model_dir / "amra" / "amra.safetensors").exists():
            obj = AMRA.load(self.model_dir / "amra")
        self._cache[name] = obj
        if obj is not None:
            logger.info("loaded component %s", name)
        return obj

    @property
    def query_analyzer(self):
        return self._get("query")

    @property
    def embedder(self):
        return self._get("embed")

    @property
    def reranker(self):
        return self._get("rank")

    @property
    def trust(self):
        return self._get("trust")

    @property
    def extractor(self):
        return self._get("extract")

    @property
    def amra(self) -> AMRA | None:
        return self._get("amra")

    # ---------------------------------------------------------------- indexing
    def _open_index(self, create: bool = False):
        if self._index is None:
            if self.index_dir is None:
                if not create:
                    return None
                self.index_dir = Path("webnet_index")
            from ..indexing.manager import IndexManager

            self._index = IndexManager(self.index_dir, embedder=self.embedder, trust_estimator=self.trust)
        return self._index

    def index(self, source, index_dir: str | Path | None = None) -> dict:
        """Index a folder / crawler JSONL file, or an iterable of document dicts."""
        if index_dir is not None:
            self.index_dir, self._index = Path(index_dir), None
        idx = self._open_index(create=True)
        if isinstance(source, (str, Path)):
            from ..datasets.loaders import load_local_documents

            docs = load_local_documents(source)
        else:
            docs = source
        return idx.add_documents(docs)

    def delete(self, ext_ids: list[str]) -> int:
        idx = self._open_index()
        return idx.delete_documents(ext_ids) if idx else 0

    def save_pretrained(self, out_dir: str | Path) -> None:
        """Write the WebNet-Base layout (sub-model folders + AMRA + pipeline config)."""
        import shutil

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name in COMPONENTS:
            d = self._component_dir(name)
            if d is not None and d.resolve() != (out / name).resolve():
                shutil.copytree(d, out / name, dirs_exist_ok=True)
        if self.amra is not None:
            self.amra.save(out / "amra")
        write_json(out / PIPELINE_FILE, {**self.pipeline_cfg, "components": [c for c in COMPONENTS if (out / c).exists()]})

    # ------------------------------------------------------------------ search
    def _candidates(self, query_text: str, depth: int) -> list[dict]:
        idx = self._open_index()
        if idx is None:
            if self.provider is None:
                raise RuntimeError(
                    "No search index or provider configured. Call engine.index('./documents') (or point index_dir at a "
                    "crawler index), or pass provider=... (see webnet.inference.providers). Model weights alone cannot "
                    "search the live web."
                )
            return self._provider_candidates(query_text, depth)
        lex = idx.lexical.search(query_text, depth)
        dense_hits: list[tuple[int, float]] = []
        qvec = None
        if self.embedder is not None and idx.dense is not None and len(idx.dense):
            qvec = self.embedder.encode_queries([query_text])[0]
            s, i = idx.dense.search(qvec[None], depth)
            dense_hits = [(int(a), float(b)) for a, b in zip(i[0], s[0]) if a >= 0]
        ids = list(dict.fromkeys([c for c, _ in lex] + [c for c, _ in dense_hits]))
        rows = idx.store.get_chunks(ids)
        lex_map, dense_map = dict(lex), dict(dense_hits)
        if qvec is not None:  # exact cosine for lexical-only candidates
            missing = [c for c in ids if c not in dense_map]
            for c, v in idx.dense.get_vectors(missing).items():
                dense_map[c] = float(np.dot(v, qvec))
        out = []
        for c in ids:
            if c not in rows:
                continue
            r = rows[c]
            out.append(
                {
                    "chunk_id": c,
                    "text": r["chunk_text"],
                    "title": r["title"] or "",
                    "url": r["url"],
                    "doc_id": r["ext_id"],
                    "published": r["published"],
                    "trust": r["trust"],
                    "char_start": r["char_start"],
                    "char_end": r["char_end"],
                    "doc_text": r["doc_text"],
                    "bm25": lex_map.get(c),
                    "dense": dense_map.get(c),
                    "lex_rank": next((k for k, (cc, _) in enumerate(lex) if cc == c), None),
                    "dense_rank": next((k for k, (cc, _) in enumerate(dense_hits) if cc == c), None),
                }
            )
        return out

    def _provider_candidates(self, query_text: str, depth: int, *, live: bool = False) -> list[dict]:
        from .providers import live_documents
        from ..retrieval.bm25 import BM25Index

        hits = live_documents(query_text, depth, self.provider) if live else self.provider.search(query_text, depth)
        docs = [d for d in hits if d.get("text")]
        bm = BM25Index().fit([f"{d['title']} {d['text']}" for d in docs]).score(query_text) if docs else []
        dense = [None] * len(docs)
        if self.embedder is not None and docs:
            q = self.embedder.encode_queries([query_text])[0]
            dense = (self.embedder.encode_documents([d["text"] for d in docs], titles=[d["title"] for d in docs]) @ q).tolist()
        trust = self.trust.estimate_batch([d["text"] for d in docs], [d["url"] for d in docs], mc_samples=4) if docs else []
        return [
            {
                "chunk_id": i,
                "text": d["text"],
                "title": d["title"],
                "url": d["url"],
                "doc_id": d["url"],
                "published": d.get("published"),
                "trust": trust[i].to_dict(),
                "char_start": 0,
                "char_end": len(d["text"]),
                "doc_text": d["text"],
                "bm25": float(bm[i]),
                "dense": dense[i],
                "lex_rank": i,
                "dense_rank": i,
            }
            for i, d in enumerate(docs)
        ]

    def search(
        self,
        query: str,
        top_k: int = 10,
        mode: str = "auto",
        depth: int = 100,
        extract: bool = True,
        group_by_document: bool = True,
        early_exit: bool = True,
        live: bool = False,
    ) -> list[SearchResult]:
        """Search the configured index. ``mode``: auto | amra | rerank | rrf | hybrid | bm25 | dense."""
        t0 = time.perf_counter()
        qa = self.query_analyzer.analyze(query)
        qtext = qa.corrected_query
        cands = self._provider_candidates(query, depth, live=True) if live else self._candidates(qtext, depth)
        if not cands:
            return []
        if mode == "auto":
            mode = "amra" if self.amra is not None else ("rerank" if self.reranker is not None else "rrf")
        n = len(cands)
        bm25 = np.array([c["bm25"] if c["bm25"] is not None else 0.0 for c in cands])
        dense = np.array([c["dense"] if c["dense"] is not None else -1.0 for c in cands])
        quality = [c["trust"]["quality"] if c.get("trust") else None for c in cands]
        rerank_p = np.full(n, np.nan)
        evid = np.full(n, np.nan)
        weights_out: dict = {}
        uncertainty = np.full(n, np.nan)
        lex_rank = [c["chunk_id"] for c in sorted([c for c in cands if c["lex_rank"] is not None], key=lambda c: c["lex_rank"])]
        dense_rank = [
            c["chunk_id"] for c in sorted([c for c in cands if c["dense_rank"] is not None], key=lambda c: c["dense_rank"])
        ]
        pos = {c["chunk_id"]: i for i, c in enumerate(cands)}
        if mode == "bm25":
            order = np.argsort(-bm25)
            final = bm25
        elif mode == "dense":
            order = np.argsort(-dense)
            final = dense
        elif mode in ("rrf", "rerank"):
            fused = reciprocal_rank_fusion([lex_rank, dense_rank])
            final = np.zeros(n)
            for cid, s in fused:
                final[pos[cid]] = s
            order = np.argsort(-final)
            if mode == "rerank" and self.reranker is not None:
                from ..models.rank import adaptive_depth
                from ..training.collators import rank_features

                k = adaptive_depth(qa.complexity, final[order].tolist(), min_k=min(10, n), max_k=min(50, n))
                sel = order[:k]
                f, fm = rank_features(bm25[sel].tolist(), [cands[i]["text"] for i in sel], trust=[quality[i] for i in sel])
                out = self.reranker.score(qtext, [cands[i]["text"] for i in sel], [cands[i]["title"] for i in sel], f, fm)
                rerank_p[sel] = out["scores"]
                order = np.concatenate([sel[np.argsort(-out["scores"])], order[k:]])
                final = np.zeros(n)
                final[order] = np.linspace(1, 0, n)
                final[sel] = out["scores"]
        elif mode == "hybrid":
            lex = {c["chunk_id"]: c["bm25"] for c in cands if c["bm25"] is not None}
            den = {c["chunk_id"]: c["dense"] for c in cands if c["dense"] is not None}
            final = np.zeros(n)
            for cid, s in fixed_weight_hybrid(lex, den, 0.5):
                final[pos[cid]] = s
            order = np.argsort(-final)
        elif mode == "amra":
            amra = self.amra
            if amra is None:
                raise RuntimeError("AMRA weights not found in the model folder")
            names = amra.config.signals
            qf = np.asarray(qa.feature_vector(self._labels("intent"), self._labels("temporal")), np.float32)
            texts = [c["text"] for c in cands]
            sig, av = compute_signals(
                names, qa.intent, qa.temporal_intent, texts, bm25, dense, quality, [c["published"] for c in cands]
            )
            cheap = amra.rank(qf, sig, av)
            order = np.argsort(-cheap["score"])
            final = cheap["score"].copy()
            uncertainty = cheap["uncertainty"]
            weights_out = dict(zip(names, cheap["weights"].round(4).tolist()))
            exited = early_exit and amra.should_exit_early(cheap["score"], cheap["probability"])
            if not exited and (self.reranker is not None or self.extractor is not None):
                sel = amra.select_candidates(cheap["probability"])
                sub = [cands[i] for i in sel]
                rr = ev = None
                if self.reranker is not None and "rerank" in names:
                    from ..training.collators import rank_features

                    f, fm = rank_features(bm25[sel].tolist(), [c["text"] for c in sub], trust=[quality[i] for i in sel])
                    rr = self.reranker.score(qtext, [c["text"] for c in sub], [c["title"] for c in sub], f, fm)["scores"]
                    rerank_p[sel] = rr
                if self.extractor is not None and "evidence" in names:
                    ev = np.array([self.extractor.extract(qtext, c["text"]).confidence for c in sub], np.float32)
                    evid[sel] = ev
                s2, a2 = compute_signals(
                    names,
                    qa.intent,
                    qa.temporal_intent,
                    [c["text"] for c in sub],
                    bm25[sel],
                    dense[sel],
                    [quality[i] for i in sel],
                    [c["published"] for c in sub],
                    rr,
                    ev,
                )
                full = amra.rank(qf, s2, a2)
                inner = np.argsort(-full["score"])
                order = np.concatenate([sel[inner], [i for i in order if i not in set(sel.tolist())]])
                final = np.zeros(n)
                final[order] = np.linspace(0.0, -1.0, n) + 1.0  # cascade position for non-selected
                final[sel] = 1.0 + full["score"]  # selected candidates rank above the rest
                uncertainty[sel] = full["uncertainty"]
                weights_out = dict(zip(names, full["weights"].round(4).tolist()))
        else:
            raise ValueError(f"unknown mode {mode}")

        results: list[SearchResult] = []
        seen_docs: set[str] = set()
        for i in order:
            c = cands[int(i)]
            if group_by_document and c["doc_id"] in seen_docs:
                continue
            seen_docs.add(c["doc_id"])
            results.append(
                self._result(
                    c,
                    float(final[i]),
                    bm25[i],
                    dense[i],
                    rerank_p[i],
                    uncertainty[i],
                    qtext,
                    extract and self.extractor is not None,
                    weights_out,
                )
            )
            if len(results) >= top_k:
                break
        logger.info("search %r mode=%s candidates=%d %.1fms", query, mode, n, 1000 * (time.perf_counter() - t0))
        return results

    def _labels(self, kind: str) -> list[str]:
        qa = self.query_analyzer
        if getattr(qa, "model", None) is not None:
            return getattr(qa.model.config, f"{kind}_labels")
        from ..models.configuration_webnet import DEFAULT_INTENT_LABELS, DEFAULT_TEMPORAL_LABELS

        return DEFAULT_INTENT_LABELS if kind == "intent" else DEFAULT_TEMPORAL_LABELS

    def _result(
        self,
        c: dict,
        score: float,
        bm25: float,
        dense: float,
        rerank: float,
        unc: float,
        qtext: str,
        do_extract: bool,
        weights: dict,
    ) -> SearchResult:
        evidence = None
        conf = float(1 / (1 + np.exp(-4 * (score - 0.5)))) if np.isfinite(score) else 0.0
        if np.isfinite(rerank):
            conf = float(rerank)
        if do_extract:
            ev = self.extractor.extract(qtext, c["text"], c["url"], c["title"], c["doc_id"])
            evidence = ev.to_dict()
            if ev.citation is not None:  # shift chunk-relative offsets to document offsets
                cs = c["char_start"] + ev.citation.char_start
                ce = c["char_start"] + ev.citation.char_end
                assert c["doc_text"][cs:ce] == ev.citation.quote
                evidence["citation"]["char_start"], evidence["citation"]["char_end"] = cs, ce
            for sup in evidence.get("supporting_sentences", []):
                sup["char_start"] += c["char_start"]
                sup["char_end"] += c["char_start"]
        trust = c.get("trust") or {}
        return SearchResult(
            title=c["title"],
            url=c["url"],
            doc_id=c["doc_id"],
            passage=c["text"],
            relevance_score=score,
            semantic_score=None if dense < -0.999 else float(dense),
            lexical_score=float(bm25),
            rerank_score=None if not np.isfinite(rerank) else float(rerank),
            source_quality=trust.get("quality"),
            source_quality_uncertainty=trust.get("uncertainty"),
            published=c["published"],
            evidence=evidence,
            citation={
                "url": c["url"],
                "title": c["title"],
                "doc_id": c["doc_id"],
                "char_start": c["char_start"],
                "char_end": c["char_end"],
            },
            confidence=conf,
            uncertainty=None if not np.isfinite(unc) else float(unc),
            signal_weights=weights,
        )
