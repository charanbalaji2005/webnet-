"""Dataset loaders producing WebNet's unified record formats.

Retrieval record:  {"query", "positive", "negatives": [...], "group"}
QA record:         {"id", "question", "context", "answers": [{"text","answer_start"}], "title", "is_impossible"}
Text record:       {"text", "source"}

Hugging Face datasets are read with ``streaming=True`` so nothing has to fit in RAM.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from ..utils import read_json
from .registry import REGISTRY


# ------------------------------------------------------------------------- SQuAD 2.0
def load_squad(path: str | Path) -> list[dict]:
    """Flatten a SQuAD-format JSON file into QA records."""
    data = read_json(path)["data"]
    out = []
    for art in data:
        for pi, para in enumerate(art["paragraphs"]):
            for qa in para["qas"]:
                out.append(
                    {
                        "id": qa["id"],
                        "question": qa["question"].strip(),
                        "context": para["context"],
                        "answers": qa.get("answers", []),
                        "title": art["title"].replace("_", " "),
                        "is_impossible": bool(qa.get("is_impossible", False)),
                        "paragraph_id": f"{art['title']}#{pi}",
                    }
                )
    return out


def squad_passages(records: list[dict]) -> dict[str, dict]:
    """Unique passages keyed by paragraph id."""
    out: dict[str, dict] = {}
    for r in records:
        out.setdefault(r["paragraph_id"], {"id": r["paragraph_id"], "title": r["title"], "text": r["context"]})
    return out


# ------------------------------------------------------------- Hugging Face streaming
def _hf_stream(name: str, split: str, config: str | None = None):
    from datasets import load_dataset

    spec = REGISTRY.get(name)
    hf_id = spec.source if spec else name
    return load_dataset(hf_id, config or (spec.hf_config if spec else None), split=split, streaming=True)


def stream_ms_marco(split: str = "train") -> Iterator[dict]:
    for ex in _hf_stream("ms_marco", split):
        p = ex["passages"]
        pos = [t for t, s in zip(p["passage_text"], p["is_selected"]) if s]
        neg = [t for t, s in zip(p["passage_text"], p["is_selected"]) if not s]
        if pos:
            yield {"query": ex["query"], "positive": pos[0], "negatives": neg, "group": str(ex["query_id"])}


def stream_natural_questions(split: str = "train") -> Iterator[dict]:
    for ex in _hf_stream("natural_questions", split):
        doc = ex["document"]["tokens"]
        toks = [t for t, h in zip(doc["token"], doc["is_html"]) if not h]
        ctx = " ".join(toks[:400])
        short = ex["annotations"]["short_answers"]
        texts = [a["text"][0] for a in short if a["text"]] if short else []
        yield {
            "id": str(ex["id"]),
            "question": ex["question"]["text"],
            "context": ctx,
            "answers": [{"text": t, "answer_start": ctx.find(t)} for t in texts if ctx.find(t) >= 0],
            "title": ex["document"]["title"],
            "is_impossible": not texts,
        }


def stream_hotpot(split: str = "train") -> Iterator[dict]:
    for ex in _hf_stream("hotpot_qa", split):
        titles, sents = ex["context"]["title"], ex["context"]["sentences"]
        gold = set(ex["supporting_facts"]["title"])
        for t, ss in zip(titles, sents):
            yield {
                "query": ex["question"],
                "text": "".join(ss),
                "title": t,
                "relevant": t in gold,
                "group": ex["id"],
                "answer": ex["answer"],
            }


def stream_miracl(lang: str = "en", split: str = "train") -> Iterator[dict]:
    from datasets import load_dataset

    for ex in load_dataset("miracl/miracl", lang, split=split, streaming=True, trust_remote_code=False):
        if ex["positive_passages"]:
            yield {
                "query": ex["query"],
                "positive": ex["positive_passages"][0]["text"],
                "negatives": [p["text"] for p in ex["negative_passages"]],
                "group": ex["query_id"],
                "lang": lang,
            }


def stream_text(name: str = "wikipedia", split: str = "train", field: str = "text") -> Iterator[dict]:
    for ex in _hf_stream(name, split):
        yield {"text": ex[field], "source": name}


def stream_beir(subset: str) -> tuple[dict, dict, dict]:
    """Return (corpus, queries, qrels) for a BEIR subset (test split)."""
    from datasets import load_dataset

    corpus = {
        r["_id"]: {"title": r["title"], "text": r["text"]} for r in load_dataset(f"BeIR/{subset}", "corpus", split="corpus")
    }
    queries = {r["_id"]: r["text"] for r in load_dataset(f"BeIR/{subset}", "queries", split="queries")}
    qrels: dict[str, dict[str, int]] = {}
    for r in load_dataset(f"BeIR/{subset}-qrels", split="test"):
        qrels.setdefault(str(r["query-id"]), {})[str(r["corpus-id"])] = int(r["score"])
    return corpus, queries, qrels


# ----------------------------------------------------------------- local documents
TEXT_SUFFIXES = {".txt", ".md", ".rst", ".html", ".htm", ".json", ".jsonl"}


def load_local_documents(path: str | Path, max_bytes: int = 5_000_000) -> Iterator[dict]:
    """Yield {id, url, title, text, published} from a folder or a crawler JSONL file."""
    from ..indexing.html import extract_main_content

    p = Path(path)
    files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in TEXT_SUFFIXES)
    for f in files:
        if f.stat().st_size > max_bytes:
            continue
        suf = f.suffix.lower()
        if suf == ".jsonl":
            with open(f, encoding="utf-8", errors="replace") as fh:
                for i, line in enumerate(fh):
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    text = r.get("text") or r.get("content") or ""
                    if text.strip():
                        yield {
                            "id": r.get("id") or r.get("url") or f"{f}:{i}",
                            "url": r.get("url", f.resolve().as_uri()),
                            "title": r.get("title") or "",
                            "text": text,
                            "published": r.get("published") or r.get("date"),
                        }
            continue
        raw = f.read_text(encoding="utf-8", errors="replace")
        if suf in (".html", ".htm"):
            doc = extract_main_content(raw, f.resolve().as_uri())
            if doc["text"].strip():
                yield {
                    "id": str(f),
                    "url": f.resolve().as_uri(),
                    "title": doc["title"] or f.stem,
                    "text": doc["text"],
                    "published": doc.get("published"),
                }
        elif suf == ".json":
            r = json.loads(raw)
            items = r if isinstance(r, list) else [r]
            for i, it in enumerate(items):
                if isinstance(it, dict) and (it.get("text") or it.get("content")):
                    yield {
                        "id": it.get("id", f"{f}:{i}"),
                        "url": it.get("url", f.resolve().as_uri()),
                        "title": it.get("title", f.stem),
                        "text": it.get("text") or it.get("content"),
                        "published": it.get("published"),
                    }
        elif raw.strip():
            first = raw.strip().splitlines()[0].lstrip("# ").strip()
            yield {"id": str(f), "url": f.resolve().as_uri(), "title": first[:200] or f.stem, "text": raw, "published": None}
