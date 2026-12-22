"""Build task-specific training data.

Supervision sources (stated honestly in model cards):
  * Embed / Rank / Extract: real relevance and answer labels from SQuAD 2.0 (and
    MS MARCO / NQ / MIRACL when available through the streaming loaders).
  * Query: *weak* labels from documented rules over real questions (answer-type intent,
    temporal regexes, capitalised-span entities), keyword labels from question/passage
    overlap, expansion targets from the answer sentence, synthetic typos, and synthetic
    compound queries for decomposition.
  * Trust: *weak* labels — real passages with programmatic corruptions (ads, clickbait,
    duplication, manipulative phrasing, suspicious URLs) scored by the transparent rules
    in ``webnet.models.trust``. A model trained this way distils those rules; it is not
    trained on human spam judgements unless a labelled web-spam dataset is supplied.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from ..models.query import rule_entities, rule_intent, rule_temporal
from ..models.trust import page_features, rule_quality, rule_signals
from ..retrieval.bm25 import BM25Index
from ..textutils import STOPWORDS, content_words, normalize_answer, split_sentences, words
from ..utils import write_json
from .processing import contamination_report, deduplicate, group_split, validate_relevance_labels


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path, limit: int | None = None) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
                if limit and len(out) >= limit:
                    break
    return out


# ---------------------------------------------------------------- SQuAD preparation
def prepare_squad(
    train_json: str | Path, dev_json: str | Path, out_dir: str | Path, seed: int = 13, num_hard_negatives: int = 7
) -> dict:
    """Split, deduplicate, check contamination, mine hard negatives and write all task files."""
    from .loaders import load_squad, squad_passages

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_all = load_squad(train_json)
    test = load_squad(dev_json)
    split = group_split([r["title"] for r in train_all], (0.9, 0.1, 0.0), seed)
    train = [r for r in train_all if r["title"] in split["train"]]
    val = [r for r in train_all if r["title"] in split["validation"]]
    stats: dict = {"seed": seed, "splits": {}}
    for name, recs in (("train", train), ("validation", val), ("test", test)):
        passages = list(squad_passages(recs).values())
        keep = set(deduplicate([p["text"] for p in passages], near=True))
        passages = [p for i, p in enumerate(passages) if i in keep]
        pid_ok = {p["id"] for p in passages}
        recs = [r for r in recs if r["paragraph_id"] in pid_ok]
        write_jsonl(out / f"{name}.qa.jsonl", recs)
        write_jsonl(out / f"{name}.passages.jsonl", passages)
        stats["splits"][name] = {
            "questions": len(recs),
            "answerable": sum(not r["is_impossible"] for r in recs),
            "passages": len(passages),
            "articles": len({r["title"] for r in recs}),
        }
        if name != "test":
            rows = mine_retrieval_records(recs, passages, num_hard_negatives, seed)
            stats["splits"][name]["retrieval_records"] = write_jsonl(out / f"{name}.retrieval.jsonl", rows)
            stats["splits"][name]["label_validation"] = validate_relevance_labels(rows)
    # Test isolation: titles disjoint + n-gram contamination between train text and test text.
    train_titles = {r["title"] for r in train} | {r["title"] for r in val}
    test_titles = {r["title"] for r in test}
    train_passages = [p["text"] for p in squad_passages(train).values()]
    test_passages = [p["text"] for p in squad_passages(test).values()]
    stats["test_isolation"] = {
        "shared_article_titles": sorted(train_titles & test_titles),
        "passage_contamination_13gram": contamination_report(train_passages, test_passages, 13),
    }
    write_json(out / "prepare_stats.json", stats)
    return stats


def mine_retrieval_records(recs: list[dict], passages: list[dict], k: int = 7, seed: int = 13) -> list[dict]:
    """Hard negatives: BM25 top-30 passages that are not the gold passage and do not contain the answer."""
    rng = random.Random(seed)
    pid_index = {p["id"]: i for i, p in enumerate(passages)}
    norm_passages = [normalize_answer(p["text"]) for p in passages]
    bm25 = BM25Index().fit([f"{p['title']} {p['text']}" for p in passages], [p["id"] for p in passages])
    rows = []
    for r in recs:
        if r["is_impossible"] or r["paragraph_id"] not in pid_index:
            continue
        answers = {normalize_answer(a["text"]) for a in r["answers"] if a["text"].strip()}
        scores = bm25.score(r["question"])
        hits = bm25.search(r["question"], 30)
        negs = []
        for idx, _ in hits:
            p = passages[idx]
            if p["id"] == r["paragraph_id"]:
                continue
            if any(a and a in norm_passages[idx] for a in answers):
                continue  # likely false negative
            negs.append(idx)
        rng.shuffle(negs)
        negs = negs[:k]
        while len(negs) < k:  # pad with random negatives
            j = rng.randrange(len(passages))
            if passages[j]["id"] != r["paragraph_id"] and j not in negs:
                negs.append(j)
        gold = passages[pid_index[r["paragraph_id"]]]
        rows.append(
            {
                "id": r["id"],
                "query": r["question"],
                "positive": gold["text"],
                "positive_title": gold["title"],
                "positive_id": gold["id"],
                "negatives": [passages[j]["text"] for j in negs],
                "negative_titles": [passages[j]["title"] for j in negs],
                "negative_ids": [passages[j]["id"] for j in negs],
                "positive_bm25": float(scores[pid_index[r["paragraph_id"]]]),
                "negative_bm25": [float(scores[j]) for j in negs],
                "positive_bm25_rank": int((scores > scores[pid_index[r["paragraph_id"]]]).sum()),
                "answers": sorted(answers),
                "group": r["title"],
            }
        )
    return rows


# ------------------------------------------------------------------ query labels
_TYPO_RNG = random.Random(7)


def add_typo(word: str, rng: random.Random = _TYPO_RNG) -> str:
    if len(word) < 5:
        return word
    i = rng.randrange(1, len(word) - 1)
    op = rng.choice(["swap", "drop", "dup", "sub"])
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    if op == "drop":
        return word[:i] + word[i + 1 :]
    if op == "dup":
        return word[:i] + word[i] + word[i:]
    return word[:i] + rng.choice("abcdefghijklmnopqrstuvwxyz") + word[i + 1 :]


def _spans(text: str, phrases: list[str]) -> list[list[int]]:
    out = []
    for ph in phrases:
        for m in re.finditer(re.escape(ph), text):
            out.append([m.start(), m.end()])
    return out


def build_query_examples(
    qa: list[dict], seed: int = 13, typo_rate: float = 0.15, compound_rate: float = 0.1, title_queries: bool = True
) -> list[dict]:
    rng = random.Random(seed)
    out = []
    by_title: dict[str, list[dict]] = {}
    for r in qa:
        by_title.setdefault(r["title"], []).append(r)
        q = r["question"]
        ctx_words = set(words(r["context"]))
        kw = [w for w in words(q, lower=False) if w.lower() not in STOPWORDS and w.lower() in ctx_words and len(w) > 2]
        expansion: list[str] = []
        if not r["is_impossible"] and r["answers"]:
            a0 = r["answers"][0]
            for s, e, sent in split_sentences(r["context"]):
                if s <= a0["answer_start"] < e:
                    qset = set(words(q))
                    expansion = [w for w in dict.fromkeys(content_words(sent)) if w not in qset][:24]
                    break
        if rng.random() < typo_rate:
            toks = q.split()
            cand = [i for i, t in enumerate(toks) if len(t) >= 5 and t.isalpha()]
            if cand:
                i = rng.choice(cand)
                toks[i] = add_typo(toks[i], rng)
                q = " ".join(toks)
        out.append(
            {
                "query": q,
                "intent": rule_intent(r["question"]),
                "temporal": rule_temporal(r["question"]),
                "ambiguity": 0,
                "entity_spans": _spans(q, rule_entities(q)),
                "keyword_spans": _spans(q, kw),
                "split_chars": [],
                "expansion": expansion,
            }
        )
    if title_queries:  # bare entity names are under-specified => ambiguous
        for title in by_title:
            out.append(
                {
                    "query": title,
                    "intent": "other",
                    "temporal": "none",
                    "ambiguity": 1,
                    "entity_spans": [[0, len(title)]] if title[:1].isupper() else [],
                    "keyword_spans": [[0, len(title)]],
                    "split_chars": [],
                    "expansion": [],
                }
            )
    titles = list(by_title)
    n_comp = int(compound_rate * len(qa))
    for _ in range(n_comp):
        grp = by_title[rng.choice(titles)]
        if len(grp) < 2:
            continue
        a, b = rng.sample(grp, 2)
        qa_, qb = a["question"].rstrip(" ?"), b["question"].rstrip(" ?")
        joiner = rng.choice([" and ", ", and ", "; "])
        q = qa_ + joiner + qb[0].lower() + qb[1:] + "?"
        # label the first character of the second sub-question as a split point
        out.append(
            {
                "query": q,
                "intent": None,
                "temporal": None,
                "ambiguity": None,
                "entity_spans": None,
                "keyword_spans": None,
                "split_chars": [len(qa_) + len(joiner)],
                "expansion": None,
                "compound": True,
            }
        )
    rng.shuffle(out)
    return out


# ------------------------------------------------------------------ trust labels
_BENIGN_SITES = ["library", "museum", "encyclopedia", "university", "archive", "institute", "society", "journal"]
_ADS = [
    "Advertisement",
    "Sponsored content",
    "Buy now and save!",
    "Click here for a promo code",
    "Shop now - free shipping",
    "Subscribe now for exclusive deals",
    "Order now while supplies last",
]
_CLICK = [
    "You won't believe what happened next!",
    "This one weird trick will blow your mind!",
    "SHOCKING: the truth they don't tell you!",
    "Top 10 facts that will blow your mind",
    "Doctors hate this!",
]
_MANIP = [
    "Act now - limited time only!",
    "Guaranteed results, 100% free!",
    "Last chance, don't miss out!",
    "This miracle secret they hide from you is risk-free!",
    "Urgent: exclusive offer, once in a lifetime!",
]


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60]


def corrupt_page(text: str, title: str, rng: random.Random) -> tuple[str, str]:
    sents = [s for _, _, s in split_sentences(text)] or [text]
    url = f"https://www.{rng.choice(_BENIGN_SITES)}{rng.randint(1, 99)}.org/articles/{_slug(title)}"
    ops = rng.sample(["ads", "clickbait", "dup", "manip", "url", "caps", "truncate", "byline", "cite"], k=rng.randint(1, 4))
    if "ads" in ops:
        for _ in range(rng.randint(2, 5)):
            sents.insert(rng.randrange(len(sents) + 1), rng.choice(_ADS))
    if "clickbait" in ops:
        sents.insert(0, rng.choice(_CLICK))
    if "dup" in ops and len(sents) > 1:
        sents += rng.sample(sents, k=max(1, len(sents) // 2))
    if "manip" in ops:
        sents.insert(rng.randrange(len(sents) + 1), rng.choice(_MANIP))
        sents.append(rng.choice(_MANIP))
    if "caps" in ops:
        sents = [s.upper() if rng.random() < 0.4 else s for s in sents]
    if "truncate" in ops:
        sents = sents[: max(1, len(sents) // 4)]
    if "url" in ops:
        url = f"http://{'-'.join(rng.sample(_BENIGN_SITES, 3))}-free{rng.randint(10000, 99999)}.{rng.choice(['xyz', 'top', 'click', 'tk'])}/{_slug(title)}"
    if "byline" in ops:
        sents.insert(0, f"By {rng.choice(['Maria', 'John', 'Aisha', 'Wei'])} {rng.choice(['Lopez', 'Smith', 'Khan', 'Chen'])}.")
        sents.append("About us | Contact us | Editorial standards | © Publisher.")
    if "cite" in ops:
        sents = [s + (f" [{i + 1}]" if rng.random() < 0.4 else "") for i, s in enumerate(sents)]
        sents.append("According to a study published in the Journal of Applied Research (doi:10.0000/example).")
    return " ".join(sents), url


def build_trust_examples(
    passages: list[dict], seed: int = 13, corrupt_rate: float = 0.6, signal_threshold: float = 0.5
) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for p in passages:
        if rng.random() < corrupt_rate:
            text, url = corrupt_page(p["text"], p["title"], rng)
        else:
            text = p["text"]
            url = f"https://www.{rng.choice(_BENIGN_SITES)}{rng.randint(1, 99)}.org/articles/{_slug(p['title'])}"
        f = page_features(text, url)
        sig = rule_signals(f)
        out.append(
            {
                "text": text,
                "url": url,
                "title": p["title"],
                "signals": [int(v >= signal_threshold) for v in sig.values()],
                "quality": int(rule_quality(sig) >= 0.5),
                "features": f.tolist(),
            }
        )
    return out


def rng_split(rows: list, frac: float = 0.1, seed: int = 13) -> tuple[list, list]:
    idx = np.random.default_rng(seed).permutation(len(rows))
    cut = int(len(rows) * frac)
    return [rows[i] for i in idx[cut:]], [rows[i] for i in idx[:cut]]
