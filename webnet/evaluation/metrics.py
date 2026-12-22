"""IR, QA and calibration metrics (implemented from their standard definitions)."""

from __future__ import annotations

import math

import numpy as np

from ..textutils import normalize_answer, token_f1


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / k if k else 0.0


def mrr_at_k(ranked: list[str], relevant: set[str], k: int = 10) -> float:
    for i, d in enumerate(ranked[:k], 1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], qrels: dict[str, float], k: int = 10) -> float:
    dcg = sum((2 ** qrels.get(d, 0) - 1) / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1))
    ideal = sorted(qrels.values(), reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(i + 1) for i, g in enumerate(ideal, 1))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision(ranked: list[str], relevant: set[str], k: int | None = None) -> float:
    hits, total = 0, 0.0
    for i, d in enumerate(ranked[:k] if k else ranked, 1):
        if d in relevant:
            hits += 1
            total += hits / i
    return total / len(relevant) if relevant else 0.0


def evaluate_run(
    run: dict[str, list[str]], qrels: dict[str, dict[str, float]], ks: tuple[int, ...] = (5, 10, 100)
) -> dict[str, float]:
    """Mean metrics over queries present in ``qrels`` (missing runs count as zero)."""
    acc: dict[str, list[float]] = {}

    def add(name: str, v: float) -> None:
        acc.setdefault(name, []).append(v)

    for qid, rels in qrels.items():
        ranked = run.get(qid, [])
        relevant = {d for d, g in rels.items() if g > 0}
        for k in ks:
            add(f"recall@{k}", recall_at_k(ranked, relevant, k))
        add("precision@10", precision_at_k(ranked, relevant, 10))
        add("mrr@10", mrr_at_k(ranked, relevant, 10))
        add("ndcg@10", ndcg_at_k(ranked, rels, 10))
        add("map@100", average_precision(ranked, relevant, 100))
    out = {k: float(np.mean(v)) for k, v in acc.items()}
    out["num_queries"] = len(qrels)
    return out


def exact_match(pred: str, golds: list[str]) -> float:
    return float(any(normalize_answer(pred) == normalize_answer(g) for g in golds)) if golds else float(pred == "")


def f1_score(pred: str, golds: list[str]) -> float:
    return max(token_f1(pred, g) for g in golds) if golds else float(pred == "")


def squad_v2_scores(preds: dict[str, str], gold: dict[str, list[str]]) -> dict[str, float]:
    """SQuAD 2.0 EM/F1; unanswerable gold == [] and is correct only if pred == ''."""
    em, f1, em_has, f1_has, em_no = [], [], [], [], []
    for qid, golds in gold.items():
        p = preds.get(qid, "")
        e, f = exact_match(p, golds), f1_score(p, golds)
        em.append(e)
        f1.append(f)
        (em_has if golds else em_no).append(e)
        if golds:
            f1_has.append(f)
    return {
        "exact_match": 100 * float(np.mean(em)),
        "f1": 100 * float(np.mean(f1)),
        "has_answer_em": 100 * float(np.mean(em_has)) if em_has else 0.0,
        "has_answer_f1": 100 * float(np.mean(f1_has)) if f1_has else 0.0,
        "no_answer_accuracy": 100 * float(np.mean(em_no)) if em_no else 0.0,
        "num_questions": len(gold),
    }


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    probs, labels = np.asarray(probs, float), np.asarray(labels, float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (probs > lo) & (probs <= hi) if lo > 0 else (probs >= lo) & (probs <= hi)
        if m.any():
            ece += m.mean() * abs(probs[m].mean() - labels[m].mean())
    return float(ece)


def latency_summary(latencies_s: list[float]) -> dict[str, float]:
    a = np.asarray(latencies_s) * 1000
    return {
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "mean_ms": float(a.mean()),
        "qps": float(1000 / a.mean()) if a.mean() > 0 else 0.0,
        "n": len(a),
    }


def binary_f1(pred: np.ndarray, gold: np.ndarray) -> float:
    pred, gold = np.asarray(pred).astype(bool), np.asarray(gold).astype(bool)
    tp = (pred & gold).sum()
    if tp == 0:
        return 0.0
    p, r = tp / pred.sum(), tp / gold.sum()
    return float(2 * p * r / (p + r))
