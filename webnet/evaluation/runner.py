"""Benchmark runner: retrieval, reranking, AMRA experiments + ablations, extraction,
efficiency. Writes JSON, CSV and PNG files under ``benchmarks/``. All numbers written
are measured by this code on the stated data; nothing is hard-coded.

Protocol (SQuAD 2.0 passage retrieval):
  * corpus  = all test passages (official dev set, 1,204 paragraphs, 35 articles)
  * queries = answerable test questions; qrels = the gold paragraph
  * first stage evaluated on all queries; second-stage systems rerank the same candidate
    set C(q) = BM25@20 ∪ dense@20 (ordered by RRF) on a fixed random query subset
  * AMRA is trained on validation-split queries only (articles disjoint from train/test)
"""

from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from ..datasets.builders import read_jsonl
from ..models.amra import AMRA, AMRAConfig
from ..retrieval.bm25 import BM25Index
from ..retrieval.fusion import fixed_weight_hybrid, reciprocal_rank_fusion
from ..utils import logger, memory_stats, write_json
from .metrics import evaluate_run, expected_calibration_error, latency_summary, mrr_at_k, squad_v2_scores

SIGNALS = ["semantic", "keyword", "quality", "temporal", "evidence", "completeness", "intent", "rerank"]


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def paired_permutation_test(a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 0) -> float:
    """Two-sided paired randomisation test on per-query metric differences."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a) - np.asarray(b)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n, len(d)))
    return float(((np.abs((signs * d).mean(1)) >= obs - 1e-12).sum() + 1) / (n + 1))


def bootstrap_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# --------------------------------------------------------------------- loading
def _load_components(base: str):
    from ..models.embed import Embedder
    from ..models.extract import EvidenceExtractor
    from ..models.query import QueryAnalyzer
    from ..models.rank import Reranker
    from ..models.trust import TrustEstimator

    b = Path(base)
    comp = {}
    comp["embed"] = Embedder.from_pretrained(b / "embed") if (b / "embed" / "config.json").exists() else None
    comp["rank"] = Reranker.from_pretrained(b / "rank") if (b / "rank" / "config.json").exists() else None
    comp["extract"] = EvidenceExtractor.from_pretrained(b / "extract") if (b / "extract" / "config.json").exists() else None
    comp["query"] = QueryAnalyzer.from_pretrained(b / "query") if (b / "query" / "config.json").exists() else QueryAnalyzer()
    comp["trust"] = TrustEstimator.from_pretrained(b / "trust") if (b / "trust" / "config.json").exists() else TrustEstimator()
    return comp


class SplitData:
    def __init__(self, data_dir: str, split: str) -> None:
        d = Path(data_dir)
        self.passages = read_jsonl(d / f"{split}.passages.jsonl")
        self.pid = [p["id"] for p in self.passages]
        qa = [r for r in read_jsonl(d / f"{split}.qa.jsonl") if not r["is_impossible"]]
        self.queries = [
            {"id": r["id"], "query": r["question"], "gold": r["paragraph_id"], "answers": [a["text"] for a in r["answers"]]}
            for r in qa
        ]
        self.qa_all = read_jsonl(d / f"{split}.qa.jsonl")
        self.bm25 = BM25Index().fit([f"{p['title']} {p['text']}" for p in self.passages], self.pid)


def first_stage(data: SplitData, comp: dict, depth: int = 100) -> dict:
    """BM25, dense, RRF and fixed hybrid runs for every query."""
    qs = [q["query"] for q in data.queries]
    out = {"bm25": {}, "dense": {}, "rrf": {}, "hybrid": {}, "_scores": {}}
    P = Q = None
    if comp["embed"] is not None:
        P = comp["embed"].encode_documents(
            [p["text"] for p in data.passages], titles=[p["title"] for p in data.passages], use_cache=False
        )
        Q = comp["embed"].encode_queries(qs, use_cache=False)
    for i, q in enumerate(data.queries):
        bm = data.bm25.score(q["query"])
        top_b = np.argsort(-bm)[:depth]
        out["bm25"][q["id"]] = [data.pid[j] for j in top_b]
        den = (Q[i] @ P.T) if P is not None else np.zeros(len(data.pid))
        top_d = np.argsort(-den)[:depth]
        out["dense"][q["id"]] = [data.pid[j] for j in top_d]
        out["rrf"][q["id"]] = [d for d, _ in reciprocal_rank_fusion([out["bm25"][q["id"]], out["dense"][q["id"]]])][:depth]
        lex = {data.pid[j]: float(bm[j]) for j in top_b}
        dn = {data.pid[j]: float(den[j]) for j in top_d}
        out["hybrid"][q["id"]] = [d for d, _ in fixed_weight_hybrid(lex, dn, 0.5)][:depth]
        out["_scores"][q["id"]] = (bm, den)
    return out


def build_candidates(data: SplitData, fs: dict, comp: dict, queries: list[dict], k: int = 20) -> list[dict]:
    """Candidate sets with every signal precomputed (cheap + expensive)."""
    pidx = {p: i for i, p in enumerate(data.pid)}
    trust_cache: dict[str, float] = {}
    res = []
    t_rr = t_ev = 0.0
    for qi, q in enumerate(queries):
        # union of BM25 top-k and dense top-k, ordered by their RRF rank (same set for every system)
        pool = set(fs["bm25"][q["id"]][:k]) | set(fs["dense"][q["id"]][:k])
        cand_ids = [d for d in fs["rrf"][q["id"]] if d in pool]
        idx = [pidx[c] for c in cand_ids]
        bm, den = fs["_scores"][q["id"]]
        texts = [data.passages[i]["text"] for i in idx]
        titles = [data.passages[i]["title"] for i in idx]
        missing = [c for c in cand_ids if c not in trust_cache]
        if missing:
            reps = comp["trust"].estimate_batch(
                [data.passages[pidx[c]]["text"] for c in missing], mc_samples=4 if comp["trust"].model is not None else 1
            )
            for c, r in zip(missing, reps):
                trust_cache[c] = r.quality
        qa = comp["query"].analyze(q["query"])
        t0 = time.perf_counter()
        rr = None
        if comp["rank"] is not None:
            from ..training.collators import rank_features

            f, fm = rank_features([float(bm[i]) for i in idx], texts)
            rr = comp["rank"].score(q["query"], texts, titles, f, fm)["scores"]
        t_rr += time.perf_counter() - t0
        t0 = time.perf_counter()
        ev = None
        if comp["extract"] is not None:
            ev = np.array([s["confidence"] for s in comp["extract"].score_batch([q["query"]] * len(texts), texts)], np.float32)
        t_ev += time.perf_counter() - t0
        from ..inference.signals import compute_signals

        sig, av = compute_signals(
            SIGNALS,
            qa.intent,
            qa.temporal_intent,
            texts,
            bm[idx],
            den[idx],
            [trust_cache[c] for c in cand_ids],
            [None] * len(idx),
            rr,
            ev,
        )
        res.append(
            {
                "id": q["id"],
                "gold": q["gold"],
                "cands": cand_ids,
                "labels": [float(c == q["gold"]) for c in cand_ids],
                "qfeat": qa.feature_vector(_labels(comp, "intent"), _labels(comp, "temporal")),
                "signals": sig,
                "avail": av,
                "intent": qa.intent,
            }
        )
        if (qi + 1) % 100 == 0:
            logger.info("candidates %d/%d", qi + 1, len(queries))
    return res, {"rerank_seconds": t_rr, "evidence_seconds": t_ev}


def _labels(comp, kind):
    m = getattr(comp["query"], "model", None)
    if m is not None:
        return getattr(m.config, f"{kind}_labels")
    from ..models.configuration_webnet import DEFAULT_INTENT_LABELS, DEFAULT_TEMPORAL_LABELS

    return DEFAULT_INTENT_LABELS if kind == "intent" else DEFAULT_TEMPORAL_LABELS


def _tensors(cands: list[dict], signals: list[str], zero_qfeat: bool = False):
    cols = [SIGNALS.index(s) for s in signals]
    k = max(len(c["cands"]) for c in cands)
    B = len(cands)
    S = np.zeros((B, k, len(cols)), np.float32)
    A = np.zeros((B, k, len(cols)), np.float32)
    Y = np.zeros((B, k), np.float32)
    M = np.zeros((B, k), np.float32)
    Qf = np.zeros((B, 16), np.float32)
    for b, c in enumerate(cands):
        n = len(c["cands"])
        S[b, :n] = c["signals"][:, cols]
        A[b, :n] = c["avail"][:, cols]
        Y[b, :n] = c["labels"]
        M[b, :n] = 1
        if not zero_qfeat:
            Qf[b] = c["qfeat"]
    return [torch.tensor(x) for x in (Qf, S, A, Y, M)]


def train_amra(
    cands: list[dict], signals: list[str], epochs: int = 60, lr: float = 0.01, seed: int = 0, query_conditioned: bool = True
) -> AMRA:
    torch.manual_seed(seed)
    model = AMRA(AMRAConfig(signals=list(signals)))
    Qf, S, A, Y, M = _tensors(cands, signals, zero_qfeat=not query_conditioned)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        perm = rng.permutation(len(cands))
        for i in range(0, len(perm), 64):
            b = torch.tensor(perm[i : i + 64])
            out = model(Qf[b], S[b], A[b])
            loss = model.loss(out, Y[b], M[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    model.query_conditioned = query_conditioned
    return model


def amra_scores(model: AMRA, cands: list[dict], signals: list[str]) -> dict[str, np.ndarray]:
    Qf, S, A, _, M = _tensors(cands, signals, zero_qfeat=not getattr(model, "query_conditioned", True))
    with torch.no_grad():
        out = model(Qf, S, A)
    return {k: v.numpy() for k, v in out.items()}


def _per_query_rr(cands: list[dict], scores: np.ndarray) -> np.ndarray:
    rr = []
    for b, c in enumerate(cands):
        n = len(c["cands"])
        order = np.argsort(-scores[b, :n], kind="stable")
        rr.append(mrr_at_k([c["cands"][j] for j in order], {c["gold"]}, 10))
    return np.asarray(rr)


def _rerank_metrics(cands: list[dict], scores: np.ndarray) -> dict:
    run, qrels = {}, {}
    for b, c in enumerate(cands):
        n = len(c["cands"])
        order = np.argsort(-scores[b, :n], kind="stable")
        run[c["id"]] = [c["cands"][j] for j in order]
        qrels[c["id"]] = {c["gold"]: 1}
    m = evaluate_run(run, qrels, ks=(1, 5, 10))
    return {k: m[k] for k in ("mrr@10", "ndcg@10", "recall@1", "recall@5", "recall@10")}


def _signal_matrix(cands: list[dict], name: str) -> np.ndarray:
    k = max(len(c["cands"]) for c in cands)
    out = np.full((len(cands), k), -np.inf, np.float32)
    j = SIGNALS.index(name)
    for b, c in enumerate(cands):
        n = len(c["cands"])
        out[b, :n] = c["signals"][:, j]
    return out


def amra_experiments(train_c: list[dict], test_c: list[dict], out: Path, seeds: tuple[int, ...] = (0, 1, 2)) -> dict:
    present = [s for s in SIGNALS if any(c["avail"][:, SIGNALS.index(s)].any() for c in train_c)]
    k = max(len(c["cands"]) for c in test_c)
    rrf_order = np.full((len(test_c), k), -np.inf, np.float32)  # candidates arrive in RRF order
    for b, c in enumerate(test_c):
        rrf_order[b, : len(c["cands"])] = -np.arange(len(c["cands"]), dtype=np.float32)
    systems: dict[str, np.ndarray] = {"RRF (candidate order)": rrf_order}
    hyb = 0.5 * _signal_matrix(test_c, "semantic") + 0.5 * _signal_matrix(test_c, "keyword")
    systems["Fixed hybrid 0.5/0.5 (dense+BM25)"] = hyb
    systems["BM25 only"] = _signal_matrix(test_c, "keyword")
    systems["Dense only"] = _signal_matrix(test_c, "semantic")
    if "rerank" in present:
        systems["Cross-encoder rerank"] = _signal_matrix(test_c, "rerank")
    # uniform fixed weights over all available signals
    from ..models.amra import fixed_weight_scores

    uni = np.stack(
        [
            np.pad(
                fixed_weight_scores(
                    c["signals"][:, [SIGNALS.index(s) for s in present]],
                    c["avail"][:, [SIGNALS.index(s) for s in present]],
                    np.ones(len(present)),
                ),
                (0, k - len(c["cands"])),
                constant_values=-np.inf,
            )
            for c in test_c
        ]
    )
    systems["Fixed uniform weights (all signals)"] = uni
    per_seed: dict[str, list[np.ndarray]] = {}
    variants = {
        "AMRA (query-conditioned, all signals)": (present, True),
        "Learned global weights (no query conditioning)": (present, False),
    }
    for s in present:
        if len(present) > 2:
            variants[f"AMRA - {s}"] = ([x for x in present if x != s], True)
    cheap = [s for s in present if s not in ("rerank", "evidence")]
    variants["AMRA cheap signals only"] = (cheap, True)
    models = {}
    for name, (sigs, qc) in variants.items():
        runs = []
        for seed in seeds:
            m = train_amra(train_c, sigs, seed=seed, query_conditioned=qc)
            runs.append(amra_scores(m, test_c, sigs))
            if seed == seeds[0]:
                models[name] = m
        per_seed[name] = runs
    rows, per_query = [], {}
    for name, sc in systems.items():
        rows.append({"system": name, "seeds": 1, **_rerank_metrics(test_c, sc)})
        per_query[name] = _per_query_rr(test_c, sc)
    for name, runs in per_seed.items():
        ms = [_rerank_metrics(test_c, r["score"]) for r in runs]
        avg = {key: float(np.mean([m[key] for m in ms])) for key in ms[0]}
        avg["mrr@10_std"] = float(np.std([m["mrr@10"] for m in ms]))
        rows.append({"system": name, "seeds": len(runs), **avg})
        per_query[name] = np.mean([_per_query_rr(test_c, r["score"]) for r in runs], 0)
    best_base = max((r for r in rows if not r["system"].startswith(("AMRA", "Learned"))), key=lambda r: r["mrr@10"])
    amra_name = "AMRA (query-conditioned, all signals)"
    tests = {}
    for other in (best_base["system"], "Learned global weights (no query conditioning)"):
        a, b = per_query[amra_name], per_query[other]
        tests[f"AMRA vs {other}"] = {
            "mean_diff_mrr@10": float((a - b).mean()),
            "ci95_diff": bootstrap_ci(a - b),
            "p_value": paired_permutation_test(a, b),
        }
    # calibration + early exit + learned weights per intent (seed 0 model)
    m0 = models[amra_name]
    sc0 = amra_scores(m0, test_c, present)
    probs, labels = [], []
    for b, c in enumerate(test_c):
        n = len(c["cands"])
        probs += sc0["probability"][b, :n].tolist()
        labels += c["labels"]
    calib = {"amra_ece": expected_calibration_error(np.array(probs), np.array(labels))}
    if "rerank" in present:
        rp = np.concatenate([c["signals"][:, SIGNALS.index("rerank")] for c in test_c])
        calib["cross_encoder_ece"] = expected_calibration_error(rp, np.array(labels))
    m_cheap = models["AMRA cheap signals only"]
    sc_cheap = amra_scores(m_cheap, test_c, cheap)
    exits, final_scores = 0, np.array(sc0["score"])
    for b, c in enumerate(test_c):
        n = len(c["cands"])
        if m_cheap.should_exit_early(sc_cheap["score"][b, :n], sc_cheap["probability"][b, :n]):
            exits += 1
            final_scores[b, :n] = sc_cheap["score"][b, :n]
    early = {
        "exit_rate": exits / len(test_c),
        **{f"cascade_{k2}": v for k2, v in _rerank_metrics(test_c, final_scores).items()},
        "expensive_signal_calls_saved": exits / len(test_c),
    }
    weights_by_intent: dict[str, list[float]] = {}
    for b, c in enumerate(test_c):
        weights_by_intent.setdefault(c["intent"], []).append(sc0["weights"][b])
    weights_by_intent = {k2: dict(zip(present, np.mean(v, 0).round(4).tolist())) for k2, v in weights_by_intent.items()}
    m0.save(out / "amra_model")
    res = {
        "signals_present": present,
        "train_queries": len(train_c),
        "test_queries": len(test_c),
        "candidate_depth": k,  # maximum candidates per query
        "results": rows,
        "significance": tests,
        "calibration": calib,
        "early_exit": early,
        "mean_weights_by_intent": weights_by_intent,
        "notes": "temporal signal unavailable (SQuAD passages carry no publication dates)." if "temporal" not in present else "",
    }
    _write_csv(out / "amra_ablation.csv", rows)
    write_json(out / "amra_experiments.json", res)
    return res


# ------------------------------------------------------------------ extraction
def tune_answerable_threshold(extractor, data: SplitData, n: int = 1000, seed: int = 0) -> dict:
    """Pick the no-answer threshold that maximises F1 on *validation* questions (SQuAD 2.0 practice)."""
    rows = random.Random(seed).sample(list(data.qa_all), min(n, len(data.qa_all)))
    outs = []
    for i in range(0, len(rows), 64):
        chunk = rows[i : i + 64]
        outs += extractor.score_batch([r["question"] for r in chunk], [r["context"] for r in chunk])
    gold = {r["id"]: ([a["text"] for a in r["answers"]] if not r["is_impossible"] else []) for r in rows}
    best = (-1.0, 0.5)
    curve = {}
    for t in np.round(np.arange(0.05, 1.0, 0.05), 2):
        preds = {r["id"]: (o["answer"] if o["answerable"] >= t else "") for r, o in zip(rows, outs)}
        f1v = squad_v2_scores(preds, gold)["f1"]
        curve[float(t)] = f1v
        if f1v > best[0]:
            best = (f1v, float(t))
    return {"threshold": best[1], "validation_f1": best[0], "validation_questions": len(rows), "curve": curve}


def evaluate_extraction(comp: dict, data: SplitData, max_questions: int | None = None, seed: int = 0) -> dict:
    rows = list(data.qa_all)
    if max_questions and max_questions < len(rows):
        rows = random.Random(seed).sample(rows, max_questions)
    t0 = time.perf_counter()
    preds = {}
    for i in range(0, len(rows), 64):
        chunk = rows[i : i + 64]
        out = comp["extract"].score_batch([r["question"] for r in chunk], [r["context"] for r in chunk])
        for r, o in zip(chunk, out):
            preds[r["id"]] = o["prediction"]
    gold = {r["id"]: ([a["text"] for a in r["answers"]] if not r["is_impossible"] else []) for r in rows}
    res = squad_v2_scores(preds, gold)
    res["seconds"] = time.perf_counter() - t0
    # baseline: always predict "no answer"
    res["baseline_always_no_answer"] = squad_v2_scores({k: "" for k in gold}, gold)
    return res


# ------------------------------------------------------------------- top level
def run_all_squad(
    base: str,
    data_dir: str,
    out_dir: str,
    rerank_queries: int = 800,
    amra_train_queries: int = 800,
    extract_questions: int | None = None,
    seed: int = 0,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    comp = _load_components(base)
    test = SplitData(data_dir, "test")
    t0 = time.time()
    fs = first_stage(test, comp)
    qrels = {q["id"]: {q["gold"]: 1} for q in test.queries}
    first = {name: evaluate_run(run, qrels) for name, run in fs.items() if not name.startswith("_")}
    if comp["embed"] is not None:  # Matryoshka: smaller prefixes of the same embedding
        P = comp["embed"].encode_documents([p["text"] for p in test.passages], titles=[p["title"] for p in test.passages])
        Q = comp["embed"].encode_queries([q["query"] for q in test.queries])
        for dim in comp["embed"].dims:
            Pd = P[:, :dim] / np.linalg.norm(P[:, :dim], axis=1, keepdims=True)
            Qd = Q[:, :dim] / np.linalg.norm(Q[:, :dim], axis=1, keepdims=True)
            S = Qd @ Pd.T
            run = {q["id"]: [test.pid[j] for j in np.argsort(-S[i])[:100]] for i, q in enumerate(test.queries)}
            first[f"dense@{dim}d"] = evaluate_run(run, qrels)
    first_rows = [{"system": k, **v} for k, v in first.items()]
    _write_csv(out / "retrieval_first_stage.csv", first_rows)
    logger.info("first stage done in %.0fs", time.time() - t0)
    rng = random.Random(seed)
    test_q = rng.sample(test.queries, min(rerank_queries, len(test.queries)))
    test_c, test_cost = build_candidates(test, fs, comp, test_q)
    val = SplitData(data_dir, "validation")
    val_fs = first_stage(val, comp)
    val_q = random.Random(seed + 1).sample(val.queries, min(amra_train_queries, len(val.queries)))
    val_c, _ = build_candidates(val, val_fs, comp, val_q)
    recall_c = float(np.mean([any(c["labels"]) for c in test_c]))
    amra = amra_experiments(val_c, test_c, out)
    amra["candidate_recall"] = recall_c
    amra["candidate_set"] = "BM25 top-20 ∪ dense top-20, RRF order"
    amra["expensive_signal_cost_seconds"] = test_cost
    write_json(out / "amra_experiments.json", amra)
    extraction = None
    if comp["extract"] is not None:
        tuned = tune_answerable_threshold(comp["extract"], val)
        comp["extract"].answerable_threshold = tuned["threshold"]
        write_json(
            Path(base) / "extract" / "extract_config.json",
            {"answerable_threshold": tuned["threshold"], "tuned_on": "validation split", **tuned},
        )
        extraction = evaluate_extraction(comp, test, extract_questions)
        extraction["threshold_tuning"] = {k: v for k, v in tuned.items() if k != "curve"}
    report = {
        "protocol": __doc__,
        "corpus_passages": len(test.passages),
        "test_queries": len(test.queries),
        "first_stage": first,
        "amra": amra,
        "extraction": extraction,
        "external_baselines": external_baselines_status(),
        "memory": memory_stats(),
    }
    write_json(out / "squad_benchmark.json", report)
    plot_reports(out)
    return report


def external_baselines_status() -> dict:
    """MiniLM / BGE / SPLADE / ColBERT / DPR are evaluation-only baselines that need their
    public weights. They are run by ``scripts/run_external_baselines.py`` when the weights
    can be downloaded; otherwise this records that they were not run."""
    p = Path("benchmarks/external_baselines.json")
    if p.exists():
        return json.loads(p.read_text())
    return {
        "status": "not run",
        "reason": "baseline model weights were not available in the benchmark environment",
        "models": [
            "sentence-transformers/all-MiniLM-L6-v2",
            "BAAI/bge-small-en-v1.5",
            "BAAI/bge-m3",
            "naver/splade-cocondenser-ensembledistil",
            "colbert-ir/colbertv2.0",
            "facebook/dpr-question_encoder-single-nq-base",
        ],
    }


def evaluate_beir(base: str, subset: str, out_dir: str) -> dict:
    """Zero-shot BEIR evaluation (requires access to the BeIR datasets on the Hub)."""
    from ..datasets.loaders import stream_beir

    comp = _load_components(base)
    corpus, queries, qrels = stream_beir(subset)
    ids = list(corpus)
    bm = BM25Index().fit([f"{corpus[i]['title']} {corpus[i]['text']}" for i in ids], ids)
    runs = {"bm25": {}, "dense": {}}
    P = comp["embed"].encode_documents([corpus[i]["text"] for i in ids], titles=[corpus[i]["title"] for i in ids])
    for qid, q in queries.items():
        if qid not in qrels:
            continue
        runs["bm25"][qid] = [ids[j] for j, _ in bm.search(q, 100)]
        s = comp["embed"].encode_queries([q])[0] @ P.T
        runs["dense"][qid] = [ids[j] for j in np.argsort(-s)[:100]]
    res = {name: evaluate_run(r, qrels) for name, r in runs.items()}
    write_json(Path(out_dir) / f"beir_{subset}.json", res)
    return res


# ----------------------------------------------------------------- efficiency
def _time(fn, n: int = 30, warmup: int = 3) -> list[float]:
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t)
    return out


def run_efficiency(base: str, data_dir: str, out_dir: str, n: int = 30) -> dict:
    from ..models import count_parameters, load_task_model
    from ..optimization.onnx_export import export_onnx
    from ..quantization import quantize_onnx_int8

    out = Path(out_dir)
    comp = _load_components(base)
    test = SplitData(data_dir, "test")
    rng = random.Random(0)
    qs = [q["query"] for q in rng.sample(test.queries, 64)]
    docs = [p["text"] for p in test.passages[:64]]
    rows = []
    b = Path(base)
    for name in ("query", "embed", "rank", "trust", "extract"):
        d = b / name
        if (d / "config.json").exists():
            m = load_task_model(str(d))
            rows.append(
                {
                    "model": f"WebNet-{name.capitalize()}",
                    "parameters": count_parameters(m),
                    "size_mb": (d / "model.safetensors").stat().st_size / 2**20,
                }
            )
    lat = {}
    if comp["query"].model is not None:
        lat["query_analyze_b1"] = latency_summary(_time(lambda: comp["query"].analyze(qs[0]), n))
    if comp["embed"] is not None:
        lat["embed_query_b1"] = latency_summary(_time(lambda: comp["embed"].encode_queries([qs[0]], use_cache=False), n))
        lat["embed_docs_b32"] = latency_summary(
            _time(lambda: comp["embed"].encode_documents(docs[:32], use_cache=False), max(n // 3, 5))
        )
        lat["embed_docs_b32"]["docs_per_s"] = 32 / (lat["embed_docs_b32"]["mean_ms"] / 1000)
    if comp["rank"] is not None:
        lat["rerank_20_pairs"] = latency_summary(_time(lambda: comp["rank"].score(qs[0], docs[:20]), max(n // 3, 5)))
    if comp["extract"] is not None:
        lat["extract_10_passages"] = latency_summary(
            _time(lambda: comp["extract"].score_batch([qs[0]] * 10, docs[:10]), max(n // 3, 5))
        )
    lat["trust_b1"] = latency_summary(_time(lambda: comp["trust"].estimate(docs[0], mc_samples=4), max(n // 3, 5)))
    lat["bm25_query_1204_passages"] = latency_summary(_time(lambda: test.bm25.search(qs[0], 100), n))
    # end-to-end engine over an index of the test passages
    import shutil
    import tempfile

    from ..inference.engine import WebNet

    tmp = Path(tempfile.mkdtemp())
    e2e = {}
    try:
        eng = WebNet(base, index_dir=tmp / "idx")
        t = time.perf_counter()
        eng.index(
            [
                {
                    "id": p["id"],
                    "title": p["title"],
                    "text": p["text"],
                    "url": f"https://en.wikipedia.org/wiki/{p['title'].replace(' ', '_')}",
                }
                for p in test.passages
            ]
        )
        e2e["index_seconds"] = time.perf_counter() - t
        e2e["index_stats"] = eng._open_index().stats()
        for mode in ("bm25", "rrf", "rerank", "amra"):
            if mode == "amra" and eng.amra is None:
                continue
            e2e[f"search_{mode}"] = latency_summary(
                _time(lambda m=mode: eng.search(qs[rng.randrange(64)], 10, mode=m, extract=True), max(n // 3, 5), 1)
            )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # ONNX + INT8 accuracy/latency deltas
    exports = Path("exports")
    exports.mkdir(exist_ok=True)
    onnx_res = {}
    if (b / "embed" / "config.json").exists():
        onnx_res["embed"] = _onnx_embed_eval(b / "embed", exports, test)
    if (b / "rank" / "config.json").exists():
        r = export_onnx(b / "rank", exports / "rank.onnx")
        q8 = quantize_onnx_int8(exports / "rank.onnx", exports / "rank_int8.onnx")
        onnx_res["rank"] = {**r, "int8": q8, **_onnx_rank_eval(b / "rank", exports, test, comp)}
        write_json(
            exports / "rank_int8.eval.json",
            {
                "production_ready": False,
                "metrics": onnx_res["rank"].get("int8_eval", {}),
                "parameters": next((x["parameters"] for x in rows if x["model"] == "WebNet-Rank"), None),
            },
        )
    res = {
        "device": str(next(iter([c for c in comp.values() if hasattr(c, "device")]), None).device)
        if any(hasattr(c, "device") for c in comp.values())
        else "cpu",
        "torch_threads": torch.get_num_threads(),
        "models": rows,
        "latency": lat,
        "end_to_end": e2e,
        "onnx": onnx_res,
        "memory": memory_stats(),
    }
    _write_csv(out / "model_sizes.csv", rows)
    _write_csv(out / "latency.csv", [{"benchmark": k, **v} for k, v in lat.items()])
    write_json(out / "efficiency.json", res)
    plot_reports(out)
    return res


def _onnx_embed_eval(model_dir: Path, exports: Path, test: SplitData, nq: int = 300) -> dict:
    import onnxruntime as ort

    from ..models.embed import Embedder
    from ..models.formatting import format_doc, format_query
    from ..optimization.onnx_export import export_onnx
    from ..quantization import quantize_onnx_int8

    r = export_onnx(model_dir, exports / "embed.onnx")
    q8 = quantize_onnx_int8(exports / "embed.onnx", exports / "embed_int8.onnx")
    emb = Embedder.from_pretrained(model_dir)
    tok = emb.tokenizer
    qs = test.queries[:nq]
    qrels = {q["id"]: {q["gold"]: 1} for q in qs}

    def enc_onnx(path, texts, max_len):
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        outs = []
        for i in range(0, len(texts), 32):
            t = tok(texts[i : i + 32], padding=True, truncation=True, max_length=max_len, return_tensors="np")
            outs.append(
                sess.run(
                    None, {"input_ids": t["input_ids"].astype(np.int64), "attention_mask": t["attention_mask"].astype(np.int64)}
                )[0]
            )
        return np.concatenate(outs)

    res = {**r, "int8": q8}
    docs_f = [format_doc(p["text"], p["title"]) for p in test.passages]
    qs_f = [format_query(q["query"]) for q in qs]
    P_pt = emb.encode_documents([p["text"] for p in test.passages], titles=[p["title"] for p in test.passages])
    Q_pt = emb.encode_queries([q["query"] for q in qs])
    for name, P, Q in (
        ("pytorch_fp32", P_pt, Q_pt),
        ("onnx_fp32", enc_onnx(exports / "embed.onnx", docs_f, 256), enc_onnx(exports / "embed.onnx", qs_f, 64)),
        ("onnx_int8", enc_onnx(exports / "embed_int8.onnx", docs_f, 256), enc_onnx(exports / "embed_int8.onnx", qs_f, 64)),
    ):
        S = Q @ P.T
        run = {q["id"]: [test.pid[j] for j in np.argsort(-S[i])[:100]] for i, q in enumerate(qs)}
        m = evaluate_run(run, qrels)
        res[f"{name}_mrr@10"] = m["mrr@10"]
        res[f"{name}_recall@10"] = m["recall@10"]
    t = tok(qs_f[:1], return_tensors="np")
    for name, path in (("onnx_fp32", exports / "embed.onnx"), ("onnx_int8", exports / "embed_int8.onnx")):
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        feed = {"input_ids": t["input_ids"].astype(np.int64), "attention_mask": t["attention_mask"].astype(np.int64)}
        res[f"{name}_query_latency"] = latency_summary(_time(lambda s=sess, fd=feed: s.run(None, fd), 30))
    write_json(
        exports / "embed.eval.json",
        {"production_ready": False, "metrics": {k: v for k, v in res.items() if k.endswith(("mrr@10", "recall@10"))}},
    )
    return res


def _onnx_rank_eval(model_dir: Path, exports: Path, test: SplitData, comp: dict, nq: int = 150) -> dict:
    import onnxruntime as ort

    from ..models.formatting import format_doc, format_query
    from ..training.collators import rank_features

    tok = comp["rank"].tokenizer
    sess = {
        k: ort.InferenceSession(str(exports / f), providers=["CPUExecutionProvider"])
        for k, f in (("onnx_fp32", "rank.onnx"), ("onnx_int8", "rank_int8.onnx"))
    }
    rr = {k: [] for k in ("pytorch_fp32", *sess)}
    lat = {k: [] for k in sess}
    for q in test.queries[:nq]:
        hits = test.bm25.search(q["query"], 20)
        idx = [i for i, _ in hits]
        if not idx:
            continue
        texts = [test.passages[i]["text"] for i in idx]
        f, fm = rank_features([s for _, s in hits], texts)
        pt = comp["rank"].score(q["query"], texts, [test.passages[i]["title"] for i in idx], f, fm)["logits"]
        rr["pytorch_fp32"].append(mrr_at_k([test.pid[idx[j]] for j in np.argsort(-pt)], {q["gold"]}))
        t = tok(
            [format_query(q["query"])] * len(idx),
            [format_doc(test.passages[i]["text"], test.passages[i]["title"]) for i in idx],
            padding=True,
            truncation="only_second",
            max_length=320,
            return_tensors="np",
        )
        feed = {
            "input_ids": t["input_ids"].astype(np.int64),
            "attention_mask": t["attention_mask"].astype(np.int64),
            "features": f.astype(np.float32),
            "feature_mask": fm.astype(np.float32),
        }
        for k, s in sess.items():
            t0 = time.perf_counter()
            lg = s.run(None, feed)[0]
            lat[k].append(time.perf_counter() - t0)
            rr[k].append(mrr_at_k([test.pid[idx[j]] for j in np.argsort(-lg)], {q["gold"]}))
    ev = {f"{k}_mrr@10": float(np.mean(v)) for k, v in rr.items()}
    ev.update({f"{k}_latency_20pairs": latency_summary(v) for k, v in lat.items()})
    return {"int8_eval": ev}


def plot_reports(out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if (out / "squad_benchmark.json").exists():
        rep = json.loads((out / "squad_benchmark.json").read_text())
        fs = rep["first_stage"]
        names = list(fs)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(names, [fs[n]["mrr@10"] for n in names], color="#4C72B0")
        ax.set_xlabel("MRR@10 (SQuAD 2.0 test passages)")
        ax.set_title("First-stage retrieval")
        fig.tight_layout()
        fig.savefig(out / "first_stage_mrr.png", dpi=150)
        plt.close(fig)
        rows = rep["amra"]["results"]
        fig, ax = plt.subplots(figsize=(9, max(4, 0.35 * len(rows))))
        ax.barh(
            [r["system"] for r in rows], [r["mrr@10"] for r in rows], color="#DD8452", xerr=[r.get("mrr@10_std", 0) for r in rows]
        )
        ax.set_xlabel("MRR@10 (rerank top-20 candidates)")
        ax.set_title("Second stage: baselines, AMRA and ablations")
        fig.tight_layout()
        fig.savefig(out / "amra_ablation.png", dpi=150)
        plt.close(fig)
    if (out / "efficiency.json").exists():
        eff = json.loads((out / "efficiency.json").read_text())
        lat = eff["latency"]
        fig, ax = plt.subplots(figsize=(8, 4))
        ks = list(lat)
        ax.barh(ks, [lat[k]["p50_ms"] for k in ks], label="P50")
        ax.barh(
            ks, [lat[k]["p95_ms"] - lat[k]["p50_ms"] for k in ks], left=[lat[k]["p50_ms"] for k in ks], label="P95", alpha=0.5
        )
        ax.set_xlabel("latency (ms)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "latency.png", dpi=150)
        plt.close(fig)
