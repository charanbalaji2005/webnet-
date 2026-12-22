"""Training entry points for each WebNet model (used by the CLI and scripts)."""

from __future__ import annotations

import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..datasets.builders import build_query_examples, build_trust_examples, read_jsonl, rng_split
from ..evaluation.metrics import binary_f1, evaluate_run, squad_v2_scores
from ..models import WebNetForMaskedLM, make_config, model_for_config
from ..models.presets import count_parameters
from ..models.query import SpellingCorrector
from ..retrieval.bm25 import BM25Index
from ..tokenizer import load_tokenizer, save_tokenizer_files
from ..utils import logger, write_json
from .collators import BatchIterator, EmbedCollator, ExtractCollator, MLMCollator, QueryCollator, RankCollator, TrustCollator
from .trainer import TrainConfig, Trainer


def _build(task: str, preset: str, tokenizer_dir: str | Path, overrides: dict | None = None):
    tok = load_tokenizer(tokenizer_dir)
    cfg = make_config(
        task,
        preset,
        vocab_size=len(tok),
        pad_token_id=tok.pad_token_id,
        cls_token_id=tok.cls_token_id,
        sep_token_id=tok.sep_token_id,
        **(overrides or {}),
    )
    model = model_for_config(cfg)
    return tok, cfg, model


def _maybe_init_backbone(model, init_from: str | Path | None) -> None:
    """Initialise the encoder from an MLM-pretrained backbone (same architecture)."""
    if not init_from:
        return
    src = WebNetForMaskedLM.from_pretrained(str(init_from)).webnet.state_dict()
    missing, unexpected = model.webnet.load_state_dict(src, strict=False)
    logger.info("initialised backbone from %s (missing=%d unexpected=%d)", init_from, len(missing), len(unexpected))


def _saver(tok, task: str, preset: str, data_info: dict, extra: dict | None = None):
    def save(model, path: Path) -> None:
        path = Path(path)
        model.save_pretrained(str(path))
        save_tokenizer_files(tok, path)
        write_json(
            path / "training_config.json",
            {"task": task, "preset": preset, "data": data_info, "parameters": count_parameters(model), **(extra or {})},
        )

    return save


def _load_weights(model, path: Path) -> None:
    from safetensors.torch import load_file

    model.load_state_dict(load_file(str(path / "model.safetensors")), strict=False)


def _finish(trainer: Trainer, resume: bool, out: Path, extra_files: dict[str, Any] | None = None) -> dict:
    if resume:
        trainer.resume(_load_weights)
    t0 = time.time()
    summary = trainer.fit()
    summary["train_seconds"] = time.time() - t0
    summary["parameters"] = count_parameters(trainer.raw_model)
    final = out / "final"
    if final.exists():
        shutil.rmtree(final)
    shutil.copytree(out / "best", final)
    for name, writer in (extra_files or {}).items():
        writer(final / name)
    write_json(final / "train_summary.json", summary)
    return summary


# ---------------------------------------------------------------- MLM pretraining
def pretrain_mlm(
    texts: list[str],
    tokenizer_dir: str,
    out_dir: str,
    task_shape: str = "embed",
    preset: str = "mini",
    train_cfg: TrainConfig | None = None,
    max_len: int = 256,
) -> dict:
    tok = load_tokenizer(tokenizer_dir)
    cfg = make_config(task_shape, preset, vocab_size=len(tok), pad_token_id=tok.pad_token_id)
    cfg.task = "backbone"
    model = WebNetForMaskedLM(cfg)
    tc = train_cfg or TrainConfig()
    tc.output_dir = out_dir
    rows = [{"text": t} for t in texts]
    trainer = Trainer(
        model,
        BatchIterator(rows, tc.batch_size, MLMCollator(tok, max_len), tc.seed),
        tc,
        save_fn=_saver(tok, "mlm", preset, {"texts": len(texts)}),
    )
    return _finish(trainer, False, Path(out_dir))


# ------------------------------------------------------------------------ Embed
def train_embed(
    data_dir: str,
    tokenizer_dir: str,
    out_dir: str,
    preset: str = "mini",
    train_cfg: TrainConfig | None = None,
    num_negatives: int = 1,
    curriculum: bool = True,
    eval_queries: int = 300,
    init_from: str | None = None,
    resume: bool = False,
    overrides: dict | None = None,
) -> dict:
    tok, cfg, model = _build("embed", preset, tokenizer_dir, overrides)
    _maybe_init_backbone(model, init_from)
    tc = train_cfg or TrainConfig()
    tc.output_dir, tc.metric_for_best, tc.greater_is_better = out_dir, "mrr@10", True
    d = Path(data_dir)
    rows = read_jsonl(d / "train.retrieval.jsonl")
    # curriculum difficulty: queries whose gold passage BM25 already ranks highly are "easy"
    difficulty = [float(r.get("positive_bm25_rank", 0)) for r in rows] if curriculum else None
    batches = BatchIterator(
        rows,
        tc.batch_size,
        EmbedCollator(tok, num_negatives=num_negatives, seed=tc.seed),
        tc.seed,
        difficulty=difficulty,
        curriculum_steps=int(0.5 * tc.max_steps) if curriculum else 0,
    )
    val_q = read_jsonl(d / "validation.retrieval.jsonl")
    random.Random(0).shuffle(val_q)
    val_q = val_q[:eval_queries]
    val_p = read_jsonl(d / "validation.passages.jsonl")

    def eval_fn(m) -> dict:
        from ..models.embed import Embedder

        emb = Embedder(m, tok, device=next(m.parameters()).device, cache_size=0)
        P = emb.encode_documents([p["text"] for p in val_p], titles=[p["title"] for p in val_p], use_cache=False)
        Q = emb.encode_queries([r["query"] for r in val_q], use_cache=False)
        S = Q @ P.T
        run = {r["id"]: [val_p[j]["id"] for j in np.argsort(-S[i])[:100]] for i, r in enumerate(val_q)}
        qrels = {r["id"]: {r["positive_id"]: 1} for r in val_q}
        m.train()
        return evaluate_run(run, qrels)

    trainer = Trainer(
        model,
        batches,
        tc,
        eval_fn=eval_fn,
        save_fn=_saver(
            tok,
            "embed",
            preset,
            {"dataset": "squad_v2", "records": len(rows)},
            {"num_negatives": num_negatives, "curriculum": curriculum},
        ),
    )
    return _finish(trainer, resume, Path(out_dir))


# ------------------------------------------------------------------------- Rank
def train_rank(
    data_dir: str,
    tokenizer_dir: str,
    out_dir: str,
    preset: str = "mini",
    train_cfg: TrainConfig | None = None,
    group_size: int = 8,
    loss_type: str = "hybrid",
    eval_queries: int = 150,
    rerank_depth: int = 20,
    init_from: str | None = None,
    resume: bool = False,
    overrides: dict | None = None,
) -> dict:
    from ..models.rank import Reranker
    from .collators import rank_features

    tok, cfg, model = _build("rank", preset, tokenizer_dir, overrides)
    _maybe_init_backbone(model, init_from)
    tc = train_cfg or TrainConfig()
    tc.output_dir, tc.metric_for_best, tc.greater_is_better = out_dir, "mrr@10", True
    d = Path(data_dir)
    rows = read_jsonl(d / "train.retrieval.jsonl")
    batches = BatchIterator(
        rows, tc.batch_size, RankCollator(tok, group_size=group_size, loss_type=loss_type, seed=tc.seed), tc.seed
    )
    val_q = read_jsonl(d / "validation.retrieval.jsonl")
    random.Random(0).shuffle(val_q)
    val_q = val_q[:eval_queries]
    val_p = read_jsonl(d / "validation.passages.jsonl")
    bm25 = BM25Index().fit([f"{p['title']} {p['text']}" for p in val_p])
    cands = [bm25.search(r["query"], rerank_depth) for r in val_q]

    def eval_fn(m) -> dict:
        rr = Reranker(m, tok, device=next(m.parameters()).device)
        run, logits_all, labels_all = {}, [], []
        for r, hits in zip(val_q, cands):
            if not hits:
                continue
            idx = [i for i, _ in hits]
            docs = [val_p[i]["text"] for i in idx]
            f, fm = rank_features([s for _, s in hits], docs)
            out = rr.score(r["query"], docs, [val_p[i]["title"] for i in idx], f, fm)
            order = np.argsort(-out["logits"])
            run[r["id"]] = [val_p[idx[j]]["id"] for j in order]
            logits_all += out["logits"].tolist()
            labels_all += [float(val_p[i]["id"] == r["positive_id"]) for i in idx]
        m.train()
        res = evaluate_run(run, {r["id"]: {r["positive_id"]: 1} for r in val_q}, ks=(5, 10))
        res["_logits"], res["_labels"] = logits_all, labels_all
        return {k: v for k, v in res.items() if not k.startswith("_")} | {"_cal": (logits_all, labels_all)}

    def eval_wrap(m):
        res = eval_fn(m)
        res.pop("_cal")
        return res

    trainer = Trainer(
        model,
        batches,
        tc,
        eval_fn=eval_wrap,
        save_fn=_saver(
            tok, "rank", preset, {"dataset": "squad_v2", "records": len(rows)}, {"group_size": group_size, "loss_type": loss_type}
        ),
    )
    summary = _finish(trainer, resume, Path(out_dir))
    # Calibrate the final model on validation candidates (temperature + bias) and re-save.
    from ..models import WebNetRankingModel

    final = Path(out_dir) / "final"
    m = WebNetRankingModel.from_pretrained(str(final))
    logits, labels = eval_fn(m)["_cal"]
    rr = Reranker(m, tok)
    t, b = rr.calibrate(np.asarray(logits), np.asarray(labels))
    m.save_pretrained(str(final))
    summary["calibration"] = {"temperature": t, "bias": b, "fitted_on": "validation candidates"}
    write_json(final / "train_summary.json", summary)
    return summary


# ------------------------------------------------------------------------ Query
def train_query(
    data_dir: str,
    tokenizer_dir: str,
    out_dir: str,
    preset: str = "mini",
    train_cfg: TrainConfig | None = None,
    resume: bool = False,
    overrides: dict | None = None,
) -> dict:
    tok, cfg, model = _build("query", preset, tokenizer_dir, overrides)
    tc = train_cfg or TrainConfig()
    tc.output_dir, tc.metric_for_best, tc.greater_is_better = out_dir, "intent_accuracy", True
    d = Path(data_dir)
    train_qa = read_jsonl(d / "train.qa.jsonl")
    val_qa = read_jsonl(d / "validation.qa.jsonl")
    rows = build_query_examples(train_qa, seed=tc.seed)
    val_rows = [r for r in build_query_examples(val_qa, seed=tc.seed + 1, typo_rate=0.0) if not r.get("compound")][:1000]
    val_comp = [r for r in build_query_examples(val_qa, seed=tc.seed + 2, compound_rate=0.2) if r.get("compound")][:300]
    coll = QueryCollator(tok, cfg)
    speller = SpellingCorrector.from_texts(
        [p["text"] for p in read_jsonl(d / "train.passages.jsonl")] + [r["question"] for r in train_qa]
    )

    def eval_fn(m) -> dict:
        dev = next(m.parameters()).device
        hit = tot = 0
        kp, kg, tp_, tg = [], [], [], []
        for i in range(0, len(val_rows), 64):
            b = coll(val_rows[i : i + 64])
            out = m(b["input_ids"].to(dev), b["attention_mask"].to(dev))
            y = b["labels"]["intent"]
            hit += int((out.intent_logits.argmax(-1).cpu() == y).sum())
            tot += len(y)
            t = b["labels"]["temporal"]
            tp_ += out.temporal_logits.argmax(-1).cpu().tolist()
            tg += t.tolist()
            kl = b["labels"]["keyword"]
            v = kl != -100
            kp += (torch.sigmoid(out.keyword_logits.cpu()) > 0.5)[v].tolist()
            kg += kl[v].tolist()
        sp, sg = [], []
        for i in range(0, len(val_comp), 64):
            b = coll(val_comp[i : i + 64])
            out = m(b["input_ids"].to(dev), b["attention_mask"].to(dev))
            sl = b["labels"]["split"]
            v = sl != -100
            sp += (torch.sigmoid(out.split_logits.cpu()) > 0.5)[v].tolist()
            sg += sl[v].tolist()
        m.train()
        return {
            "intent_accuracy": hit / max(tot, 1),
            "temporal_accuracy": float(np.mean(np.asarray(tp_) == np.asarray(tg))),
            "keyword_f1": binary_f1(np.asarray(kp), np.asarray(kg)),
            "split_f1": binary_f1(np.asarray(sp), np.asarray(sg)) if sg else 0.0,
        }

    trainer = Trainer(
        model,
        BatchIterator(rows, tc.batch_size, coll, tc.seed),
        tc,
        eval_fn=eval_fn,
        save_fn=_saver(tok, "query", preset, {"dataset": "squad_v2 (weak labels)", "examples": len(rows)}),
    )
    return _finish(trainer, resume, Path(out_dir), {"word_freq.json": speller.save})


# ------------------------------------------------------------------------ Trust
def train_trust(
    data_dir: str,
    tokenizer_dir: str,
    out_dir: str,
    preset: str = "mini",
    train_cfg: TrainConfig | None = None,
    resume: bool = False,
    overrides: dict | None = None,
) -> dict:
    tok, cfg, model = _build("trust", preset, tokenizer_dir, overrides)
    tc = train_cfg or TrainConfig()
    tc.output_dir, tc.metric_for_best, tc.greater_is_better = out_dir, "quality_accuracy", True
    d = Path(data_dir)
    rows = build_trust_examples(read_jsonl(d / "train.passages.jsonl"), seed=tc.seed)
    val = build_trust_examples(read_jsonl(d / "validation.passages.jsonl"), seed=tc.seed + 1)[:800]
    coll = TrustCollator(tok)

    def eval_fn(m) -> dict:
        dev = next(m.parameters()).device
        qp, qg, sp, sg = [], [], [], []
        for i in range(0, len(val), 32):
            b = coll(val[i : i + 32])
            out = m(b["input_ids"].to(dev), b["attention_mask"].to(dev), features=b["features"].to(dev))
            qp += (torch.sigmoid(out.quality_logits.cpu()) > 0.5).tolist()
            qg += b["quality_labels"].tolist()
            sp.append((torch.sigmoid(out.signal_logits.cpu()) > 0.5).numpy())
            sg.append(b["signal_labels"].numpy())
        sp_, sg_ = np.concatenate(sp), np.concatenate(sg)
        m.train()
        return {
            "quality_accuracy": float(np.mean(np.asarray(qp) == np.asarray(qg))),
            "signal_macro_f1": float(np.mean([binary_f1(sp_[:, j], sg_[:, j]) for j in range(sp_.shape[1]) if sg_[:, j].any()])),
        }

    trainer = Trainer(
        model,
        BatchIterator(rows, tc.batch_size, coll, tc.seed),
        tc,
        eval_fn=eval_fn,
        save_fn=_saver(
            tok, "trust", preset, {"dataset": "squad_v2 passages + programmatic corruptions (weak labels)", "examples": len(rows)}
        ),
    )
    return _finish(trainer, resume, Path(out_dir))


# ---------------------------------------------------------------------- Extract
def train_extract(
    data_dir: str,
    tokenizer_dir: str,
    out_dir: str,
    preset: str = "mini",
    train_cfg: TrainConfig | None = None,
    eval_questions: int = 400,
    init_from: str | None = None,
    resume: bool = False,
    overrides: dict | None = None,
) -> dict:
    from ..models.extract import EvidenceExtractor

    tok, cfg, model = _build("extract", preset, tokenizer_dir, overrides)
    _maybe_init_backbone(model, init_from)
    tc = train_cfg or TrainConfig()
    tc.output_dir, tc.metric_for_best, tc.greater_is_better = out_dir, "f1", True
    d = Path(data_dir)
    rows = read_jsonl(d / "train.qa.jsonl")
    val = read_jsonl(d / "validation.qa.jsonl")
    random.Random(0).shuffle(val)
    val = val[:eval_questions]

    def eval_fn(m) -> dict:
        ex = EvidenceExtractor(m, tok, device=str(next(m.parameters()).device))
        preds = {r["id"]: (ex.extract(r["question"], r["context"]).answer or "") for r in val}
        gold = {r["id"]: [a["text"] for a in r["answers"]] if not r["is_impossible"] else [] for r in val}
        m.train()
        return squad_v2_scores(preds, gold)

    trainer = Trainer(
        model,
        BatchIterator(rows, tc.batch_size, ExtractCollator(tok), tc.seed),
        tc,
        eval_fn=eval_fn,
        save_fn=_saver(tok, "extract", preset, {"dataset": "squad_v2", "examples": len(rows)}),
    )
    return _finish(trainer, resume, Path(out_dir))


TRAIN_FUNCS = {"query": train_query, "embed": train_embed, "rank": train_rank, "trust": train_trust, "extract": train_extract}

_ = rng_split  # re-exported helper for custom splits
