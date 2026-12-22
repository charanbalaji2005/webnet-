"""Run the 12 validation steps and write benchmarks/validation_report.{json,md}.

Steps that depend on long jobs (training, benchmarks) read their result files; every
other step is executed here. Failures are recorded, not hidden.
"""

from __future__ import annotations

import importlib
import json
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUN = ROOT / "checkpoints" / "mini"
BASE = ROOT / "checkpoints" / "base"
report: list[dict] = []


def step(name):
    def deco(fn):
        t0 = time.time()
        try:
            detail = fn()
            report.append({"step": name, "status": "passed", "seconds": round(time.time() - t0, 2), "detail": detail})
        except Exception as e:  # record and continue
            report.append(
                {
                    "step": name,
                    "status": "failed",
                    "seconds": round(time.time() - t0, 2),
                    "detail": f"{type(e).__name__}: {e}",
                    "traceback": traceback.format_exc()[-2000:],
                }
            )
        print(f"[{report[-1]['status']}] {name}", flush=True)
        return fn

    return deco


@step("1. Dependency validation")
def _deps():
    out = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.cuda.is_available()}
    for m in (
        "transformers",
        "tokenizers",
        "safetensors",
        "faiss",
        "hnswlib",
        "tantivy",
        "onnx",
        "onnxruntime",
        "fastapi",
        "typer",
        "rich",
        "huggingface_hub",
        "scipy",
        "numpy",
    ):
        out[m] = getattr(importlib.import_module(m), "__version__", "ok")
    return out


@step("2. Tokenizer training")
def _tok():
    st = json.loads((ROOT / "checkpoints" / "tokenizer" / "tokenizer_stats.json").read_text())
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(ROOT / "checkpoints" / "tokenizer"))
    assert len(tok) == st["vocab_size"]
    return {k: st[k] for k in ("vocab_size", "train_seconds", "training_texts", "dev_compression")}


@step("3-4. Model initialization and parameter counting")
def _params():
    from webnet.models import count_parameters, make_config, model_for_config

    out = {}
    for preset in ("target", "mini"):
        for t in ("query", "embed", "rank", "trust", "extract"):
            out[f"{preset}/{t}"] = count_parameters(model_for_config(make_config(t, preset, vocab_size=16395)))
    out["target/base_sum"] = sum(v for k, v in out.items() if k.startswith("target/"))
    return out


@step("5-6. Forward and backward passes (target sizes)")
def _fwdbwd():
    from webnet.models import make_config, model_for_config

    out = {}
    ids = torch.randint(12, 16395, (2, 64))
    mask = torch.ones_like(ids)
    for t in ("query", "embed", "rank", "trust", "extract"):
        m = model_for_config(make_config(t, "target", vocab_size=16395))
        t0 = time.time()
        if t == "embed":
            loss = m(ids, mask, ids, mask).loss
        elif t == "rank":
            loss = m(ids, mask, labels=torch.tensor([1.0, 0.0]), group_size=2).loss
        elif t == "query":
            loss = m(ids, mask, labels={"intent": torch.tensor([0, 1])}).loss
        elif t == "trust":
            loss = m(ids, mask, quality_labels=torch.tensor([1.0, 0.0])).loss
        else:
            loss = m(ids, mask, start_positions=torch.tensor([3, 0]), end_positions=torch.tensor([4, 0])).loss
        loss.backward()
        ok = all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        out[t] = {"loss": round(float(loss), 4), "finite_grads": ok, "seconds": round(time.time() - t0, 2)}
        assert ok
    return out


@step("7. Small-scale training")
def _train():
    res = json.loads((RUN / "training_results.json").read_text())
    return {
        k: {
            "steps": v["steps"],
            "minutes": round(v["wall_time_s"] / 60, 1),
            "stop": v["stop_reason"],
            "final_eval": v["final_eval"],
            "parameters": v["parameters"],
        }
        for k, v in res.items()
    }


@step("8. Checkpoint serialization")
def _ckpt():
    from webnet.models import load_task_model

    out = {}
    for t in ("query", "embed", "rank", "trust", "extract"):
        m = load_task_model(str(BASE / t)).eval()
        with tempfile.TemporaryDirectory() as d:
            m.save_pretrained(d)
            m2 = load_task_model(d).eval()
            ids = torch.randint(12, 16395, (2, 32))
            o1, o2 = m(ids, torch.ones_like(ids)), m2(ids, torch.ones_like(ids))
            a = next(v for v in o1.values() if isinstance(v, torch.Tensor))
            b = next(v for v in o2.values() if isinstance(v, torch.Tensor))
            out[t] = {"identical_outputs": bool(torch.allclose(a, b)), "finite": bool(torch.isfinite(b).all())}
            assert out[t]["identical_outputs"] and out[t]["finite"]
    return out


@step("9. Retrieval evaluation")
def _eval():
    sq = json.loads((ROOT / "benchmarks" / "squad_benchmark.json").read_text())
    return {
        "first_stage_mrr@10": {k: round(v["mrr@10"], 4) for k, v in sq["first_stage"].items()},
        "second_stage_mrr@10": {r["system"]: round(r["mrr@10"], 4) for r in sq["amra"]["results"]},
        "significance": sq["amra"]["significance"],
        "extraction": {
            k: sq["extraction"][k] for k in ("exact_match", "f1", "has_answer_f1", "no_answer_accuracy", "num_questions")
        }
        if sq.get("extraction")
        else None,
    }


@step("10. End-to-end search")
def _e2e():
    from webnet import WebNet
    from webnet.datasets.builders import read_jsonl

    passages = read_jsonl(ROOT / "data" / "processed" / "squad" / "test.passages.jsonl")[:300]
    with tempfile.TemporaryDirectory() as d:
        eng = WebNet.from_pretrained(str(BASE), index_dir=d)
        st = eng.index(
            [
                {
                    "id": p["id"],
                    "title": p["title"],
                    "text": p["text"],
                    "url": f"https://en.wikipedia.org/wiki/{p['title'].replace(' ', '_')}",
                }
                for p in passages
            ]
        )
        out = {"index": st, "queries": {}}
        for q in (
            "When did the Normans conquer England?",
            "What is the main source of energy for the Amazon rainforest?",
            "Who designed the first computer?",
        ):
            res = eng.search(q, top_k=3)
            for r in res:
                ev = r.evidence or {}
                c = ev.get("citation")
                if c:  # verify citation offsets against the stored document
                    doc = next(p for p in passages if p["id"] == r.doc_id)["text"]
                    assert doc[c["char_start"] : c["char_end"]] == ev["answer"]
            out["queries"][q] = [
                {
                    "title": r.title,
                    "score": round(r.relevance_score, 4),
                    "answer": (r.evidence or {}).get("answer"),
                    "weights": r.signal_weights,
                }
                for r in res
            ]
        return out


@step("11. ONNX export validation")
def _onnx():
    from webnet.optimization.onnx_export import export_onnx

    out = {}
    with tempfile.TemporaryDirectory() as d:
        for t in ("query", "embed", "rank", "trust", "extract"):
            r = export_onnx(BASE / t, Path(d) / f"{t}.onnx")
            out[t] = {"max_abs_diff": r["onnx_max_abs_diff"], "valid": r["onnx_valid"], "size_mb": round(r["size_mb"], 2)}
            assert r["onnx_valid"]
    return out


@step("12. Hugging Face compatibility")
def _hf():
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    from webnet import hub

    out = {}
    with tempfile.TemporaryDirectory() as d:
        for t in ("query", "embed", "rank", "trust", "extract"):
            stage = hub.prepare_model_repo(BASE / t, Path(d) / t, f"USERNAME/{hub.REPO_NAMES[t]}", experimental=True)
            cfg = AutoConfig.from_pretrained(str(stage), trust_remote_code=True)
            m = AutoModel.from_pretrained(str(stage), trust_remote_code=True)
            tok = AutoTokenizer.from_pretrained(str(stage))
            out[t] = {
                "class": type(m).__name__,
                "auto_map": cfg.auto_map["AutoModel"],
                "vocab": len(tok),
                "files": sorted(p.name for p in stage.iterdir()),
            }
            try:
                hub.prepare_model_repo(BASE / t, Path(d) / (t + "_x"), "USERNAME/x", experimental=False)
                out[t]["guard"] = "NOT ENFORCED"
            except hub.PublishError:
                out[t]["guard"] = "refused non-production checkpoint (expected)"
    return out


if __name__ == "__main__":
    passed = sum(r["status"] == "passed" for r in report)
    (ROOT / "benchmarks").mkdir(exist_ok=True)
    (ROOT / "benchmarks" / "validation_report.json").write_text(json.dumps(report, indent=2, default=str))
    md = [f"# Validation report ({passed}/{len(report)} steps passed)", ""]
    for r in report:
        md += [
            f"## {r['step']} — {r['status']} ({r['seconds']} s)",
            "",
            "```json",
            json.dumps(r["detail"], indent=1, default=str)[:4000],
            "```",
            "",
        ]
    (ROOT / "benchmarks" / "validation_report.md").write_text("\n".join(md))
    print(f"{passed}/{len(report)} steps passed")
