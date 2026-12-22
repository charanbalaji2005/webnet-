"""Model-card generation from the files that actually exist in a checkpoint folder.

Every number in a card comes from ``evaluation_results.json`` / ``training_config.json``
/ ``train_summary.json``. Nothing is filled in by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..utils import read_json

DESCRIPTIONS = {
    "query": "multi-task query understanding (answer-type intent, temporal intent, ambiguity, entities, keywords, "
    "expansion terms, decomposition split points; spelling correction via corpus candidates)",
    "embed": "dual-encoder dense retrieval with Matryoshka embeddings",
    "rank": "cross-encoder reranking with calibrated relevance scores and auxiliary signal heads",
    "trust": "source-quality estimation (spam / clickbait / ads / transparency signals) with MC-dropout uncertainty",
    "extract": "extractive QA and evidence-sentence selection with unanswerable detection and exact citations",
}
USAGE = {
    "embed": """from transformers import AutoModel, AutoTokenizer
tok = AutoTokenizer.from_pretrained("{repo}")
model = AutoModel.from_pretrained("{repo}", trust_remote_code=True).eval()
batch = tok(["[QUERY] how do gpu kernels work"], return_tensors="pt", padding=True)
emb = model.encode(batch["input_ids"], batch["attention_mask"], dim=128)  # 128/256/full dims""",
    "default": """from transformers import AutoModel, AutoTokenizer
tok = AutoTokenizer.from_pretrained("{repo}")
model = AutoModel.from_pretrained("{repo}", trust_remote_code=True).eval()

# or with the WebNet SDK (pip install webnet):
# from webnet.models import load_task_model""",
}


def _fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def render_model_card(folder: Path, repo_id: str, ev: dict, experimental: bool, base: bool = False, onnx: bool = False) -> str:
    tc = read_json(folder / "training_config.json") if (folder / "training_config.json").exists() else {}
    ts = read_json(folder / "train_summary.json") if (folder / "train_summary.json").exists() else {}
    cfg = read_json(folder / "config.json") if (folder / "config.json").exists() else {}
    task = "base" if base else cfg.get("task", tc.get("task", "unknown"))
    params = ev.get("parameters") or tc.get("parameters") or ts.get("parameters")
    weights = folder / ("model.onnx" if onnx else "model.safetensors")
    size_mb = (
        sum(f.stat().st_size for f in folder.rglob("*.safetensors")) / 2**20
        if base
        else (weights.stat().st_size / 2**20 if weights.exists() else None)
    )
    datasets = ev.get("datasets") or ["rajpurkar/squad_v2"]
    lines = (
        ["---", "license: apache-2.0", "library_name: transformers", "tags: [webnet, information-retrieval, search]", "datasets:"]
        + [f"- {d}" for d in datasets]
        + ["---", ""]
    )
    lines.append(f"# {repo_id.split('/')[-1]}")
    if experimental:
        lines += [
            "",
            "> **EXPERIMENTAL — NOT A PRODUCTION MODEL.** This checkpoint comes from a small-scale/smoke "
            "training run. Its metrics below are real but far below production quality.",
        ]
    lines += [
        "",
        f"WebNet {task} model: {DESCRIPTIONS.get(task, 'unified WebNet search pipeline (query, embed, rank, trust, extract + AMRA)')}. "
        "Trained from randomly initialised weights; no pretrained weights were used.",
        "",
    ]
    lines += [
        "## Architecture",
        "",
        "Bidirectional pre-norm Transformer encoder: rotary position embeddings, RMSNorm, SwiGLU, grouped-query "
        "attention via PyTorch scaled-dot-product attention, optional gradient checkpointing, confidence-based "
        "early-exit heads. Byte-level BPE tokenizer trained from scratch (URL-aware, search special tokens).",
        "",
    ]
    if cfg:
        keys = [
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "intermediate_size",
            "vocab_size",
            "max_position_embeddings",
            "embedding_dim",
            "matryoshka_dims",
        ]
        lines += ["| setting | value |", "|---|---|"] + [f"| {k} | {cfg[k]} |" for k in keys if k in cfg] + [""]
    lines += [
        f"- Parameters (counted): **{params:,}**" if isinstance(params, int) else "- Parameters: see config",
        f"- Weights size: {size_mb:.1f} MiB" if size_mb else "",
        "",
    ]
    lines += [
        "## Training",
        "",
        f"- Data: {json.dumps(tc.get('data', datasets))}",
        f"- Steps: {ts.get('steps')}, stop reason: {ts.get('stop_reason')}, wall time: {ts.get('wall_time_s', 0) / 60:.1f} min"
        if ts
        else "- See training_config.json",
        f"- Hardware: {ev.get('hardware', 'not recorded')}",
        "",
    ]
    metrics = ev.get("metrics", {})
    if metrics:
        lines += (
            [
                "## Evaluation",
                "",
                f"Test set: {ev.get('test_set', 'see evaluation_results.json')}",
                "",
                "| metric | value |",
                "|---|---|",
            ]
            + [f"| {k} | {_fmt(v)} |" for k, v in metrics.items()]
            + [""]
        )
    baselines = ev.get("baselines", {})
    if baselines:
        lines += ["Baselines measured on the same test set:", "", "| system | metrics |", "|---|---|"]
        lines += [f"| {k} | {', '.join(f'{m}={_fmt(x)}' for m, x in v.items())} |" for k, v in baselines.items()] + [""]
    usage = USAGE.get(task, USAGE["default"]).format(repo=repo_id)
    if base:
        usage = f'''from webnet import WebNet
engine = WebNet.from_pretrained("{repo_id}")
engine.index("./documents")              # live search needs an index or a configured search provider
for r in engine.search("How does GPU kernel optimization work?", top_k=5):
    print(r.title, r.url, r.relevance_score, r.evidence)'''
    if onnx:
        usage = """import onnxruntime as ort
from tokenizers import Tokenizer
sess = ort.InferenceSession("model.onnx")  # see evaluation_results.json for accuracy vs PyTorch"""
    lines += [
        "## Usage",
        "",
        "```python",
        usage,
        "```",
        "",
        "`trust_remote_code=True` is required because WebNet is a custom architecture; the code it runs is "
        "`configuration_webnet.py` and `modeling_webnet.py` in this repository (PyTorch + transformers only, no "
        "network or file access). Review them before use.",
        "",
    ]
    lines += [
        "## Intended use",
        "",
        "Retrieval, reranking, evidence extraction and query analysis inside search, RAG and "
        "agent systems, over a document index you control or results from a search provider you are licensed to use.",
        "",
        "## Limitations",
        "",
        "- English-centric training data; the tokenizer is byte-level but multilingual quality is unmeasured.",
        "- Weak supervision for some heads (query intent/temporal/entities, trust signals) — see training notes.",
        "- Source-quality scores are heuristic page-quality estimates, **not** fact verification.",
        "- The model cannot access the internet; results are only as current as your index.",
        "",
        "## Ethical considerations",
        "",
        "Rankings can amplify biases of the training data and index. Evidence spans are verbatim quotes with source "
        "URLs and offsets, but a quoted source can still be wrong. Keep humans in the loop for consequential decisions.",
        "",
        "## License",
        "",
        "Code and weights: Apache-2.0. Training data licences (e.g. SQuAD 2.0, CC BY-SA 4.0) carry "
        "their own attribution terms — see the WebNet repository `docs/datasets.md`.",
        "",
    ]
    return "\n".join(x for x in lines if x is not None)
