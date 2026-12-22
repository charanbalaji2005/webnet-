"""ONNX export with numerical validation against PyTorch (ONNX Runtime)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..models import load_task_model


class _EmbedWrapper(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        return self.m.encode(input_ids, attention_mask, is_query=True, normalize=True)


class _RankWrapper(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask, features, feature_mask):
        o = self.m(input_ids, attention_mask, features=features, feature_mask=feature_mask)
        return o.logits, o.scores


class _QueryWrapper(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        o = self.m(input_ids, attention_mask)
        return o.intent_logits, o.temporal_logits, o.ambiguity_logits, o.ner_logits, o.keyword_logits, o.split_logits


class _TrustWrapper(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask, features):
        o = self.m(input_ids, attention_mask, features=features)
        return o.signal_logits, o.quality_logits


class _ExtractWrapper(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        o = self.m(input_ids, attention_mask)
        return o.start_logits, o.end_logits, o.answerable_logits


def _spec(task: str, model, batch: int = 2, seq: int = 48):
    vocab = model.config.vocab_size
    ids = torch.randint(5, vocab, (batch, seq))
    mask = torch.ones(batch, seq, dtype=torch.long)
    mask[1, seq // 2 :] = 0
    seq_axes = {0: "batch", 1: "sequence"}
    if task == "embed":
        return (
            _EmbedWrapper(model),
            (ids, mask),
            ["input_ids", "attention_mask"],
            ["embeddings"],
            {"input_ids": seq_axes, "attention_mask": seq_axes, "embeddings": {0: "batch"}},
        )
    if task == "rank":
        nf = len(model.config.rank_features)
        f, fm = torch.rand(batch, nf), torch.ones(batch, nf)
        return (
            _RankWrapper(model),
            (ids, mask, f, fm),
            ["input_ids", "attention_mask", "features", "feature_mask"],
            ["logits", "scores"],
            {
                "input_ids": seq_axes,
                "attention_mask": seq_axes,
                "features": {0: "batch"},
                "feature_mask": {0: "batch"},
                "logits": {0: "batch"},
                "scores": {0: "batch"},
            },
        )
    if task == "query":
        outs = ["intent_logits", "temporal_logits", "ambiguity_logits", "ner_logits", "keyword_logits", "split_logits"]
        axes = {
            "input_ids": seq_axes,
            "attention_mask": seq_axes,
            **{o: {0: "batch"} for o in outs[:3]},
            **{o: seq_axes for o in outs[3:]},
        }
        return _QueryWrapper(model), (ids, mask), ["input_ids", "attention_mask"], outs, axes
    if task == "trust":
        f = torch.rand(batch, model.config.num_trust_features)
        return (
            _TrustWrapper(model),
            (ids, mask, f),
            ["input_ids", "attention_mask", "features"],
            ["signal_logits", "quality_logits"],
            {
                "input_ids": seq_axes,
                "attention_mask": seq_axes,
                "features": {0: "batch"},
                "signal_logits": {0: "batch"},
                "quality_logits": {0: "batch"},
            },
        )
    if task == "extract":
        outs = ["start_logits", "end_logits", "answerable_logits"]
        return (
            _ExtractWrapper(model),
            (ids, mask),
            ["input_ids", "attention_mask"],
            outs,
            {
                "input_ids": seq_axes,
                "attention_mask": seq_axes,
                "start_logits": seq_axes,
                "end_logits": seq_axes,
                "answerable_logits": {0: "batch"},
            },
        )
    raise ValueError(task)


def export_onnx(model_dir: str | Path, out_path: str | Path, opset: int = 17, validate: bool = True) -> dict:
    model = load_task_model(str(model_dir)).eval()
    task = model.config.task
    wrapper, args, in_names, out_names, axes = _spec(task, model)
    wrapper.eval()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            args,
            str(out_path),
            input_names=in_names,
            output_names=out_names,
            dynamic_axes=axes,
            opset_version=opset,
            dynamo=False,
            do_constant_folding=True,
        )
    report = {
        "task": task,
        "path": str(out_path),
        "opset": opset,
        "export_seconds": time.time() - t0,
        "size_mb": out_path.stat().st_size / 2**20,
    }
    if validate:
        report.update(validate_onnx(wrapper, out_path, in_names, model.config.vocab_size, task, model))
    return report


def validate_onnx(wrapper, path: Path, in_names: list[str], vocab: int, task: str, model) -> dict:
    """Compare ONNX Runtime and PyTorch on a *different* shape than export (checks dynamic axes)."""
    import onnxruntime as ort

    _, args, _, _, _ = _spec(task, model, batch=3, seq=37)
    wrapper.eval()  # torch.onnx.export restores the wrapper's original (training) mode
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feeds = {n: a.numpy().astype(np.int64 if a.dtype == torch.long else np.float32) for n, a in zip(in_names, args)}
    ort_out = sess.run(None, feeds)
    with torch.no_grad():
        pt = wrapper(*args)
    pt = pt if isinstance(pt, tuple) else (pt,)
    diffs = []
    for a, b in zip(pt, ort_out):
        a = a.float().numpy()
        valid = np.abs(a) < 1e3  # ignore masked (-1e4) positions
        diffs.append(float(np.abs(a[valid] - b[valid]).max()) if valid.any() else 0.0)
    return {"onnx_max_abs_diff": max(diffs), "onnx_valid": max(diffs) < 1e-3}
