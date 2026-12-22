"""Post-training quantisation.

* INT8: ONNX Runtime dynamic quantisation (weights int8, activations quantised at run
  time) — the format published as ``WebNet-Rank-INT8``.
* INT4 (optional): ONNX Runtime block-wise 4-bit weight-only quantisation of MatMul.
* PyTorch dynamic INT8 for ``nn.Linear`` when the installed torch still ships it.
* FP16/BF16: simple dtype casts for GPU inference.

Accuracy degradation must be measured (see ``webnet benchmark`` / scripts/run_benchmarks.py)
before a quantised model is published.
"""

from __future__ import annotations

from pathlib import Path

import torch


def quantize_onnx_int8(onnx_path: str | Path, out_path: str | Path, per_channel: bool = True) -> dict:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(onnx_path), str(out_path), weight_type=QuantType.QInt8, per_channel=per_channel)
    return {
        "path": str(out_path),
        "size_mb": Path(out_path).stat().st_size / 2**20,
        "source_size_mb": Path(onnx_path).stat().st_size / 2**20,
        "precision": "int8",
    }


def quantize_onnx_int4(onnx_path: str | Path, out_path: str | Path, block_size: int = 32) -> dict:
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    model = onnx.load(str(onnx_path))
    q = MatMulNBitsQuantizer(model, block_size=block_size, is_symmetric=True)
    q.process()
    q.model.save_model_to_file(str(out_path), use_external_data_format=False)
    return {"path": str(out_path), "size_mb": Path(out_path).stat().st_size / 2**20, "precision": "int4"}


def quantize_torch_dynamic_int8(model: torch.nn.Module) -> torch.nn.Module:
    try:
        from torch.ao.quantization import quantize_dynamic
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("this torch build has no torch.ao.quantization; use quantize_onnx_int8") from e
    return quantize_dynamic(model.cpu().eval(), {torch.nn.Linear}, dtype=torch.qint8)


def cast(model: torch.nn.Module, precision: str) -> torch.nn.Module:
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    return model.to(dtype)
