"""Architecture presets.

``target`` presets match the parameter budgets in the project specification
(10M / 25M / 20M / 5M / 15M). ``mini`` presets are small configurations used for
CPU smoke training and CI; they are never published as production models.
Actual parameter counts are always computed, never assumed (see ``count_parameters``).
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from .configuration_webnet import WebNetConfig

TARGET_PARAMS = {"query": 10e6, "embed": 25e6, "rank": 20e6, "trust": 5e6, "extract": 15e6}

PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    "target": {
        "query": dict(
            hidden_size=256,
            num_hidden_layers=8,
            num_attention_heads=8,
            num_key_value_heads=4,
            early_exit_layers=[3],
            max_position_embeddings=128,
        ),
        "embed": dict(
            hidden_size=384,
            num_hidden_layers=11,
            num_attention_heads=8,
            num_key_value_heads=4,
            embedding_dim=384,
            matryoshka_dims=[128, 256, 384],
            max_position_embeddings=512,
        ),
        "rank": dict(
            hidden_size=384,
            num_hidden_layers=8,
            num_attention_heads=8,
            num_key_value_heads=4,
            early_exit_layers=[3],
            max_position_embeddings=512,
        ),
        "trust": dict(
            hidden_size=192,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            hidden_dropout=0.1,
            max_position_embeddings=512,
        ),
        "extract": dict(
            hidden_size=320, num_hidden_layers=8, num_attention_heads=8, num_key_value_heads=4, max_position_embeddings=512
        ),
    },
    "mini": {
        "query": dict(
            hidden_size=128,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            early_exit_layers=[0],
            max_position_embeddings=128,
        ),
        "embed": dict(
            hidden_size=192,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            embedding_dim=192,
            matryoshka_dims=[64, 128, 192],
            max_position_embeddings=512,
        ),
        "rank": dict(
            hidden_size=192,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            early_exit_layers=[1],
            max_position_embeddings=512,
        ),
        "trust": dict(
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            hidden_dropout=0.1,
            max_position_embeddings=512,
        ),
        "extract": dict(
            hidden_size=192, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512
        ),
    },
}


def make_config(task: str, preset: str = "target", vocab_size: int = 16384, **overrides: Any) -> WebNetConfig:
    if preset not in PRESETS:
        raise KeyError(f"unknown preset {preset!r}; choose from {list(PRESETS)}")
    kwargs = dict(PRESETS[preset][task])
    kwargs.update(overrides)
    return WebNetConfig(task=task, vocab_size=vocab_size, **kwargs)


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        if id(p) in seen or (trainable_only and not p.requires_grad):
            continue
        seen.add(id(p))
        total += p.numel()
    return total


def model_size_mb(model: nn.Module, bytes_per_param: int = 4) -> float:
    return count_parameters(model) * bytes_per_param / 2**20
