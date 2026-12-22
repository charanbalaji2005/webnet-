"""WebNet model classes and Hugging Face Auto* registration."""

from __future__ import annotations

from transformers import AutoConfig

from .configuration_webnet import WebNetConfig
from .modeling_webnet import (
    TASK_TO_CLASS,
    WebNetEmbeddingModel,
    WebNetExtractionModel,
    WebNetForMaskedLM,
    WebNetModel,
    WebNetPreTrainedModel,
    WebNetQueryModel,
    WebNetRankingModel,
    WebNetTrustModel,
    model_for_config,
)
from .presets import PRESETS, count_parameters, make_config, model_size_mb


def register_auto_classes() -> None:
    """Opt-in: register ``WebNetConfig`` with ``AutoConfig`` for local, offline use.

    Not done at import time on purpose: Hub checkpoints resolve their task-specific
    config/model classes through ``auto_map`` (``trust_remote_code=True``), and a locally
    registered "webnet" config would shadow those classes."""
    try:
        AutoConfig.register("webnet", WebNetConfig)
    except ValueError:  # already registered
        pass


def load_task_model(path: str, **kw) -> WebNetPreTrainedModel:
    """Load any WebNet checkpoint, choosing the class from ``config.task``."""
    cfg = WebNetConfig.from_pretrained(path)
    return TASK_TO_CLASS[cfg.task].from_pretrained(path, **kw)


__all__ = [
    "WebNetConfig",
    "WebNetPreTrainedModel",
    "WebNetModel",
    "WebNetForMaskedLM",
    "WebNetQueryModel",
    "WebNetEmbeddingModel",
    "WebNetRankingModel",
    "WebNetTrustModel",
    "WebNetExtractionModel",
    "TASK_TO_CLASS",
    "model_for_config",
    "register_auto_classes",
    "make_config",
    "count_parameters",
    "model_size_mb",
    "PRESETS",
    "load_task_model",
]
