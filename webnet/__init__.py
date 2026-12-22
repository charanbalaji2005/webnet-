"""WebNet: lightweight neural information retrieval trained from scratch."""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

__version__ = "0.1.0"

from .inference.engine import SearchResult, WebNet  # noqa: E402
from .models import (  # noqa: E402
    WebNetConfig,
    WebNetEmbeddingModel,
    WebNetExtractionModel,
    WebNetPreTrainedModel,
    WebNetQueryModel,
    WebNetRankingModel,
    WebNetTrustModel,
    load_task_model,
)
from .processor import WebNetPipeline, WebNetProcessor  # noqa: E402

__all__ = [
    "WebNet",
    "SearchResult",
    "WebNetConfig",
    "WebNetPreTrainedModel",
    "WebNetQueryModel",
    "WebNetEmbeddingModel",
    "WebNetRankingModel",
    "WebNetTrustModel",
    "WebNetExtractionModel",
    "WebNetProcessor",
    "WebNetPipeline",
    "load_task_model",
    "__version__",
]
