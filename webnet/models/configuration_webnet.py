"""WebNet configuration.

This file is self-contained (it imports only `transformers`) so it can be uploaded
to the Hugging Face Hub next to ``modeling_webnet.py`` and loaded with
``trust_remote_code=True``.
"""

from __future__ import annotations

import math
from typing import Any

from transformers import PretrainedConfig

WEBNET_TASKS = ("query", "embed", "rank", "trust", "extract", "backbone")

# Answer-type intent taxonomy used by WebNet-Query. These labels are produced by
# documented rules over real questions (see webnet/datasets/builders.py); they are
# NOT web-search intents such as navigational/transactional, which need labelled data.
DEFAULT_INTENT_LABELS = [
    "person",
    "time",
    "location",
    "quantity",
    "definition",
    "reason",
    "procedure",
    "other",
]
DEFAULT_TEMPORAL_LABELS = ["none", "recent", "historical", "specific_date"]
DEFAULT_NER_LABELS = ["O", "B-ENT", "I-ENT"]
DEFAULT_TRUST_SIGNALS = [
    "spam",
    "duplication",
    "clickbait",
    "excessive_ads",
    "author_transparency",
    "publisher_transparency",
    "citations",
    "completeness",
    "manipulative_language",
    "suspicious_url",
]
DEFAULT_RANK_FEATURES = ["bm25_norm", "freshness", "trust", "doc_length"]


class WebNetConfig(PretrainedConfig):
    """Configuration shared by every WebNet model.

    Args:
        task: which head stack to build (``query``, ``embed``, ``rank``, ``trust``,
            ``extract`` or ``backbone``).
        vocab_size: tokenizer vocabulary size (default 16,384).
        hidden_size / num_hidden_layers / num_attention_heads / num_key_value_heads /
            intermediate_size: Transformer dimensions. ``num_key_value_heads`` smaller
            than ``num_attention_heads`` enables grouped-query attention.
        max_position_embeddings: maximum sequence length supported by RoPE caches.
        early_exit_layers: 0-based layer indices after which an exit head is attached.
        early_exit_threshold: confidence needed to stop early at inference.
        use_router: enable the sequence-level layer-skip router (off by default).
        matryoshka_dims: nested embedding sizes trained jointly (embed task).
        shared_encoder: share one encoder between queries and documents (embed task).
    """

    model_type = "webnet"

    def __init__(
        self,
        task: str = "backbone",
        vocab_size: int = 16384,
        hidden_size: int = 256,
        num_hidden_layers: int = 6,
        num_attention_heads: int = 8,
        num_key_value_heads: int | None = None,
        intermediate_size: int | None = None,
        max_position_embeddings: int = 512,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        hidden_dropout: float = 0.0,
        attention_dropout: float = 0.0,
        initializer_range: float = 0.02,
        pad_token_id: int = 0,
        cls_token_id: int = 2,
        sep_token_id: int = 3,
        early_exit_layers: list[int] | None = None,
        early_exit_threshold: float = 0.9,
        use_router: bool = False,
        router_threshold: float = 0.5,
        pooling: str = "mean",
        # embed
        embedding_dim: int = 384,
        matryoshka_dims: list[int] | None = None,
        shared_encoder: bool = True,
        contrastive_temperature: float = 0.05,
        # query
        intent_labels: list[str] | None = None,
        temporal_labels: list[str] | None = None,
        ner_labels: list[str] | None = None,
        # trust
        trust_signals: list[str] | None = None,
        num_trust_features: int = 12,
        # rank
        rank_features: list[str] | None = None,
        tie_word_embeddings: bool = True,
        **kwargs: Any,
    ) -> None:
        self.task = task
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads or num_attention_heads
        # SwiGLU uses 3 matrices, so 8/3*d keeps parameter count close to a 4d GELU MLP.
        self.intermediate_size = intermediate_size or int(64 * math.ceil(8 * hidden_size / 3 / 64))
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.hidden_dropout = hidden_dropout
        self.attention_dropout = attention_dropout
        self.initializer_range = initializer_range
        self.cls_token_id = cls_token_id
        self.sep_token_id = sep_token_id
        self.early_exit_layers = list(early_exit_layers or [])
        self.early_exit_threshold = early_exit_threshold
        self.use_router = use_router
        self.router_threshold = router_threshold
        self.pooling = pooling
        self.embedding_dim = embedding_dim
        self.matryoshka_dims = list(matryoshka_dims or [128, 256, 384])
        self.shared_encoder = shared_encoder
        self.contrastive_temperature = contrastive_temperature
        self.intent_labels = list(intent_labels or DEFAULT_INTENT_LABELS)
        self.temporal_labels = list(temporal_labels or DEFAULT_TEMPORAL_LABELS)
        self.ner_labels = list(ner_labels or DEFAULT_NER_LABELS)
        self.trust_signals = list(trust_signals or DEFAULT_TRUST_SIGNALS)
        self.num_trust_features = num_trust_features
        self.rank_features = list(rank_features or DEFAULT_RANK_FEATURES)
        super().__init__(pad_token_id=pad_token_id, tie_word_embeddings=tie_word_embeddings, **kwargs)
        self.validate()

    def validate(self) -> None:
        """Raise ``ValueError`` for inconsistent settings."""
        if self.task not in WEBNET_TASKS:
            raise ValueError(f"task must be one of {WEBNET_TASKS}, got {self.task!r}")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if (self.hidden_size // self.num_attention_heads) % 2:
            raise ValueError("head dimension must be even for rotary embeddings")
        for layer in self.early_exit_layers:
            if not 0 <= layer < self.num_hidden_layers - 1:
                raise ValueError(f"early-exit layer {layer} out of range")
        if self.task == "embed":
            if sorted(self.matryoshka_dims) != self.matryoshka_dims:
                raise ValueError("matryoshka_dims must be ascending")
            if self.matryoshka_dims[-1] != self.embedding_dim:
                raise ValueError("largest matryoshka dim must equal embedding_dim")
        if self.pooling not in ("mean", "cls"):
            raise ValueError("pooling must be 'mean' or 'cls'")


# Per-task config classes. Hub repos point AutoConfig at these so that transformers'
# AutoModel registry (keyed by config class) maps each task to its own model class when
# several WebNet repos are loaded in one process.
class WebNetQueryConfig(WebNetConfig):
    def __init__(self, task: str = "query", **kwargs: Any) -> None:
        super().__init__(task=task, **kwargs)


class WebNetEmbedConfig(WebNetConfig):
    def __init__(self, task: str = "embed", **kwargs: Any) -> None:
        super().__init__(task=task, **kwargs)


class WebNetRankConfig(WebNetConfig):
    def __init__(self, task: str = "rank", **kwargs: Any) -> None:
        super().__init__(task=task, **kwargs)


class WebNetTrustConfig(WebNetConfig):
    def __init__(self, task: str = "trust", **kwargs: Any) -> None:
        super().__init__(task=task, **kwargs)


class WebNetExtractConfig(WebNetConfig):
    def __init__(self, task: str = "extract", **kwargs: Any) -> None:
        super().__init__(task=task, **kwargs)


TASK_CONFIG_CLASSES = {
    "query": WebNetQueryConfig,
    "embed": WebNetEmbedConfig,
    "rank": WebNetRankConfig,
    "trust": WebNetTrustConfig,
    "extract": WebNetExtractConfig,
    "backbone": WebNetConfig,
}
