"""WebNet modeling code.

Self-contained (imports only torch, transformers and ``configuration_webnet``) so the
file can be uploaded to the Hugging Face Hub and loaded with ``trust_remote_code=True``.

Architecture: bidirectional pre-norm Transformer encoder with
  * rotary positional embeddings (RoPE)
  * RMSNorm
  * SwiGLU feed-forward blocks
  * grouped-query attention (``num_key_value_heads`` < ``num_attention_heads``)
  * PyTorch ``scaled_dot_product_attention`` (flash / memory-efficient kernels on GPU)
  * optional gradient checkpointing
  * confidence-based early-exit heads and an optional sequence-level layer router
Task heads are defined below for query understanding, dense embeddings (with
Matryoshka representations), cross-encoder ranking, source-quality estimation and
extractive evidence selection.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

from .configuration_webnet import (
    WebNetConfig,
    WebNetEmbedConfig,
    WebNetExtractConfig,
    WebNetQueryConfig,
    WebNetRankConfig,
    WebNetTrustConfig,
)

# --------------------------------------------------------------------------- layers


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x32.to(dtype)) * self.weight


class RotaryEmbedding(nn.Module):
    """RoPE computed on the fly for any sequence length (dynamic lengths, no cache).

    Nothing is stored in buffers on purpose: loaders that materialise models from the
    meta device (transformers >= 5) leave non-persistent buffers uninitialised, and the
    on-the-fly computation is negligible next to attention."""

    def __init__(self, head_dim: int, max_positions: int, theta: float) -> None:
        super().__init__()
        self.head_dim, self.theta, self.max_positions = head_dim, theta, max_positions

    def forward(self, seq_len: int, dtype: torch.dtype, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = 1.0 / (self.theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device) / self.head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + _rotate_half(x) * sin


class Attention(nn.Module):
    """Bidirectional grouped-query attention using PyTorch SDPA."""

    def __init__(self, config: WebNetConfig) -> None:
        super().__init__()
        self.n_heads = config.num_attention_heads
        self.n_kv = config.num_key_value_heads
        self.head_dim = config.hidden_size // self.n_heads
        self.q_proj = nn.Linear(config.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.hidden_size, bias=False)
        self.dropout = config.attention_dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        b, length, _ = x.shape
        q = self.q_proj(x).view(b, length, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, length, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, length, self.n_kv, self.head_dim).transpose(1, 2)
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        if self.n_kv != self.n_heads:
            rep = self.n_heads // self.n_kv
            k = k[:, :, None].expand(b, self.n_kv, rep, length, self.head_dim).reshape(b, self.n_heads, length, self.head_dim)
            v = v[:, :, None].expand(b, self.n_kv, rep, length, self.head_dim).reshape(b, self.n_heads, length, self.head_dim)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0)
        return self.o_proj(out.transpose(1, 2).reshape(b, length, -1))


class SwiGLU(nn.Module):
    def __init__(self, hidden: int, inner: int) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden, inner, bias=False)
        self.up = nn.Linear(hidden, inner, bias=False)
        self.down = nn.Linear(inner, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, config: WebNetConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn = Attention(config)
        self.mlp_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = SwiGLU(config.hidden_size, config.intermediate_size)
        self.drop = nn.Dropout(config.hidden_dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        x = x + self.drop(self.attn(self.attn_norm(x), cos, sin, attn_mask))
        return x + self.drop(self.mlp(self.mlp_norm(x)))


def masked_mean(hidden: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return hidden.mean(1)
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1.0)


# ------------------------------------------------------------------ base classes


class WebNetPreTrainedModel(PreTrainedModel):
    config_class = WebNetConfig
    base_model_prefix = "webnet"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Block"]
    _supports_sdpa = True

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        """Toggle activation checkpointing on every WebNet encoder in this model."""
        for m in self.modules():
            if isinstance(m, WebNetModel):
                m.gradient_checkpointing = enabled

    def num_parameters_by_module(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for name, child in self.named_children():
            out[name] = sum(p.numel() for p in child.parameters())
        return out


@dataclass
class WebNetEncoderOutput(ModelOutput):
    last_hidden_state: torch.Tensor | None = None
    exit_hidden_states: tuple[torch.Tensor, ...] | None = None
    exited_at_layer: int | None = None
    router_probs: torch.Tensor | None = None


class WebNetModel(WebNetPreTrainedModel):
    """The shared encoder backbone used by every WebNet task model."""

    def __init__(self, config: WebNetConfig) -> None:
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.layers = nn.ModuleList([Block(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        # One extra norm per exit point so exit heads see normalised activations.
        self.exit_norms = nn.ModuleList([RMSNorm(config.hidden_size, config.rms_norm_eps) for _ in config.early_exit_layers])
        self.router = (
            nn.ModuleList([nn.Linear(config.hidden_size, 1) for _ in range(config.num_hidden_layers)])
            if config.use_router
            else None
        )
        self.rotary = RotaryEmbedding(
            config.hidden_size // config.num_attention_heads, config.max_position_embeddings, config.rope_theta
        )
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.embed_tokens = value

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        exit_head: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor] | None = None,
        exit_confidence: Callable[[torch.Tensor], torch.Tensor] | None = None,
        early_exit: bool = False,
    ) -> WebNetEncoderOutput:
        x = self.embed_tokens(input_ids)
        length = input_ids.shape[1]
        cos, sin = self.rotary(length, x.dtype, x.device)
        attn_mask = None
        if attention_mask is not None:
            attn_mask = attention_mask.bool()[:, None, None, :]
        exit_states: list[torch.Tensor] = []
        router_probs: list[torch.Tensor] = []
        exit_lookup = {layer: i for i, layer in enumerate(self.config.early_exit_layers)}
        for idx, layer in enumerate(self.layers):
            gate = None
            if self.router is not None:
                gate = torch.sigmoid(self.router[idx](masked_mean(x, attention_mask)))  # (B,1)
                router_probs.append(gate.squeeze(-1))
                if not self.training and bool((gate < self.config.router_threshold).all()):
                    continue  # skip the whole layer for this batch
            if self.gradient_checkpointing and self.training:
                y = checkpoint(layer, x, cos, sin, attn_mask, use_reentrant=False)
            else:
                y = layer(x, cos, sin, attn_mask)
            x = x + gate[:, :, None] * (y - x) if (gate is not None and self.training) else y
            if idx in exit_lookup:
                h = self.exit_norms[exit_lookup[idx]](x)
                exit_states.append(h)
                if early_exit and not self.training and exit_head is not None and exit_confidence is not None:
                    conf = exit_confidence(exit_head(h, attention_mask))
                    if bool((conf >= self.config.early_exit_threshold).all()):
                        return WebNetEncoderOutput(
                            last_hidden_state=h,
                            exit_hidden_states=tuple(exit_states),
                            exited_at_layer=idx,
                            router_probs=torch.stack(router_probs, 1) if router_probs else None,
                        )
        return WebNetEncoderOutput(
            last_hidden_state=self.norm(x),
            exit_hidden_states=tuple(exit_states),
            exited_at_layer=len(self.layers) - 1,
            router_probs=torch.stack(router_probs, 1) if router_probs else None,
        )

    def pool(self, hidden: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
        return hidden[:, 0] if self.config.pooling == "cls" else masked_mean(hidden, attention_mask)


def _binary_confidence(logits: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logits.float().squeeze(-1))
    return (p - 0.5).abs() * 2


def _softmax_confidence(logits: torch.Tensor) -> torch.Tensor:
    return logits.float().softmax(-1).max(-1).values


# --------------------------------------------------------------- masked LM (pretraining)


@dataclass
class WebNetMaskedLMOutput(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None


class WebNetForMaskedLM(WebNetPreTrainedModel):
    """Unsupervised denoising pretraining; output projection is tied to the input embedding."""

    def __init__(self, config: WebNetConfig) -> None:
        super().__init__(config)
        self.webnet = WebNetModel(config)
        self.lm_bias = nn.Parameter(torch.zeros(config.vocab_size))
        self.post_init()

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, labels: torch.Tensor | None = None
    ) -> WebNetMaskedLMOutput:
        h = self.webnet(input_ids, attention_mask).last_hidden_state
        logits = F.linear(h, self.webnet.embed_tokens.weight, self.lm_bias)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), labels.view(-1), ignore_index=-100)
        return WebNetMaskedLMOutput(loss=loss, logits=logits)


# ------------------------------------------------------------------- WebNet-Query


@dataclass
class WebNetQueryOutput(ModelOutput):
    loss: torch.Tensor | None = None
    intent_logits: torch.Tensor | None = None
    temporal_logits: torch.Tensor | None = None
    ambiguity_logits: torch.Tensor | None = None
    ner_logits: torch.Tensor | None = None
    keyword_logits: torch.Tensor | None = None
    split_logits: torch.Tensor | None = None
    expansion_logits: torch.Tensor | None = None
    pooled: torch.Tensor | None = None
    exited_at_layer: int | None = None


class WebNetQueryModel(WebNetPreTrainedModel):
    """Multi-task query understanding.

    Heads: answer-type intent, temporal intent, ambiguity (sequence classification);
    entity tags, keyword tags, decomposition split points (token classification);
    vocabulary-level expansion terms (weight-tied to the token embedding).
    Spelling correction and reformulation are built on these heads in
    ``webnet.models.query.QueryAnalyzer``.
    """

    config_class = WebNetQueryConfig

    def __init__(self, config: WebNetConfig) -> None:
        super().__init__(config)
        h = config.hidden_size
        self.webnet = WebNetModel(config)
        self.intent_head = nn.Linear(h, len(config.intent_labels))
        self.temporal_head = nn.Linear(h, len(config.temporal_labels))
        self.ambiguity_head = nn.Linear(h, 1)
        self.ner_head = nn.Linear(h, len(config.ner_labels))
        self.keyword_head = nn.Linear(h, 1)
        self.split_head = nn.Linear(h, 1)
        self.expansion_proj = nn.Linear(h, h)
        self.expansion_bias = nn.Parameter(torch.zeros(config.vocab_size))
        self.exit_intent_heads = nn.ModuleList([nn.Linear(h, len(config.intent_labels)) for _ in config.early_exit_layers])
        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: dict[str, torch.Tensor] | None = None,
        early_exit: bool = False,
    ) -> WebNetQueryOutput:
        head0 = self.exit_intent_heads[0] if len(self.exit_intent_heads) else None
        enc = self.webnet(
            input_ids,
            attention_mask,
            exit_head=(lambda hs, m: head0(self.webnet.pool(hs, m))) if head0 is not None else None,
            exit_confidence=_softmax_confidence,
            early_exit=early_exit,
        )
        hs = enc.last_hidden_state
        pooled = self.webnet.pool(hs, attention_mask)
        # Max-pooled expansion logits over the query tokens (SPLADE-style, tied to embeddings).
        tok = F.linear(torch.tanh(self.expansion_proj(hs)), self.webnet.embed_tokens.weight, self.expansion_bias)
        if attention_mask is not None:
            tok = tok.masked_fill(~attention_mask.bool()[:, :, None], -1e4)
        out = WebNetQueryOutput(
            intent_logits=self.intent_head(pooled),
            temporal_logits=self.temporal_head(pooled),
            ambiguity_logits=self.ambiguity_head(pooled).squeeze(-1),
            ner_logits=self.ner_head(hs),
            keyword_logits=self.keyword_head(hs).squeeze(-1),
            split_logits=self.split_head(hs).squeeze(-1),
            expansion_logits=tok.max(1).values,
            pooled=pooled,
            exited_at_layer=enc.exited_at_layer,
        )
        if labels is not None:
            out.loss = self._loss(out, labels, enc, attention_mask)
        return out

    def _loss(
        self, out: WebNetQueryOutput, labels: dict[str, torch.Tensor], enc: WebNetEncoderOutput, mask: torch.Tensor | None
    ) -> torch.Tensor:
        losses = []
        if "intent" in labels:
            losses.append(F.cross_entropy(out.intent_logits.float(), labels["intent"], ignore_index=-100))
            for head, h in zip(self.exit_intent_heads, enc.exit_hidden_states or ()):
                losses.append(0.3 * F.cross_entropy(head(self.webnet.pool(h, mask)).float(), labels["intent"], ignore_index=-100))
        if "temporal" in labels:
            losses.append(F.cross_entropy(out.temporal_logits.float(), labels["temporal"], ignore_index=-100))
        if "ambiguity" in labels:
            valid = labels["ambiguity"] != -100
            if valid.any():
                losses.append(
                    F.binary_cross_entropy_with_logits(out.ambiguity_logits.float()[valid], labels["ambiguity"].float()[valid])
                )
        if "ner" in labels:
            losses.append(F.cross_entropy(out.ner_logits.flatten(0, 1).float(), labels["ner"].flatten(), ignore_index=-100))
        for key, logits in (("keyword", out.keyword_logits), ("split", out.split_logits)):
            if key in labels:
                lab = labels[key].float()
                valid = labels[key] != -100
                if valid.any():
                    losses.append(F.binary_cross_entropy_with_logits(logits.float()[valid], lab[valid]))
        if "expansion" in labels:  # multi-hot over vocabulary; rows starting with -1 are ignored
            rows = labels["expansion"][:, 0] >= 0
            if rows.any():
                losses.append(
                    F.binary_cross_entropy_with_logits(
                        out.expansion_logits.float()[rows],
                        labels["expansion"].float()[rows],
                        pos_weight=torch.tensor(20.0, device=out.expansion_logits.device),
                    )
                )
        if not losses:
            raise ValueError("labels given but no known label keys found")
        return torch.stack(losses).sum()


# ------------------------------------------------------------------- WebNet-Embed


@dataclass
class WebNetEmbeddingOutput(ModelOutput):
    loss: torch.Tensor | None = None
    query_embeddings: torch.Tensor | None = None
    doc_embeddings: torch.Tensor | None = None
    per_dim_loss: dict | None = None


def info_nce(q: torch.Tensor, d: torch.Tensor, temperature: float, symmetric: bool = True) -> torch.Tensor:
    """InfoNCE with in-batch negatives. ``d`` holds B positives followed by optional hard negatives."""
    b = q.shape[0]
    logits = (q @ d.T).float() / temperature
    target = torch.arange(b, device=q.device)
    loss = F.cross_entropy(logits, target)
    if symmetric:
        loss = 0.5 * (loss + F.cross_entropy(logits[:, :b].T, target))
    return loss


class WebNetEmbeddingModel(WebNetPreTrainedModel):
    """Dual encoder with Matryoshka embeddings (e.g. 128 / 256 / 384 dims)."""

    config_class = WebNetEmbedConfig

    def __init__(self, config: WebNetConfig) -> None:
        super().__init__(config)
        self.webnet = WebNetModel(config)
        self.doc_encoder = None if config.shared_encoder else WebNetModel(config)
        self.projection = nn.Linear(config.hidden_size, config.embedding_dim, bias=False)
        self.post_init()

    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        is_query: bool = True,
        dim: int | None = None,
        normalize: bool = True,
    ) -> torch.Tensor:
        enc = self.webnet if (is_query or self.doc_encoder is None) else self.doc_encoder
        hs = enc(input_ids, attention_mask).last_hidden_state
        emb = self.projection(enc.pool(hs, attention_mask))
        if dim is not None:
            if dim not in self.config.matryoshka_dims:
                raise ValueError(f"dim {dim} not in matryoshka_dims {self.config.matryoshka_dims}")
            emb = emb[:, :dim]
        return F.normalize(emb.float(), dim=-1) if normalize else emb

    def forward(
        self,
        query_input_ids: torch.Tensor,
        query_attention_mask: torch.Tensor | None = None,
        doc_input_ids: torch.Tensor | None = None,
        doc_attention_mask: torch.Tensor | None = None,
        return_loss: bool = True,
    ) -> WebNetEmbeddingOutput:
        q = self.encode(query_input_ids, query_attention_mask, True, normalize=False)
        if doc_input_ids is None:
            return WebNetEmbeddingOutput(query_embeddings=F.normalize(q.float(), dim=-1))
        d = self.encode(doc_input_ids, doc_attention_mask, False, normalize=False)
        loss, per_dim = None, {}
        if return_loss:
            parts = []
            for m in self.config.matryoshka_dims:
                lm = info_nce(
                    F.normalize(q[:, :m].float(), dim=-1),
                    F.normalize(d[:, :m].float(), dim=-1),
                    self.config.contrastive_temperature,
                )
                per_dim[m] = lm.detach()
                parts.append(lm)
            loss = torch.stack(parts).mean()
        return WebNetEmbeddingOutput(
            loss=loss,
            query_embeddings=F.normalize(q.float(), dim=-1),
            doc_embeddings=F.normalize(d.float(), dim=-1),
            per_dim_loss=per_dim,
        )


# -------------------------------------------------------------------- WebNet-Rank


@dataclass
class WebNetRankingOutput(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None  # raw relevance logit
    scores: torch.Tensor | None = None  # calibrated probability
    lexical_logits: torch.Tensor | None = None
    evidence_logits: torch.Tensor | None = None
    completeness_logits: torch.Tensor | None = None
    exited_at_layer: int | None = None


def pairwise_ranknet_loss(logits: torch.Tensor, labels: torch.Tensor, group: int) -> torch.Tensor:
    s, y = logits.view(-1, group), labels.view(-1, group)
    diff = s[:, :, None] - s[:, None, :]
    pref = (y[:, :, None] > y[:, None, :]).float()
    if pref.sum() == 0:
        return logits.sum() * 0
    return (F.softplus(-diff) * pref).sum() / pref.sum()


def listwise_softmax_loss(logits: torch.Tensor, labels: torch.Tensor, group: int) -> torch.Tensor:
    s, y = logits.view(-1, group), labels.view(-1, group).float()
    target = y / y.sum(-1, keepdim=True).clamp(min=1e-6)
    return -(target * s.log_softmax(-1)).sum(-1).mean()


class WebNetRankingModel(WebNetPreTrainedModel):
    """Cross-encoder over ``[CLS] query [SEP] document``.

    External, non-textual signals (normalised BM25, freshness, trust, length) enter as
    a feature vector; missing features are zeroed and flagged by a mask. A calibration
    temperature/bias pair is stored as buffers and fitted on validation data.
    """

    config_class = WebNetRankConfig

    def __init__(self, config: WebNetConfig) -> None:
        super().__init__(config)
        h = config.hidden_size
        nf = len(config.rank_features)
        self.webnet = WebNetModel(config)
        self.feature_proj = nn.Linear(2 * nf, h)
        self.score_head = nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, 1))
        self.lexical_head = nn.Linear(h, 1)
        self.evidence_head = nn.Linear(h, 1)
        self.completeness_head = nn.Linear(h, 1)
        self.exit_heads = nn.ModuleList([nn.Linear(h, 1) for _ in config.early_exit_layers])
        self.register_buffer("calibration", torch.tensor([1.0, 0.0]))  # temperature, bias
        self.post_init()

    def _features(
        self, features: torch.Tensor | None, feature_mask: torch.Tensor | None, b: int, ref: torch.Tensor
    ) -> torch.Tensor:
        nf = len(self.config.rank_features)
        if features is None:
            features = torch.zeros(b, nf, device=ref.device, dtype=ref.dtype)
            feature_mask = torch.zeros_like(features)
        if feature_mask is None:
            feature_mask = torch.ones_like(features)
        return self.feature_proj(torch.cat([features * feature_mask, feature_mask], -1).to(ref.dtype))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        features: torch.Tensor | None = None,
        feature_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        group_size: int | None = None,
        aux_labels: dict[str, torch.Tensor] | None = None,
        loss_type: str = "listwise",
        early_exit: bool = False,
    ) -> WebNetRankingOutput:
        head0 = self.exit_heads[0] if len(self.exit_heads) else None
        enc = self.webnet(
            input_ids,
            attention_mask,
            exit_head=(lambda hs, m: head0(self.webnet.pool(hs, m))) if head0 is not None else None,
            exit_confidence=_binary_confidence,
            early_exit=early_exit,
        )
        pooled = self.webnet.pool(enc.last_hidden_state, attention_mask)
        f = self._features(features, feature_mask, input_ids.shape[0], pooled)
        if enc.exited_at_layer is not None and enc.exited_at_layer < self.config.num_hidden_layers - 1 and head0 is not None:
            logits = head0(pooled).squeeze(-1)
        else:
            logits = self.score_head(torch.cat([pooled, f], -1)).squeeze(-1)
        temp, bias = self.calibration[0], self.calibration[1]
        out = WebNetRankingOutput(
            logits=logits,
            scores=torch.sigmoid(logits.float() / temp + bias),
            lexical_logits=self.lexical_head(pooled).squeeze(-1),
            evidence_logits=self.evidence_head(pooled).squeeze(-1),
            completeness_logits=self.completeness_head(pooled).squeeze(-1),
            exited_at_layer=enc.exited_at_layer,
        )
        if labels is not None:
            lab = labels.float()
            if loss_type == "pointwise" or group_size is None:
                loss = F.binary_cross_entropy_with_logits(logits.float(), lab)
            elif loss_type == "pairwise":
                loss = pairwise_ranknet_loss(logits.float(), lab, group_size)
            elif loss_type == "listwise":
                loss = listwise_softmax_loss(logits.float(), lab, group_size)
            elif loss_type == "hybrid":
                loss = (
                    listwise_softmax_loss(logits.float(), lab, group_size)
                    + 0.5 * pairwise_ranknet_loss(logits.float(), lab, group_size)
                    + 0.5 * F.binary_cross_entropy_with_logits(logits.float(), lab)
                )
            else:
                raise ValueError(f"unknown loss_type {loss_type}")
            for head, h in zip(self.exit_heads, enc.exit_hidden_states or ()):
                loss = loss + 0.3 * F.binary_cross_entropy_with_logits(
                    head(self.webnet.pool(h, attention_mask)).squeeze(-1).float(), lab
                )
            for key, lg in (
                ("lexical", out.lexical_logits),
                ("evidence", out.evidence_logits),
                ("completeness", out.completeness_logits),
            ):
                if aux_labels and key in aux_labels:
                    loss = loss + 0.2 * F.binary_cross_entropy_with_logits(lg.float(), aux_labels[key].float())
            out.loss = loss
        return out


# ------------------------------------------------------------------- WebNet-Trust


@dataclass
class WebNetTrustOutput(ModelOutput):
    loss: torch.Tensor | None = None
    signal_logits: torch.Tensor | None = None
    quality_logits: torch.Tensor | None = None


class WebNetTrustModel(WebNetPreTrainedModel):
    """Source-quality estimator: text encoder + hand-crafted page features.

    Outputs per-signal probabilities (spam, clickbait, ads, ...) and an overall quality
    estimate. This is a *quality heuristic*, not factual verification. Uncertainty is
    estimated with Monte-Carlo dropout in ``webnet.models.trust.TrustEstimator``.
    """

    config_class = WebNetTrustConfig

    def __init__(self, config: WebNetConfig) -> None:
        super().__init__(config)
        h = config.hidden_size
        self.webnet = WebNetModel(config)
        self.feature_proj = nn.Sequential(nn.Linear(config.num_trust_features, h), nn.SiLU())
        self.dropout = nn.Dropout(max(config.hidden_dropout, 0.1))
        self.signal_head = nn.Linear(2 * h, len(config.trust_signals))
        self.quality_head = nn.Linear(2 * h, 1)
        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        features: torch.Tensor | None = None,
        signal_labels: torch.Tensor | None = None,
        quality_labels: torch.Tensor | None = None,
    ) -> WebNetTrustOutput:
        hs = self.webnet(input_ids, attention_mask).last_hidden_state
        pooled = self.webnet.pool(hs, attention_mask)
        if features is None:
            features = torch.zeros(input_ids.shape[0], self.config.num_trust_features, device=pooled.device)
        z = self.dropout(torch.cat([pooled, self.feature_proj(features.to(pooled.dtype))], -1))
        out = WebNetTrustOutput(signal_logits=self.signal_head(z), quality_logits=self.quality_head(z).squeeze(-1))
        losses = []
        if signal_labels is not None:
            valid = signal_labels >= 0
            losses.append(F.binary_cross_entropy_with_logits(out.signal_logits.float()[valid], signal_labels.float()[valid]))
        if quality_labels is not None:
            losses.append(F.binary_cross_entropy_with_logits(out.quality_logits.float(), quality_labels.float()))
        if losses:
            out.loss = torch.stack(losses).sum()
        return out


# ----------------------------------------------------------------- WebNet-Extract


@dataclass
class WebNetExtractionOutput(ModelOutput):
    loss: torch.Tensor | None = None
    start_logits: torch.Tensor | None = None
    end_logits: torch.Tensor | None = None
    answerable_logits: torch.Tensor | None = None
    sentence_logits: torch.Tensor | None = None  # per token; aggregated per sentence downstream


class WebNetExtractionModel(WebNetPreTrainedModel):
    """Extractive QA over ``[CLS] question [SEP] passage`` with unanswerable detection
    and evidence-sentence scoring."""

    config_class = WebNetExtractConfig

    def __init__(self, config: WebNetConfig) -> None:
        super().__init__(config)
        h = config.hidden_size
        self.webnet = WebNetModel(config)
        self.span_head = nn.Linear(h, 2)
        self.answerable_head = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))
        self.sentence_head = nn.Linear(h, 1)
        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
        start_positions: torch.Tensor | None = None,
        end_positions: torch.Tensor | None = None,
        answerable: torch.Tensor | None = None,
        sentence_labels: torch.Tensor | None = None,
    ) -> WebNetExtractionOutput:
        hs = self.webnet(input_ids, attention_mask).last_hidden_state
        start, end = self.span_head(hs).unbind(-1)
        if context_mask is not None:  # only passage tokens (plus CLS at 0) may be selected
            allowed = context_mask.bool().clone()
            allowed[:, 0] = True
            start = start.masked_fill(~allowed, -1e4)
            end = end.masked_fill(~allowed, -1e4)
        out = WebNetExtractionOutput(
            start_logits=start,
            end_logits=end,
            answerable_logits=self.answerable_head(hs[:, 0]).squeeze(-1),
            sentence_logits=self.sentence_head(hs).squeeze(-1),
        )
        if start_positions is not None and end_positions is not None:
            # Unanswerable examples point at index 0 (CLS), the SQuAD 2.0 convention.
            loss = 0.5 * (F.cross_entropy(start.float(), start_positions) + F.cross_entropy(end.float(), end_positions))
            if answerable is not None:
                loss = loss + F.binary_cross_entropy_with_logits(out.answerable_logits.float(), answerable.float())
            if sentence_labels is not None:
                valid = sentence_labels != -100
                if valid.any():
                    loss = loss + 0.5 * F.binary_cross_entropy_with_logits(
                        out.sentence_logits.float()[valid], sentence_labels.float()[valid]
                    )
            out.loss = loss
        return out


TASK_TO_CLASS: dict[str, type[WebNetPreTrainedModel]] = {
    "backbone": WebNetModel,
    "query": WebNetQueryModel,
    "embed": WebNetEmbeddingModel,
    "rank": WebNetRankingModel,
    "trust": WebNetTrustModel,
    "extract": WebNetExtractionModel,
}


def model_for_config(config: WebNetConfig) -> WebNetPreTrainedModel:
    return TASK_TO_CLASS[config.task](config)


__all__ = [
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
    "info_nce",
    "pairwise_ranknet_loss",
    "listwise_softmax_loss",
    "RMSNorm",
    "RotaryEmbedding",
]
