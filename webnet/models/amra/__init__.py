"""AMRA — Adaptive Multi-Signal Ranking Architecture.

    RankingScore(q, d) = sum_i w_i(q) * s_i(q, d)

``w(q)`` comes from a small gating network fed with a query descriptor (intent,
temporal intent, ambiguity, length, ...) and the availability mask of the signals.
Weights are a softmax restricted to the signals that are present, so missing features
are handled by renormalising instead of imputing.

Also provided:
  * calibrated relevance probability  p = sigmoid(a * score + b)
  * uncertainty = weighted disagreement between signals + gate entropy
  * adaptive inference budget / early exit: skip expensive signals (cross-encoder,
    evidence extraction) when the cheap-signal ranking is already confident
  * learned candidate selection: keep candidates whose calibrated probability passes a
    threshold, bounded by a minimum/maximum budget
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

from ...utils import read_json, write_json

DEFAULT_SIGNALS = ["semantic", "keyword", "quality", "temporal", "evidence", "completeness", "intent"]
QUERY_FEATURE_DIM = 16
CHEAP_SIGNALS = {"semantic", "keyword", "quality", "temporal", "completeness", "intent"}


@dataclass
class AMRAConfig:
    signals: list[str]
    query_feature_dim: int = QUERY_FEATURE_DIM
    hidden: int = 32
    dropout: float = 0.1
    early_exit_margin: float = 0.25
    early_exit_confidence: float = 0.8
    select_threshold: float = 0.05
    min_candidates: int = 5
    max_candidates: int = 50


class AMRA(nn.Module):
    def __init__(self, config: AMRAConfig | None = None) -> None:
        super().__init__()
        self.config = config or AMRAConfig(signals=list(DEFAULT_SIGNALS))
        s = len(self.config.signals)
        self.gate = nn.Sequential(
            nn.Linear(self.config.query_feature_dim + s, self.config.hidden),
            nn.SiLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.hidden, s),
        )
        nn.init.zeros_(self.gate[-1].weight)  # start from uniform weights
        nn.init.zeros_(self.gate[-1].bias)
        self.calib = nn.Parameter(torch.tensor([5.0, -2.5]))  # a, b in sigmoid(a*score+b)

    @property
    def num_signals(self) -> int:
        return len(self.config.signals)

    def weights(self, qfeat: torch.Tensor, avail: torch.Tensor) -> torch.Tensor:
        """qfeat (B, F), avail (B, S) in {0,1} -> weights (B, S) summing to 1 over available signals."""
        logits = self.gate(torch.cat([qfeat, avail], -1))
        logits = logits.masked_fill(avail <= 0, -1e4)
        return logits.softmax(-1)

    def forward(self, qfeat: torch.Tensor, signals: torch.Tensor, avail: torch.Tensor) -> dict[str, torch.Tensor]:
        """qfeat (B, F); signals (B, N, S) in [0, 1]; avail (B, S) per query (or (B, N, S) per candidate)."""
        q_avail = avail if avail.dim() == 2 else (avail.sum(1) > 0).float()
        w = self.weights(qfeat, q_avail)  # (B, S)
        cand_avail = avail[:, None, :].expand_as(signals) if avail.dim() == 2 else avail
        wc = w[:, None, :] * cand_avail
        wc = wc / wc.sum(-1, keepdim=True).clamp(min=1e-6)  # renormalise when a candidate misses a signal
        sig = signals * cand_avail
        score = (wc * sig).sum(-1)  # (B, N)
        disagreement = torch.sqrt((wc * (sig - score[..., None]) ** 2).sum(-1) + 1e-9)
        gate_entropy = -(w * torch.log(w + 1e-9)).sum(-1) / math.log(max(self.num_signals, 2))
        prob = torch.sigmoid(self.calib[0] * score + self.calib[1])
        return {
            "score": score,
            "weights": w,
            "probability": prob,
            "uncertainty": 0.7 * disagreement + 0.3 * gate_entropy[:, None],
        }

    def loss(self, out: dict[str, torch.Tensor], labels: torch.Tensor, cand_mask: torch.Tensor) -> torch.Tensor:
        """Listwise softmax over candidates + BCE on the calibrated probability."""
        score = out["score"].masked_fill(cand_mask <= 0, -1e4)
        tgt = labels * cand_mask
        tgt = tgt / tgt.sum(-1, keepdim=True).clamp(min=1e-6)
        has_pos = (labels * cand_mask).sum(-1) > 0
        lw = -(tgt * (score * 10).log_softmax(-1)).sum(-1)
        lw = lw[has_pos].mean() if has_pos.any() else score.sum() * 0
        bce = F.binary_cross_entropy(out["probability"].clamp(1e-6, 1 - 1e-6)[cand_mask > 0], labels[cand_mask > 0])
        return lw + 0.5 * bce

    # ---------------------------------------------------------------- inference helpers
    def should_exit_early(self, cheap_scores: np.ndarray, cheap_probs: np.ndarray) -> bool:
        """True if the ranking from cheap signals is confident enough to skip expensive ones."""
        if len(cheap_scores) < 2:
            return True
        s = np.sort(cheap_scores)[::-1]
        spread = max(s[0] - s[-1], 1e-6)
        return bool(
            (s[0] - s[1]) / spread >= self.config.early_exit_margin and cheap_probs.max() >= self.config.early_exit_confidence
        )

    def select_candidates(self, probs: np.ndarray) -> np.ndarray:
        """Indices (sorted by probability) kept for the expensive stage."""
        order = np.argsort(-probs)
        keep = int((probs >= self.config.select_threshold).sum())
        keep = int(np.clip(keep, min(self.config.min_candidates, len(probs)), self.config.max_candidates))
        return order[:keep]

    @torch.no_grad()
    def rank(self, qfeat: np.ndarray, signals: np.ndarray, avail: np.ndarray) -> dict[str, np.ndarray]:
        self.eval()
        out = self.forward(
            torch.tensor(qfeat, dtype=torch.float32)[None],
            torch.tensor(signals, dtype=torch.float32)[None],
            torch.tensor(avail, dtype=torch.float32)[None],
        )
        return {k: v[0].numpy() for k, v in out.items()}

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in self.state_dict().items()}, str(p / "amra.safetensors"))
        write_json(p / "amra_config.json", self.config.__dict__)

    @classmethod
    def load(cls, path: str | Path) -> AMRA:
        p = Path(path)
        m = cls(AMRAConfig(**read_json(p / "amra_config.json")))
        m.load_state_dict(load_file(str(p / "amra.safetensors")))
        return m.eval()


def minmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    lo, hi = np.nanmin(x), np.nanmax(x)
    return np.zeros_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)


def fixed_weight_scores(signals: np.ndarray, avail: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Baseline: same weighted sum with query-independent weights."""
    w = weights[None, :] * avail
    w = w / np.clip(w.sum(-1, keepdims=True), 1e-9, None)
    return (w * signals).sum(-1)
