"""WebNet-Rank inference helper: batched cross-encoder scoring, calibration, adaptive depth."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ...utils import best_amp_dtype, select_device
from ..formatting import format_doc, format_query
from ..modeling_webnet import WebNetRankingModel


def fit_temperature(logits: np.ndarray, labels: np.ndarray, steps: int = 300) -> tuple[float, float]:
    """Platt-style calibration: fit (temperature, bias) minimising NLL on held-out data.

    Falls back to the identity (1, 0) if the data are degenerate (single class, constant
    logits) or the optimisation does not converge to finite values."""
    y_np = np.asarray(labels, dtype=np.float64)
    x_np = np.asarray(logits, dtype=np.float64)
    if len(x_np) < 2 or y_np.min() == y_np.max() or np.ptp(x_np) < 1e-8:
        return 1.0, 0.0
    x, y = torch.tensor(x_np), torch.tensor(y_np)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([log_t, b], lr=0.05)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(x / log_t.clamp(-5, 5).exp() + b, y)
        loss.backward()
        opt.step()
    t, bias = float(log_t.detach().clamp(-5, 5).exp()), float(b.detach())
    return (t, bias) if np.isfinite(t) and np.isfinite(bias) else (1.0, 0.0)


def adaptive_depth(complexity: float, first_stage_scores: list[float], min_k: int = 10, max_k: int = 100) -> int:
    """How many candidates to rerank.

    Complex/ambiguous queries and flat first-stage score distributions (low margin
    between the head and the tail) get a deeper rerank; confident, simple queries stop
    early. Returns an integer in [min_k, max_k].
    """
    if not first_stage_scores:
        return 0
    s = np.sort(np.asarray(first_stage_scores, dtype=np.float64))[::-1]
    spread = s.max() - s.min()
    margin = (s[0] - s[min(len(s) - 1, 4)]) / spread if spread > 0 else 0.0
    uncertainty = 1.0 - float(np.clip(margin, 0.0, 1.0))
    frac = float(np.clip(0.5 * complexity + 0.5 * uncertainty, 0.0, 1.0))
    return int(min(len(s), round(min_k + frac * (max_k - min_k))))


class Reranker:
    def __init__(
        self,
        model: WebNetRankingModel,
        tokenizer,
        device: str | torch.device | None = None,
        max_len: int = 320,
        use_amp: bool = True,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = select_device(str(device) if device else None)
        self.model.to(self.device).eval()
        self.max_len = max_len
        self.amp_dtype = best_amp_dtype(self.device) if use_amp else None

    @classmethod
    def from_pretrained(cls, path: str | Path, device: str | None = None, **kw) -> Reranker:
        from ...tokenizer import load_tokenizer

        return cls(WebNetRankingModel.from_pretrained(str(path)), load_tokenizer(path), device, **kw)

    @torch.inference_mode()
    def score(
        self,
        query: str,
        docs: list[str],
        titles: list[str | None] | None = None,
        features: np.ndarray | None = None,
        feature_mask: np.ndarray | None = None,
        batch_size: int = 32,
        early_exit: bool = False,
    ) -> dict[str, np.ndarray]:
        titles = titles or [None] * len(docs)
        q = format_query(query)
        res = {k: np.zeros(len(docs), dtype=np.float32) for k in ("logits", "scores", "lexical", "evidence", "completeness")}
        for i in range(0, len(docs), batch_size):
            chunk = [format_doc(d, t) for d, t in zip(docs[i : i + batch_size], titles[i : i + batch_size])]
            enc = self.tokenizer(
                [q] * len(chunk), chunk, padding=True, truncation="only_second", max_length=self.max_len, return_tensors="pt"
            )
            f = fm = None
            if features is not None:
                f = torch.tensor(features[i : i + batch_size], dtype=torch.float32, device=self.device)
                fm = (
                    torch.tensor(feature_mask[i : i + batch_size], dtype=torch.float32, device=self.device)
                    if feature_mask is not None
                    else None
                )
            with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
                out = self.model(
                    enc["input_ids"].to(self.device),
                    enc["attention_mask"].to(self.device),
                    features=f,
                    feature_mask=fm,
                    early_exit=early_exit,
                )
            sl = slice(i, i + len(chunk))
            res["logits"][sl] = out.logits.float().cpu().numpy()
            res["scores"][sl] = out.scores.float().cpu().numpy()
            res["lexical"][sl] = torch.sigmoid(out.lexical_logits.float()).cpu().numpy()
            res["evidence"][sl] = torch.sigmoid(out.evidence_logits.float()).cpu().numpy()
            res["completeness"][sl] = torch.sigmoid(out.completeness_logits.float()).cpu().numpy()
        return res

    def calibrate(self, logits: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
        t, b = fit_temperature(logits, labels)
        self.model.calibration.copy_(torch.tensor([t, b]))
        return t, b
