"""WebNet-Trust: interpretable page-quality features and the neural estimator.

Source-quality estimation is a heuristic signal about *how a page looks* (spam,
clickbait, missing authorship, ...). It is **not** fact checking and must never be
presented as verification that a page's claims are true.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import torch

from ...textutils import split_sentences, words
from ...utils import select_device
from ..formatting import format_trust_input
from ..modeling_webnet import WebNetTrustModel

FEATURE_NAMES = [
    "ad_density",
    "exclamation_ratio",
    "caps_ratio",
    "clickbait_phrases",
    "has_author",
    "has_publisher",
    "citation_density",
    "length_norm",
    "duplicate_sentence_ratio",
    "suspicious_url",
    "link_density",
    "manipulative_terms",
]
_AD = re.compile(
    r"\b(advertisement|sponsored|buy now|click here|promo code|discount|subscribe now|affiliate|shop now|free shipping|order now)\b",
    re.I,
)
_CLICKBAIT = re.compile(
    r"(you won'?t believe|shocking|this one (weird )?trick|what happens next|top \d+|will blow your mind|doctors hate|number \d+ will|jaw-?dropping|gone wrong)",
    re.I,
)
_MANIP = re.compile(
    r"\b(act now|limited time|guaranteed|miracle|secret they|risk-free|100% free|urgent|last chance|don'?t miss|exclusive offer|once in a lifetime)\b",
    re.I,
)
_AUTHOR = re.compile(r"(\bby [A-Z][a-z]+ [A-Z][a-z]+|\bauthor:|\bwritten by\b|\bstaff writer\b)", re.I)
_PUBLISHER = re.compile(r"(\babout us\b|\bcontact us\b|\beditorial (policy|standards)\b|©|\bcopyright\b|\bpublished by\b)", re.I)
_CITATION = re.compile(
    r"(\[\d+\]|\baccording to\b|\bet al\.|\bdoi:|\bjournal of\b|\bsource:|\breferences?\b|\bstudy (by|published))", re.I
)
_LINK = re.compile(r"https?://\S+")
SUSPICIOUS_TLDS = {"zip", "mov", "xyz", "top", "click", "loan", "work", "gq", "tk", "ml", "cf", "ga", "rest", "cam"}


def url_suspicion(url: str | None) -> float:
    if not url:
        return 0.0
    try:
        parts = urlsplit(url if "://" in url else "http://" + url)
    except ValueError:
        return 1.0
    host = (parts.hostname or "").lower()
    score = 0.0
    try:
        ipaddress.ip_address(host)
        score += 0.5
    except ValueError:
        pass
    if host.rsplit(".", 1)[-1] in SUSPICIOUS_TLDS:
        score += 0.3
    if host.count("-") >= 3 or sum(c.isdigit() for c in host) >= 5:
        score += 0.2
    if "@" in url or len(url) > 150 or host.count(".") >= 5:
        score += 0.2
    if "xn--" in host:
        score += 0.2
    return min(score, 1.0)


def page_features(text: str, url: str | None = None, html_links: int | None = None) -> np.ndarray:
    ws = words(text, lower=False)
    n = max(len(ws), 1)
    sents = [s for _, _, s in split_sentences(text)] or [text]
    dup = Counter(s.lower() for s in sents)
    links = html_links if html_links is not None else len(_LINK.findall(text))
    feats = [
        min(len(_AD.findall(text)) * 100 / n / 5, 1.0),
        min(text.count("!") / max(len(sents), 1), 1.0),
        min(sum(1 for w in ws if len(w) > 2 and w.isupper()) / n * 10, 1.0),
        min(len(_CLICKBAIT.findall(text)) / 2, 1.0),
        float(bool(_AUTHOR.search(text))),
        float(bool(_PUBLISHER.search(text))),
        min(len(_CITATION.findall(text)) * 100 / n / 3, 1.0),
        min(math.log1p(n) / math.log1p(2000), 1.0),
        sum(c - 1 for c in dup.values()) / max(len(sents), 1),
        url_suspicion(url),
        min(links * 100 / n / 10, 1.0),
        min(len(_MANIP.findall(text)) / 2, 1.0),
    ]
    return np.asarray(feats, dtype=np.float32)


def rule_signals(feats: np.ndarray) -> dict[str, float]:
    """Transparent rule-based mapping from features to the 10 trust signals (0..1, higher = more present)."""
    f = dict(zip(FEATURE_NAMES, feats.tolist()))
    sig = {
        "spam": min(1.0, 0.5 * f["ad_density"] + 0.3 * f["manipulative_terms"] + 0.3 * f["link_density"]),
        "duplication": min(1.0, 2 * f["duplicate_sentence_ratio"]),
        "clickbait": min(1.0, f["clickbait_phrases"] + 0.3 * f["caps_ratio"] + 0.2 * f["exclamation_ratio"]),
        "excessive_ads": f["ad_density"],
        "author_transparency": f["has_author"],
        "publisher_transparency": f["has_publisher"],
        "citations": f["citation_density"],
        "completeness": f["length_norm"],
        "manipulative_language": f["manipulative_terms"],
        "suspicious_url": f["suspicious_url"],
    }
    return sig


def rule_quality(sig: dict[str, float]) -> float:
    neg = (
        sig["spam"]
        + sig["duplication"]
        + sig["clickbait"]
        + sig["excessive_ads"]
        + sig["manipulative_language"]
        + sig["suspicious_url"]
    ) / 6
    pos = (sig["author_transparency"] + sig["publisher_transparency"] + sig["citations"] + sig["completeness"]) / 4
    return float(np.clip(0.55 + 0.45 * pos - 0.9 * neg, 0.0, 1.0))


@dataclass
class TrustReport:
    quality: float
    uncertainty: float
    signals: dict[str, float]
    features: dict[str, float]
    source: str
    disclaimer: str = "Heuristic source-quality estimate; not a verification of factual accuracy."

    def to_dict(self) -> dict:
        return asdict(self)


class TrustEstimator:
    def __init__(
        self, model: WebNetTrustModel | None = None, tokenizer=None, device: str | None = None, max_len: int = 384
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = select_device(device)
        self.max_len = max_len
        if model is not None:
            model.to(self.device).eval()

    @classmethod
    def from_pretrained(cls, path: str | Path, device: str | None = None) -> TrustEstimator:
        from ...tokenizer import load_tokenizer

        return cls(WebNetTrustModel.from_pretrained(str(path)), load_tokenizer(path), device)

    def estimate(self, text: str, url: str | None = None, title: str | None = None, mc_samples: int = 8) -> TrustReport:
        return self.estimate_batch([text], [url], [title], mc_samples)[0]

    @torch.no_grad()
    def estimate_batch(
        self, texts: list[str], urls: list[str | None] | None = None, titles: list[str | None] | None = None, mc_samples: int = 8
    ) -> list[TrustReport]:
        urls = urls or [None] * len(texts)
        titles = titles or [None] * len(texts)
        feats = np.stack([page_features(t, u) for t, u in zip(texts, urls)])
        if self.model is None:
            reports = []
            for f in feats:
                sig = rule_signals(f)
                reports.append(TrustReport(rule_quality(sig), 0.5, sig, dict(zip(FEATURE_NAMES, f.tolist())), "rules"))
            return reports
        enc = self.tokenizer(
            [format_trust_input(t, u, ti) for t, u, ti in zip(texts, urls, titles)],
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        ).to(self.device)
        ft = torch.tensor(feats, device=self.device)
        # Monte-Carlo dropout: keep dropout active to sample the predictive distribution.
        self.model.train()
        qs, ss = [], []
        try:
            for _ in range(max(mc_samples, 1)):
                out = self.model(enc["input_ids"], enc["attention_mask"], features=ft)
                qs.append(torch.sigmoid(out.quality_logits.float()))
                ss.append(torch.sigmoid(out.signal_logits.float()))
        finally:
            self.model.eval()
        q = torch.stack(qs)  # (S, B)
        s = torch.stack(ss).mean(0)
        qm = q.mean(0)
        entropy = -(qm * torch.log(qm + 1e-9) + (1 - qm) * torch.log(1 - qm + 1e-9)) / math.log(2)
        unc = (0.5 * entropy + 0.5 * torch.clamp(q.std(0) * 4, max=1.0)).cpu().numpy()
        names = self.model.config.trust_signals
        return [
            TrustReport(
                float(qm[i]), float(unc[i]), dict(zip(names, s[i].tolist())), dict(zip(FEATURE_NAMES, feats[i].tolist())), "model"
            )
            for i in range(len(texts))
        ]
