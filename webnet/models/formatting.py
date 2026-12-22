"""Canonical input formats shared by training and inference (they must match)."""

from __future__ import annotations


def format_query(query: str) -> str:
    return f"[QUERY] {query.strip()}"


def format_doc(text: str, title: str | None = None) -> str:
    text = text.strip()
    return f"[TITLE] {title.strip()} [DOC] {text}" if title else f"[DOC] {text}"


def format_trust_input(text: str, url: str | None = None, title: str | None = None) -> str:
    parts = []
    if url:
        parts.append(f"[URL] {url}")
    if title:
        parts.append(f"[TITLE] {title}")
    parts.append(f"[DOC] {text.strip()}")
    return " ".join(parts)
