"""Optional adapters for legitimate external search providers.

WebNet never needs these: the default path searches your own index. When configured,
a provider supplies candidate documents (title, url, snippet) that WebNet's neural
models then rank, assess and extract evidence from. Model weights alone cannot access
the internet.
"""

from __future__ import annotations

import os
from typing import Protocol

import httpx


class SearchProvider(Protocol):
    name: str

    def search(self, query: str, count: int = 20) -> list[dict]: ...


class SearxNGProvider:
    """Self-hosted SearXNG instance (JSON output must be enabled on the instance)."""

    name = "searxng"

    def __init__(self, base_url: str | None = None, timeout: float = 10.0) -> None:
        self.base_url = (base_url or os.environ.get("WEBNET_SEARXNG_URL", "")).rstrip("/")
        if not self.base_url:
            raise ValueError("set WEBNET_SEARXNG_URL or pass base_url")
        self.timeout = timeout

    def search(self, query: str, count: int = 20) -> list[dict]:
        r = httpx.get(f"{self.base_url}/search", params={"q": query, "format": "json"}, timeout=self.timeout)
        r.raise_for_status()
        return [
            {
                "id": it.get("url"),
                "url": it.get("url"),
                "title": it.get("title", ""),
                "text": it.get("content", ""),
                "published": it.get("publishedDate"),
            }
            for it in r.json().get("results", [])[:count]
            if it.get("url")
        ]


class BraveSearchProvider:
    """Brave Search API (requires BRAVE_API_KEY; subject to Brave's terms)."""

    name = "brave"

    def __init__(self, api_key: str | None = None, timeout: float = 10.0) -> None:
        self.api_key = api_key or os.environ.get("BRAVE_API_KEY")
        if not self.api_key:
            raise ValueError("set BRAVE_API_KEY")
        self.timeout = timeout

    def search(self, query: str, count: int = 20) -> list[dict]:
        r = httpx.get(
            "https://api.search.brave.com/res/v1/web/search",
            params={"q": query, "count": min(count, 20)},
            headers={"X-Subscription-Token": self.api_key, "Accept": "application/json"},
            timeout=self.timeout,
        )
        r.raise_for_status()
        return [
            {
                "id": it["url"],
                "url": it["url"],
                "title": it.get("title", ""),
                "text": it.get("description", ""),
                "published": it.get("page_age"),
            }
            for it in r.json().get("web", {}).get("results", [])
        ]


def provider_from_env(*, default: str = "") -> SearchProvider | None:
    name = (os.environ.get("WEBNET_SEARCH_PROVIDER") or default).lower()
    if name == "searxng":
        return SearxNGProvider(os.getenv("WEBNET_SEARXNG_URL") or "http://127.0.0.1:8080")
    if name == "brave":
        return BraveSearchProvider()
    if name:
        raise ValueError("WEBNET_SEARCH_PROVIDER must be brave or searxng")
    return None


class LiveSearchError(RuntimeError):
    pass


def live_documents(query: str, count: int, provider: SearchProvider | None = None) -> list[dict]:
    try:
        source = provider or provider_from_env(default="searxng")
    except ValueError as exc:
        raise LiveSearchError(str(exc)) from exc
    try:
        return source.search(query, min(count, 20))
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise LiveSearchError(f"Check {source.name} connectivity, credentials and JSON search support.") from exc
