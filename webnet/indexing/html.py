"""Dependency-free HTML main-content and metadata extraction (stdlib ``html.parser``).

Used for local HTML files and as a Python-side fallback; the Go crawler performs the
same extraction at crawl time.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

_SKIP = {"script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg", "iframe", "template"}
_BLOCK = {
    "p",
    "div",
    "section",
    "article",
    "main",
    "li",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "br",
    "tr",
    "td",
    "blockquote",
    "pre",
    "dd",
    "dt",
    "figcaption",
}
_BOILER = re.compile(r"(cookie|subscribe|sign up|newsletter|all rights reserved|privacy policy|terms of (use|service))", re.I)


class _Extractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip_depth = 0
        self.in_title = False
        self.title = ""
        self.meta: dict[str, str] = {}
        self.blocks: list[list[str]] = [[]]
        self.links = 0
        self.canonical: str | None = None
        self.lang: str | None = None
        self.in_article = 0

    def handle_starttag(self, tag, attrs):
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag == "html" and a.get("lang"):
            self.lang = a["lang"]
        if tag in _SKIP:
            self.skip_depth += 1
        elif tag == "title":
            self.in_title = True
        elif tag == "meta":
            key = (a.get("name") or a.get("property") or a.get("itemprop") or "").lower()
            if key and a.get("content"):
                self.meta[key] = a["content"]
        elif tag == "link" and a.get("rel", "").lower() == "canonical":
            self.canonical = a.get("href")
        elif tag == "a":
            self.links += 1
        elif tag == "time" and a.get("datetime"):
            self.meta.setdefault("time", a["datetime"])
        if tag in ("article", "main"):
            self.in_article += 1
        if tag in _BLOCK:
            self.blocks.append([])

    def handle_endtag(self, tag):
        if tag in _SKIP and self.skip_depth:
            self.skip_depth -= 1
        elif tag == "title":
            self.in_title = False
        if tag in ("article", "main") and self.in_article:
            self.in_article -= 1
        if tag in _BLOCK:
            self.blocks.append([])

    def handle_data(self, data):
        if self.in_title:
            self.title += data
        elif not self.skip_depth:
            self.blocks[-1].append(data)


def extract_main_content(html: str, url: str | None = None, min_block_words: int = 6) -> dict:
    p = _Extractor()
    try:
        p.feed(html)
        p.close()
    except Exception:  # noqa: S110 - malformed markup: keep what was parsed
        pass
    blocks = [re.sub(r"\s+", " ", "".join(b)).strip() for b in p.blocks]
    good = [b for b in blocks if len(b.split()) >= min_block_words and not (_BOILER.search(b) and len(b.split()) < 25)]
    m = p.meta
    published = m.get("article:published_time") or m.get("datepublished") or m.get("date") or m.get("dc.date") or m.get("time")
    return {
        "url": url,
        "canonical_url": p.canonical,
        "title": (m.get("og:title") or p.title or "").strip(),
        "description": m.get("description") or m.get("og:description") or "",
        "author": m.get("author") or m.get("article:author") or "",
        "published": published,
        "language": p.lang,
        "text": "\n\n".join(good),
        "num_links": p.links,
    }
