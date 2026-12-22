"""Sentence-aligned long-document chunking that keeps character offsets."""

from __future__ import annotations

from dataclasses import dataclass

from ..textutils import split_sentences


@dataclass
class Chunk:
    text: str
    char_start: int
    char_end: int
    index: int


def chunk_text(text: str, max_words: int = 160, overlap_words: int = 40) -> list[Chunk]:
    sents = split_sentences(text)
    if not sents:
        return [Chunk(text, 0, len(text), 0)] if text.strip() else []
    chunks: list[Chunk] = []
    i = 0
    while i < len(sents):
        n, j = 0, i
        while j < len(sents) and (n == 0 or n + len(sents[j][2].split()) <= max_words):
            n += len(sents[j][2].split())
            j += 1
        start, end = sents[i][0], sents[j - 1][1]
        chunks.append(Chunk(text[start:end], start, end, len(chunks)))
        if j >= len(sents):
            break
        # step back so consecutive chunks overlap by ~overlap_words
        back, k = 0, j
        while k - 1 > i and back + len(sents[k - 1][2].split()) <= overlap_words:
            k -= 1
            back += len(sents[k][2].split())
        i = k if k > i else j
    return chunks
