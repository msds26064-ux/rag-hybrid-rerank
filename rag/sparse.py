"""
Sparse (keyword) retrieval with BM25.

BM25 scores a chunk by how often the query's words appear in it, weighted by
how rare those words are across the collection (IDF) and normalised by chunk
length. It is excellent at exact matches - product codes (NP-X2-128),
error codes (E-204), policy numbers (WP-07) - which dense embeddings often blur.

The tokenizer keeps hyphenated codes as one token AND adds their parts, so
"E-204" matches both "e-204" and "204".
"""
from __future__ import annotations

import re
from typing import List, Dict, Tuple

from rank_bm25 import BM25Okapi

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "of", "to", "in", "on", "for",
    "and", "or", "with", "what", "how", "do", "does", "can", "i", "my", "it", "this",
    "that", "if", "at", "by", "from", "as", "which", "when", "who", "me", "you",
}
_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> List[str]:
    tokens = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in STOPWORDS:
            continue
        tokens.append(tok)
        if "-" in tok:
            tokens.extend(p for p in tok.split("-") if p not in STOPWORDS)
    return tokens


class BM25Retriever:
    def __init__(self, chunks: List[Dict]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def search(self, query: str, k: int = 10) -> List[Tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [(i, float(scores[i])) for i in ranked[:k] if scores[i] > 0]
