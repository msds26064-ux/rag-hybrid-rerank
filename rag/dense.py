"""
Dense (semantic) retrieval.

Chunks are embedded with a Sentence-Transformer (all-MiniLM-L6-v2) and stored
as a normalised NumPy matrix. Similarity = matrix @ query_vector (cosine).
Dense search understands meaning and paraphrase ("send it back" ~ "return"),
but can miss exact identifiers.
"""
from __future__ import annotations

import os
from typing import List, Tuple

import numpy as np

DEFAULT_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def encode(self, texts: List[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(texts, batch_size=32, normalize_embeddings=True), dtype="float32"
        )


class DenseRetriever:
    def __init__(self, embedder, matrix: np.ndarray):
        self.embedder = embedder
        self.matrix = matrix

    def search(self, query: str, k: int = 10) -> List[Tuple[int, float]]:
        q = self.embedder.encode([query])[0]
        scores = self.matrix @ q
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]
