"""
Re-ranking with a cross-encoder.

A bi-encoder (used for dense retrieval) embeds query and chunk separately.
A cross-encoder reads the (query, chunk) pair TOGETHER and outputs a relevance
score, which is far more accurate but too slow to run on the whole collection.
So we run it only on the ~10 fused candidates and keep the best top_n.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2 (trained on MS MARCO passage ranking).
"""
from __future__ import annotations

import os
from typing import List, Dict

DEFAULT_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")


class CrossEncoderReranker:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: List[Dict], top_n: int = 4) -> List[Dict]:
        if not candidates:
            return []
        scores = self.model.predict([(query, c["text"]) for c in candidates])
        for c, s in zip(candidates, scores):
            c["rerank_score"] = float(s)
        return sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)[:top_n]
