"""
Hybrid RAG pipeline.

  INDEXING:  load -> chunk -> (a) BM25 keyword index
                              (b) dense embedding matrix   -> saved to index/
  QUERYING:  question -> BM25 top-N  ┐
                         Dense top-N ┴-> Reciprocal Rank Fusion -> top candidates
                      -> Cross-encoder re-rank -> top-k context -> LLM answer
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from .chunker import chunk_documents
from .dense import DenseRetriever, Embedder
from .fusion import reciprocal_rank_fusion
from .generator import Generator
from .loader import load_documents
from .sparse import BM25Retriever


class HybridRAG:
    def __init__(self, index_dir: str = "index", embedder=None, reranker=None,
                 generator: Generator | None = None, use_reranker: bool = True,
                 bm25_weight: float = 1.0, dense_weight: float = 1.0):
        self.index_dir = Path(index_dir)
        self.embedder = embedder or Embedder()
        self.use_reranker = use_reranker
        self._reranker = reranker
        self._generator = generator
        self.weights = {"bm25": bm25_weight, "dense": dense_weight}
        self.chunks: List[Dict] | None = None

    # lazy-load heavy models only when needed
    @property
    def reranker(self):
        if self._reranker is None:
            from .reranker import CrossEncoderReranker
            self._reranker = CrossEncoderReranker()
        return self._reranker

    @property
    def generator(self) -> Generator:
        if self._generator is None:
            self._generator = Generator()
        return self._generator

    # ---------------- indexing ----------------
    def ingest(self, data_dir: str, chunk_size: int = 400, overlap: int = 100) -> Dict:
        docs = load_documents(data_dir)
        chunks = chunk_documents(docs, chunk_size, overlap)
        matrix = self.embedder.encode([c["text"] for c in chunks])
        self.index_dir.mkdir(parents=True, exist_ok=True)
        np.save(self.index_dir / "embeddings.npy", matrix)
        (self.index_dir / "chunks.json").write_text(json.dumps(chunks, indent=2), encoding="utf-8")
        self._build(chunks, matrix)
        return {"documents": len(docs), "chunks": len(chunks), "dim": matrix.shape[1]}

    def _build(self, chunks, matrix):
        self.chunks = chunks
        self.bm25 = BM25Retriever(chunks)  # BM25 is cheap, rebuilt from chunks
        self.dense = DenseRetriever(self.embedder, matrix)

    def _ensure_loaded(self):
        if self.chunks is None:
            if not (self.index_dir / "chunks.json").exists():
                raise RuntimeError("No index found. Run:  python main.py ingest")
            chunks = json.loads((self.index_dir / "chunks.json").read_text(encoding="utf-8"))
            self._build(chunks, np.load(self.index_dir / "embeddings.npy"))

    # ---------------- retrieval ----------------
    def _hits(self, ranked, score_key="score") -> List[Dict]:
        out = []
        for idx, score in ranked:
            h = dict(self.chunks[idx])
            h[score_key] = score
            out.append(h)
        return out

    def retrieve(self, question: str, k: int = 4, candidates: int = 10) -> Dict[str, List[Dict]]:
        """Return every stage so the effect of each component is visible."""
        self._ensure_loaded()
        bm25_res = self.bm25.search(question, candidates)
        dense_res = self.dense.search(question, candidates)
        fused = reciprocal_rank_fusion({"bm25": bm25_res, "dense": dense_res}, self.weights)

        stages = {
            "bm25": self._hits(bm25_res[:k]),
            "dense": self._hits(dense_res[:k]),
            "hybrid": self._hits(fused[:k]),
        }
        cand = self._hits(fused[:candidates])
        stages["final"] = (self.reranker.rerank(question, cand, top_n=k)
                           if self.use_reranker else stages["hybrid"])
        return stages

    def ask(self, question: str, k: int = 4) -> Dict:
        stages = self.retrieve(question, k)
        answer = self.generator.generate(question, stages["final"])
        return {"question": question, "answer": answer, "sources": stages["final"], "stages": stages}
