"""
Reciprocal Rank Fusion (RRF).

BM25 scores (0..20+) and cosine scores (-1..1) are on different scales, so we
fuse by RANK instead of raw score:

    RRF(d) = sum over retrievers r of  weight_r / (k + rank_r(d))

k = 60 is the standard constant from Cormack et al. (2009). A chunk that ranks
well in both lists gets the highest fused score.
"""
from __future__ import annotations

from typing import Dict, List, Tuple


def reciprocal_rank_fusion(
    result_lists: Dict[str, List[Tuple[int, float]]],
    weights: Dict[str, float] | None = None,
    k: int = 60,
) -> List[Tuple[int, float]]:
    weights = weights or {}
    fused: Dict[int, float] = {}
    for name, results in result_lists.items():
        w = weights.get(name, 1.0)
        for rank, (doc_id, _score) in enumerate(results, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + w / (k + rank)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)
