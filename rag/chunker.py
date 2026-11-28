"""
Step 2 - Chunking.
Splits each document into overlapping chunks of roughly `chunk_size` characters.
It splits on paragraph boundaries first, then on sentences, so chunks do not
cut sentences in half. The final sentence(s) of one chunk (up to `overlap` characters) are
repeated at the start of the next, so information on a boundary is not lost.
"""
from __future__ import annotations

import re
from typing import List, Dict


def _split_units(text: str) -> List[str]:
    """Paragraphs, and sentences inside paragraphs that are too long."""
    units = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if para:
            units.extend(re.split(r"(?<=[.!?])\s+", para))
    return [u for u in units if u]


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 120) -> List[str]:
    """Pack whole sentences into chunks; carry the last sentence(s) (up to
    `overlap` characters) into the next chunk."""
    chunks, current = [], []

    def length(units):
        return sum(len(u) + 1 for u in units)

    for unit in _split_units(text):
        if current and length(current) + len(unit) > chunk_size:
            chunks.append(" ".join(current))
            carry = []
            for u in reversed(current):
                if length(carry) + len(u) > overlap:
                    break
                carry.insert(0, u)
            current = carry
        current.append(unit)
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_documents(docs: List[Dict], chunk_size: int = 500, overlap: int = 120) -> List[Dict]:
    out = []
    for doc in docs:
        for i, piece in enumerate(chunk_text(doc["text"], chunk_size, overlap)):
            out.append({"id": len(out), "source": doc["source"], "chunk_index": i, "text": piece})
    return out
