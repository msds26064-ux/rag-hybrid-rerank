"""
Step 1 - Document loading.
Reads every .txt, .md and .pdf file in a folder and returns a list of
{"source": filename, "text": full_text} dictionaries.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Dict

SUPPORTED = {".txt", ".md", ".pdf"}


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def load_documents(folder: str | Path) -> List[Dict]:
    folder = Path(folder)
    docs = []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in SUPPORTED:
            continue
        text = _read_pdf(path) if path.suffix.lower() == ".pdf" else path.read_text(encoding="utf-8")
        text = text.strip()
        if text:
            docs.append({"source": path.name, "text": text})
    if not docs:
        raise FileNotFoundError(f"No .txt/.md/.pdf documents found in {folder}")
    return docs
