"""
Answer generation (the "G" in RAG).

Three interchangeable backends, chosen automatically:

1. "api"   - any OpenAI-compatible chat API (OpenAI, Groq, Together, OpenRouter,
             or a local Ollama server). Used when LLM_API_KEY is set, or when
             LLM_BASE_URL points at Ollama.
2. "local" - a small Hugging Face seq2seq model (google/flan-t5-base by default)
             that runs on CPU with no API key.
3. "extractive" - no LLM at all: returns the best-matching sentences from the
             retrieved chunks. Always works, useful for offline demos/testing.

Set LLM_BACKEND=api|local|extractive to force one.
"""
from __future__ import annotations

import os
import re
from typing import List, Dict

PROMPT_TEMPLATE = """You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say "I could not find this in the documents."
Cite the sources you used in square brackets, e.g. [1], [2].

Context:
{context}

Question: {question}

Answer:"""


def build_context(chunks: List[Dict]) -> str:
    """Number each retrieved chunk so the LLM can cite it."""
    return "\n\n".join(
        f"[{i}] (source: {c['source']})\n{c['text']}" for i, c in enumerate(chunks, 1)
    )


def build_prompt(question: str, chunks: List[Dict]) -> str:
    return PROMPT_TEMPLATE.format(context=build_context(chunks), question=question)


class Generator:
    def __init__(self, backend: str | None = None):
        self.backend = backend or os.getenv("LLM_BACKEND") or self._auto_backend()
        self._model = None
        if self.backend == "api":
            from openai import OpenAI

            self.client = OpenAI(
                api_key=os.getenv("LLM_API_KEY", "ollama"),
                base_url=os.getenv("LLM_BASE_URL") or None,
            )
            self.model_name = os.getenv("LLM_MODEL", "gpt-4o-mini")
        elif self.backend == "local":
            # Load the seq2seq model directly (works with transformers v4 and v5)
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self.model_name = os.getenv("LOCAL_MODEL", "google/flan-t5-base")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)

    @staticmethod
    def _auto_backend() -> str:
        if os.getenv("LLM_API_KEY") or os.getenv("LLM_BASE_URL"):
            return "api"
        try:
            import transformers  # noqa: F401
            return "local"
        except ImportError:
            return "extractive"

    def generate(self, question: str, chunks: List[Dict]) -> str:
        if not chunks:
            return "I could not find this in the documents."
        prompt = build_prompt(question, chunks)

        if self.backend == "api":
            resp = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )
            return resp.choices[0].message.content.strip()

        if self.backend == "local":
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            output_ids = self._model.generate(**inputs, max_new_tokens=200)
            return self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

        return self._extractive(question, chunks)

    @staticmethod
    def _extractive(question: str, chunks: List[Dict], n_sentences: int = 3) -> str:
        """Pick the sentences with the most word overlap with the question."""
        q_words = set(re.findall(r"\w+", question.lower())) - _STOP
        scored = []
        for idx, c in enumerate(chunks, 1):
            for sent in re.split(r"(?<=[.!?])\s+", c["text"]):
                words = set(re.findall(r"\w+", sent.lower()))
                score = len(q_words & words)
                if score:
                    scored.append((score, -idx, sent.strip(), idx))
        if not scored:
            return "I could not find this in the documents."
        scored.sort(reverse=True)
        return " ".join(f"{s} [{i}]" for _, _, s, i in scored[:n_sentences])


_STOP = {
    "the", "a", "an", "is", "are", "of", "to", "in", "and", "or", "what", "how",
    "does", "do", "why", "which", "for", "on", "with", "it", "be", "can", "i",
}
