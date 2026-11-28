# RAG Approach 2: Hybrid RAG (BM25 + Dense + RRF + Cross-Encoder Re-ranking)

This repo implements an **advanced Retrieval-Augmented Generation pipeline** that combines two retrievers and adds a re-ranking stage:

1. **BM25 keyword search** finds exact terms such as product codes, error codes and policy numbers.
2. **Dense semantic search** uses Sentence-Transformer embeddings to find passages with the same meaning even when the words differ.
3. **Reciprocal Rank Fusion (RRF)** merges the two ranked lists into one.
4. **A cross-encoder re-ranker** rescores the fused candidates by reading each (question, passage) pair together.
5. **An LLM** answers from the top re-ranked passages and cites them.

## Approach

```
INDEXING (run once)
 data/*.md|.txt|.pdf ──► Loader ──► Chunker ──┬──► BM25 index (tokenised chunks)
                                              └──► Embedder ──► embeddings.npy   ──► index/

QUERYING (every question)
                      ┌─► BM25 top-10 ───┐
 question ────────────┤                  ├─► RRF fusion ─► 10 candidates ─► Cross-encoder ─► top-4 ─► LLM ─► answer
                      └─► Dense top-10 ──┘                                    re-rank                    + citations
```

| Stage | File | What happens |
|---|---|---|
| Load | `rag/loader.py` | Reads `.txt`, `.md` and `.pdf` files |
| Chunk | `rag/chunker.py` | Sentence-aware ~400-character chunks with ~100 characters of sentence overlap |
| Sparse index | `rag/sparse.py` | `BM25Okapi` over tokenised chunks. The custom tokenizer keeps codes like `E-204` and `NP-X2-256` whole and also indexes their parts |
| Dense index | `rag/dense.py` | `all-MiniLM-L6-v2` embeddings stored as a normalised NumPy matrix. Cosine similarity is computed as a matrix-vector product |
| Fusion | `rag/fusion.py` | RRF: `score(d) = Σ weight / (60 + rank(d))`. It works on ranks, so BM25 scores (0–20) and cosine scores (−1–1) never need to be put on the same scale |
| Re-rank | `rag/reranker.py` | `cross-encoder/ms-marco-MiniLM-L-6-v2` scores each (query, chunk) pair jointly. It's more accurate than the bi-encoder but slower, so it only runs on the 10 candidates |
| Generate | `rag/generator.py` | Numbered context and a grounded prompt go to the LLM, which answers with `[n]` citations |
| Orchestration | `rag/pipeline.py` | `HybridRAG.retrieve()` returns every stage (`bm25`, `dense`, `hybrid`, `final`) so you can inspect them |

### Why hybrid?

| Query | Dense alone | BM25 alone | Hybrid + re-rank |
|---|---|---|---|
| "What does error **E-204** mean?" | ✗ ranked E-101 first (see output below) | ✓ exact match | ✓ |
| "Can I **send back** earbuds after opening them?" (the docs say "return") | ✓ understands the paraphrase | ✗ no shared keyword | ✓ |
| "How much does the **NP-X2-256** cost?" | may confuse it with NP-X2-128 | ✓ | ✓ |

Each retriever covers the other's blind spot. Fusion gets both into the candidate pool, and the cross-encoder puts the truly relevant one on top. Run `python main.py compare "<question>"` to see this side by side.

## Document collection

`data/` holds a customer-support knowledge base for a **fictional electronics retailer, NovaTech**, in 6 documents: returns policy (RP-12), warranty policy (WP-07), shipping, product catalogue (with SKUs and prices), troubleshooting error codes (E-101 to E-550), and support and payments. It's full of identifiers, which is the kind of collection where hybrid retrieval clearly beats dense-only retrieval. To use your own collection, replace the files in `data/` and re-run `ingest`.

## Project structure

```
rag-hybrid-rerank/
├── data/                 # document collection (NovaTech knowledge base)
├── rag/
│   ├── loader.py         # load .txt/.md/.pdf
│   ├── chunker.py        # sentence-aware chunking with overlap
│   ├── sparse.py         # BM25 retriever + code-aware tokenizer
│   ├── dense.py          # sentence-transformer embedder + cosine retriever
│   ├── fusion.py         # reciprocal rank fusion
│   ├── reranker.py       # cross-encoder re-ranker
│   ├── generator.py      # LLM backends (API / local / extractive)
│   └── pipeline.py       # HybridRAG orchestration
├── main.py               # CLI: ingest / ask / compare / demo / chat
├── requirements.txt
└── README.md
```

## Setup

Requires Python 3.9+.

```bash
git clone https://github.com/<your-username>/rag-hybrid-rerank.git
cd rag-hybrid-rerank
python -m venv venv
# Windows: venv\Scripts\activate      macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

The first run downloads the embedding model (~90 MB) and the cross-encoder (~90 MB). If you use the local backend, it also downloads `flan-t5-base` (~1 GB).

### Choosing the LLM (generation backend)

| Backend | How to enable | Notes |
|---|---|---|
| `local` (default) | nothing, as long as `transformers` and `torch` are installed | `google/flan-t5-base` on CPU with no key |
| `api` | set `LLM_API_KEY` (plus `LLM_BASE_URL` and `LLM_MODEL` for non-OpenAI providers) | Best answers. Any OpenAI-compatible API |
| `extractive` | `LLM_BACKEND=extractive` | No LLM. Returns the best-matching retrieved sentences |

Free option with Groq:
```bash
export LLM_API_KEY=your_groq_key
export LLM_BASE_URL=https://api.groq.com/openai/v1
export LLM_MODEL=openai/gpt-oss-20b
```
Local option with Ollama: `export LLM_BASE_URL=http://localhost:11434/v1` and `export LLM_MODEL=llama3.2`. On Windows PowerShell, use `$env:NAME="value"`.

## Running

```bash
python main.py ingest                                          # 1. build indexes
python main.py ask "What does error E-204 mean and how do I fix it?"
python main.py compare "Can I send back earbuds after opening them?"   # see each stage
python main.py demo                                            # 6 sample questions
python main.py chat                                            # interactive
python main.py --no-rerank ask "..."                           # ablation: skip re-ranker
```

Global options go **before** the subcommand: `-k 4` sets how many chunks reach the LLM, and `--no-rerank` skips the re-ranker. Ingest options: `--data <folder> --chunk-size 400 --overlap 100`.

### Example output

Real run (`python main.py compare "What does error E-204 mean and how do I fix it?"`):

```
--- BM25 only (keyword) ---
  1.   9.235  troubleshooting_error_codes.md#1  Avoid charging in direct sunlight or inside a parked car. ## Error E-204: Charge...
  2.   4.706  troubleshooting_error_codes.md#2  ## Error E-317: Storage almost full Less than 1 GB of storage remains. Clear the...
  3.   4.300  troubleshooting_error_codes.md#0  # Troubleshooting Guide and Error Codes ## Error E-101: Battery temperature too ...
  4.   3.356  troubleshooting_error_codes.md#3  Check that mobile data or Wi-Fi is working and that the date and time are set au...

--- Dense only (semantic) ---
  1.   0.448  troubleshooting_error_codes.md#0  # Troubleshooting Guide and Error Codes ## Error E-101: Battery temperature too ...
  2.   0.416  troubleshooting_error_codes.md#1  Avoid charging in direct sunlight or inside a parked car. ## Error E-204: Charge...
  3.   0.394  troubleshooting_error_codes.md#2  ## Error E-317: Storage almost full Less than 1 GB of storage remains. Clear the...
  4.   0.345  troubleshooting_error_codes.md#3  Check that mobile data or Wi-Fi is working and that the date and time are set au...

--- Hybrid (RRF fusion) ---
  1.   0.033  troubleshooting_error_codes.md#1  Avoid charging in direct sunlight or inside a parked car. ## Error E-204: Charge...
  2.   0.032  troubleshooting_error_codes.md#0  # Troubleshooting Guide and Error Codes ## Error E-101: Battery temperature too ...
  3.   0.032  troubleshooting_error_codes.md#2  ## Error E-317: Storage almost full Less than 1 GB of storage remains. Clear the...
  4.   0.031  troubleshooting_error_codes.md#3  Check that mobile data or Wi-Fi is working and that the date and time are set au...

--- Hybrid + cross-encoder re-rank ---
  1.   3.967  troubleshooting_error_codes.md#1  Avoid charging in direct sunlight or inside a parked car. ## Error E-204: Charge...
  2.  -0.272  troubleshooting_error_codes.md#0  # Troubleshooting Guide and Error Codes ## Error E-101: Battery temperature too ...
  3.  -0.753  troubleshooting_error_codes.md#2  ## Error E-317: Storage almost full Less than 1 GB of storage remains. Clear the...
  4.  -1.439  troubleshooting_error_codes.md#3  Check that mobile data or Wi-Fi is working and that the date and time are set au...
```

**What this shows:**
- **Dense only ranks the wrong chunk first.** Every error code looks semantically similar to the embedding model, so the E-101 section (0.448) beats the E-204 section (0.416).
- **BM25 finds the exact code**, with a score of 9.235, about twice the next chunk's.
- **RRF fusion** puts the E-204 chunk first, because it ranks well in both lists. The margin is thin (0.033 vs 0.032).
- **The cross-encoder re-ranker** makes the decision clear: E-204 scores **3.967** and the next chunk scores **-0.272**. The LLM therefore gets the right passage first.

## Dependencies

`sentence-transformers` (embeddings and cross-encoder), `rank-bm25`, `numpy`, and `pypdf`. For generation: `transformers` and `torch` (local) and/or `openai` (API client).

## Comparison with Approach 1 (Naive Dense RAG)

| | Naive RAG | Hybrid RAG (this repo) |
|---|---|---|
| Retrieval signals | dense only | BM25 + dense |
| Index | FAISS | BM25 + NumPy embedding matrix |
| Merging | none | Reciprocal Rank Fusion |
| Re-ranking | none | cross-encoder |
| Strength | simple and fast | robust to exact codes *and* paraphrases |
| Cost | lowest latency | extra cross-encoder pass (~10 pairs per query) |
