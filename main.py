"""
Command-line entry point.

  python main.py ingest                         # build BM25 + dense index from ./data
  python main.py ask "What does error E-204 mean?"
  python main.py compare "What does error E-204 mean?"   # BM25 vs dense vs hybrid vs reranked
  python main.py demo                           # sample questions
  python main.py chat                           # interactive loop
  add --no-rerank to skip the cross-encoder
"""
import argparse

from rag.pipeline import HybridRAG

DEMO_QUESTIONS = [
    "What does error E-204 mean and how do I fix it?",
    "How much does the NP-X2-256 cost?",
    "Can I send back earbuds after opening them?",
    "How long is the warranty on a NovaBook laptop?",
    "Is there an interest charge on a 12 month instalment plan?",
    "How long does a refund take for a cash on delivery order?",
]


def _fmt(h):
    score = h.get("rerank_score", h.get("score"))
    return f"{score:7.3f}  {h['source']}#{h['chunk_index']}  {h['text'][:80]}..."


def show(result, verbose=True):
    print("\n" + "=" * 90)
    print(f"Q: {result['question']}")
    if verbose:
        print("\nFinal context passed to the LLM:")
        for i, h in enumerate(result["sources"], 1):
            print(f"  [{i}] {_fmt(h)}")
    print(f"\nA: {result['answer']}")


def compare(rag, question, k):
    stages = rag.retrieve(question, k)
    print("\n" + "=" * 90)
    print(f"Q: {question}")
    labels = {"bm25": "BM25 only (keyword)", "dense": "Dense only (semantic)",
              "hybrid": "Hybrid (RRF fusion)", "final": "Hybrid + cross-encoder re-rank"}
    for key, label in labels.items():
        print(f"\n--- {label} ---")
        for i, h in enumerate(stages[key], 1):
            print(f"  {i}. {_fmt(h)}")


def main():
    p = argparse.ArgumentParser(description="Hybrid RAG: BM25 + dense + RRF + cross-encoder re-ranking")
    p.add_argument("--no-rerank", action="store_true", help="disable cross-encoder re-ranking")
    p.add_argument("-k", type=int, default=4, help="chunks passed to the LLM")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("ingest")
    pi.add_argument("--data", default="data")
    pi.add_argument("--chunk-size", type=int, default=400)
    pi.add_argument("--overlap", type=int, default=100)
    sub.add_parser("ask").add_argument("question")
    sub.add_parser("compare").add_argument("question")
    sub.add_parser("demo")
    sub.add_parser("chat")

    args = p.parse_args()
    rag = HybridRAG(index_dir="index", use_reranker=not args.no_rerank)

    if args.cmd == "ingest":
        s = rag.ingest(args.data, args.chunk_size, args.overlap)
        print(f"Indexed {s['documents']} documents -> {s['chunks']} chunks. "
              f"BM25 index + {s['dim']}-dim embeddings saved to ./index/")
    elif args.cmd == "ask":
        show(rag.ask(args.question, args.k))
    elif args.cmd == "compare":
        compare(rag, args.question, args.k)
    elif args.cmd == "demo":
        for q in DEMO_QUESTIONS:
            show(rag.ask(q, args.k))
    else:
        print("Type a question (or 'exit').")
        while True:
            q = input("\n> ").strip()
            if q.lower() in {"", "exit", "quit"}:
                break
            show(rag.ask(q, args.k))


if __name__ == "__main__":
    main()
