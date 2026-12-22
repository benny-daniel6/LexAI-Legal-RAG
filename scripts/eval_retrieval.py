"""
Retrieval benchmark for LexAI: Dense-only (BGE-small-en-v1.5) vs. Dense + Cross-Encoder Reranker.

Indexes a reproducible subset of contracts (Z contracts -> Y indexed chunks) into an
ephemeral ChromaDB collection (in-memory/local path, no Docker needed!) and measures:
  - Recall@5, MRR@5
  - p50 / p95 / p99 retrieval latency (ms)
  - Exact corpus size: Y chunks across Z contracts

Usage:
    python scripts/eval_retrieval.py --test-file data/cuad_test_200.jsonl --out scripts/results/retrieval_eval.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path


def _chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


def _pct(values: list[float], p: float) -> float:
    s = sorted(values)
    return round(s[min(len(s) - 1, int(len(s) * p))], 2)


def evaluate_mode(collection, queries: list[dict], reranker, candidates: int, top_k: int) -> dict:
    hits = 0
    mrrs = []
    lats_ms = []

    for q in queries:
        ref = q["reference"].lower().strip()
        ref_probe = ref[:80]
        t0 = time.perf_counter()
        n_fetch = candidates if reranker is not None else top_k
        res = collection.query(query_texts=[q["instruction"]], n_results=n_fetch, include=["documents", "metadatas"])
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        if reranker is not None and len(docs) > 1:
            scores = reranker.predict([(q["instruction"], d) for d in docs])
            ranked = sorted(zip(scores, docs, metas), key=lambda x: x[0], reverse=True)[:top_k]
            docs = [d for _, d, _ in ranked]
            metas = [m for _, _, m in ranked]
        lats_ms.append((time.perf_counter() - t0) * 1000)

        # Hit if a retrieved chunk comes from the target contract AND contains the answer span probe
        rank = 0
        for r_idx, (d, m) in enumerate(zip(docs, metas), 1):
            if m.get("title") == q["title"] and (ref_probe in d.lower() or d.lower()[:80] in ref):
                rank = r_idx
                break
        if rank > 0:
            hits += 1
            mrrs.append(1.0 / rank)
        else:
            mrrs.append(0.0)

    n = max(1, len(queries))
    return {
        "recall_at_5_pct": round(hits / n * 100.0, 2),
        "mrr_at_5": round(statistics.mean(mrrs), 4),
        "p50_ms": _pct(lats_ms, 0.50),
        "p95_ms": _pct(lats_ms, 0.95),
        "p99_ms": _pct(lats_ms, 0.99),
        "mean_ms": round(statistics.mean(lats_ms), 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-file", default="data/cuad_test_200.jsonl")
    parser.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--reranker-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--candidates", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out", default="scripts/results/retrieval_eval.json")
    args = parser.parse_args()

    import chromadb
    from chromadb.utils import embedding_functions
    from sentence_transformers import CrossEncoder

    rows = [json.loads(line) for line in Path(args.test_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    contracts: dict[str, str] = {}
    for r in rows:
        t = r["title"]
        if t not in contracts or len(r["context"]) > len(contracts[t]):
            contracts[t] = r["context"]

    client = chromadb.Client()
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=args.embed_model)
    col = client.get_or_create_collection("cuad_eval", embedding_function=ef, metadata={"hnsw:space": "cosine"})

    ids, docs, metas = [], [], []
    for title, text in contracts.items():
        for i, chunk in enumerate(_chunk_text(text)):
            ids.append(f"{title}::{i}")
            docs.append(chunk)
            metas.append({"title": title, "chunk_idx": i})

    for i in range(0, len(ids), 100):
        col.add(ids=ids[i : i + 100], documents=docs[i : i + 100], metadatas=metas[i : i + 100])

    print(f"Indexed {len(ids)} legal chunks across {len(contracts)} contracts.")
    dense = evaluate_mode(col, rows, reranker=None, candidates=args.candidates, top_k=args.top_k)
    print(f"Dense-only:     Recall@5={dense['recall_at_5_pct']}% | MRR@5={dense['mrr_at_5']} | p95={dense['p95_ms']}ms")

    reranker = CrossEncoder(args.reranker_model)
    reranked = evaluate_mode(col, rows, reranker=reranker, candidates=args.candidates, top_k=args.top_k)
    print(f"Dense+Reranker: Recall@5={reranked['recall_at_5_pct']}% | MRR@5={reranked['mrr_at_5']} | p95={reranked['p95_ms']}ms")

    report = {
        "corpus": {"contracts": len(contracts), "indexed_chunks": len(ids), "queries": len(rows)},
        "models": {"embedding": args.embed_model, "reranker": args.reranker_model, "candidates": args.candidates},
        "dense_only": dense,
        "dense_plus_reranker": reranked,
        "resume_line": (
            f"Recall@5 of {reranked['recall_at_5_pct']}% (up from {dense['recall_at_5_pct']}% dense-only) "
            f"and p95 latency of {reranked['p95_ms']} ms across {len(ids)} indexed legal chunks ({len(contracts)} contracts)."
        ),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + report["resume_line"])


if __name__ == "__main__":
    main()
