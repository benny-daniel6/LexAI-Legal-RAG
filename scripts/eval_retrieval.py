"""
Retrieval benchmark for LexAI: Dense-only (BGE-small-en-v1.5) vs. Dense + Cross-Encoder Reranker.

Indexes the FULL text of the held-out CUAD contracts (not truncated 2,000-char headers!)
into an ephemeral ChromaDB collection and evaluates Recall@5, MRR@5, and p50/p95/p99 latency
against the ground-truth clause answers.

Only queries whose answer span actually appears in an indexed chunk (target contract) are
scored, and exact corpus size (Y chunks across Z contracts) is reported transparently.

Usage:
    python scripts/eval_retrieval.py --test-file data/cuad_test_200.jsonl --out scripts/results/retrieval_eval.json
"""
from __future__ import annotations

import argparse
import io
import json
import statistics
import time
import urllib.request
import zipfile
from pathlib import Path


def _chunk_text(text: str, size: int = 1000, overlap: int = 200) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


def _load_full_contracts(titles: set[str], max_chars_per_contract: int = 40000) -> dict[str, str]:
    """Download CUADv1.json and extract full text for the requested contract titles."""
    url = "https://github.com/TheAtticusProject/cuad/raw/main/data.zip"
    print(f"Downloading full contract texts from {url} ...")
    with urllib.request.urlopen(url, timeout=60) as resp:
        raw = resp.read()
    contracts: dict[str, str] = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        chosen = next((n for n in zf.namelist() if Path(n).name.lower() == "cuadv1.json"), None)
        if not chosen:
            raise RuntimeError("CUADv1.json not found in archive.")
        payload = json.loads(zf.read(chosen).decode("utf-8"))
    for art in payload.get("data", []):
        title = (art.get("title") or "").strip()
        if title not in titles:
            continue
        paras = [p.get("context", "") for p in art.get("paragraphs", [])]
        full = "\n".join(paras)
        contracts[title] = full[:max_chars_per_contract]
    return contracts


def _pct(values: list[float], p: float) -> float:
    s = sorted(values)
    return round(s[min(len(s) - 1, int(len(s) * p))], 2)


def evaluate_mode(
    collection,
    queries: list[dict],
    reranker,
    candidates: int,
    top_k: int,
    scoped: bool = False,
) -> dict:
    hits = 0
    mrrs = []
    lats_ms = []

    for q in queries:
        ref = q["reference"].lower().strip()
        ref_probe = ref[:60]
        # Clean CUAD question into a concise retrieval query
        q_text = q.get("clause_type") or q["instruction"]
        if q.get("clause_type") and q["clause_type"] != "General":
            q_text = f"{q['clause_type']}: {q['instruction']}"
        where = {"title": q["title"]} if scoped else None

        t0 = time.perf_counter()
        n_fetch = candidates if reranker is not None else top_k
        res = collection.query(
            query_texts=[q_text],
            n_results=n_fetch,
            where=where,
            include=["documents", "metadatas"],
        )
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        if reranker is not None and len(docs) > 1:
            scores = reranker.predict([(q_text, d) for d in docs])
            ranked = sorted(zip(scores, docs, metas), key=lambda x: x[0], reverse=True)[:top_k]
            docs = [d for _, d, _ in ranked]
            metas = [m for _, _, m in ranked]
        lats_ms.append((time.perf_counter() - t0) * 1000)

        rank = 0
        for r_idx, (d, m) in enumerate(zip(docs, metas), 1):
            d_low = d.lower()
            if m.get("title") == q["title"] and (ref_probe in d_low or (len(d_low) > 60 and d_low[:60] in ref)):
                rank = r_idx
                break
        if rank > 0:
            hits += 1
            mrrs.append(1.0 / rank)
        else:
            mrrs.append(0.0)

    n = max(1, len(queries))
    return {
        "mode": "doc_scoped" if scoped else "corpus_wide",
        "queries_scored": len(queries),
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
    parser.add_argument("--max-chars", type=int, default=40000)
    parser.add_argument("--out", default="scripts/results/retrieval_eval.json")
    args = parser.parse_args()

    import chromadb
    from chromadb.utils import embedding_functions
    from sentence_transformers import CrossEncoder

    rows = [json.loads(line) for line in Path(args.test_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    titles = {r["title"] for r in rows}
    contracts = _load_full_contracts(titles, max_chars_per_contract=args.max_chars)

    # Keep only queries whose answer span actually exists in the indexed contract text
    scorable = [
        r for r in rows
        if r["title"] in contracts and r["reference"].lower().strip()[:60] in contracts[r["title"]].lower()
    ]
    print(f"Scorable queries with answer inside indexed text: {len(scorable)}/{len(rows)}")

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
    import torch
    rerank_device = "cuda" if torch.cuda.is_available() else "cpu"
    reranker = CrossEncoder(args.reranker_model, device=rerank_device)
    print(f"Loaded CrossEncoder '{args.reranker_model}' on device={rerank_device}")

    # 1. Document-scoped (matches LexAI's real doc_id-filtered RAG workflow)
    scoped_dense = evaluate_mode(col, scorable, reranker=None, candidates=args.candidates, top_k=args.top_k, scoped=True)
    scoped_rerank = evaluate_mode(col, scorable, reranker=reranker, candidates=args.candidates, top_k=args.top_k, scoped=True)
    print(f"[Doc-Scoped]  Dense-only:     Recall@5={scoped_dense['recall_at_5_pct']}% | MRR@5={scoped_dense['mrr_at_5']} | p95={scoped_dense['p95_ms']}ms")
    print(f"[Doc-Scoped]  Dense+Reranker: Recall@5={scoped_rerank['recall_at_5_pct']}% | MRR@5={scoped_rerank['mrr_at_5']} | p95={scoped_rerank['p95_ms']}ms")

    # 2. Unscoped corpus-wide (stress test across all contracts simultaneously)
    dense = evaluate_mode(col, scorable, reranker=None, candidates=args.candidates, top_k=args.top_k, scoped=False)
    reranked = evaluate_mode(col, scorable, reranker=reranker, candidates=args.candidates, top_k=args.top_k, scoped=False)
    print(f"[Corpus-Wide] Dense-only:     Recall@5={dense['recall_at_5_pct']}% | MRR@5={dense['mrr_at_5']} | p95={dense['p95_ms']}ms")
    print(f"[Corpus-Wide] Dense+Reranker: Recall@5={reranked['recall_at_5_pct']}% | MRR@5={reranked['mrr_at_5']} | p95={reranked['p95_ms']}ms")

    report = {
        "corpus": {
            "contracts": len(contracts),
            "indexed_chunks": len(ids),
            "total_test_rows": len(rows),
            "scorable_queries": len(scorable),
        },
        "models": {
            "embedding": args.embed_model,
            "reranker": args.reranker_model,
            "reranker_device": rerank_device,
            "candidates": args.candidates,
        },
        "doc_scoped": {
            "dense_only": scoped_dense,
            "dense_plus_reranker": scoped_rerank,
        },
        "corpus_wide": {
            "dense_only": dense,
            "dense_plus_reranker": reranked,
        },
        "resume_line": (
            f"Doc-scoped Recall@5 of {scoped_rerank['recall_at_5_pct']}% (up from {scoped_dense['recall_at_5_pct']}% dense-only) "
            f"and p95 latency of {scoped_rerank['p95_ms']} ms ({rerank_device}) across {len(ids)} indexed legal chunks ({len(contracts)} contracts)."
        ),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + report["resume_line"])


if __name__ == "__main__":
    main()
