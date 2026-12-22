from __future__ import annotations

import chromadb
from chromadb.utils import embedding_functions
from loguru import logger

from backend.config import get_settings
from backend.utils.pdf_processor import DocumentInfo, TextChunk


class VectorStore:
    COLLECTION_NAME = "legal_docs"

    def __init__(self):
        cfg = get_settings()
        self._cfg = cfg
        self._client = chromadb.HttpClient(host=cfg.chroma_host, port=cfg.chroma_port)
        self._ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=cfg.embedding_model
        )
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )
        self._reranker = None
        if cfg.enable_reranker:
            self._init_reranker(cfg.reranker_model, local_only=cfg.airgap_mode)
        logger.info(
            f"VectorStore ready -- {self._collection.count()} chunks indexed "
            f"(reranker={'on' if self._reranker else 'off'})"
        )

    def _init_reranker(self, model_name: str, local_only: bool = True):
        try:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(model_name, local_files_only=local_only)
            logger.info(f"Loaded cross-encoder reranker: {model_name}")
        except Exception as e:
            logger.warning(f"Cross-encoder reranker '{model_name}' unavailable ({e}); falling back to dense-only.")
            self._reranker = None

    def add_document(self, doc_info: DocumentInfo) -> int:
        """Index all chunks from a DocumentInfo. Returns number of chunks added."""
        if not doc_info.chunks:
            return 0

        self.delete_document(doc_info.doc_id)

        ids, documents, metadatas = [], [], []
        for chunk in doc_info.chunks:
            ids.append(chunk.chunk_id)
            documents.append(chunk.text)
            metadatas.append({
                "doc_id":      chunk.doc_id,
                "chunk_id":    chunk.chunk_id,
                "source_file": doc_info.filename,
                "page_num":    chunk.page_num,
                "bbox_x0":     chunk.bbox[0] if chunk.bbox else 0,
                "bbox_y0":     chunk.bbox[1] if chunk.bbox else 0,
                "bbox_x1":     chunk.bbox[2] if chunk.bbox else 0,
                "bbox_y1":     chunk.bbox[3] if chunk.bbox else 0,
            })

        batch_size = 100
        for i in range(0, len(ids), batch_size):
            self._collection.add(
                ids=ids[i : i + batch_size],
                documents=documents[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],
            )

        logger.info(f"Indexed {len(ids)} chunks for doc_id={doc_info.doc_id}")
        return len(ids)

    def query(
        self,
        query_text: str,
        doc_id: str | None = None,
        top_k: int = 6,
        use_reranker: bool | None = None,
    ) -> tuple[list[str], list[dict], list[float]]:
        """Returns (documents, metadatas, distances), optionally reranked via cross-encoder."""
        rerank = (self._reranker is not None) if use_reranker is None else (use_reranker and self._reranker is not None)
        n_fetch = max(top_k, self._cfg.retrieval_candidates) if rerank else top_k
        where = {"doc_id": doc_id} if doc_id else None
        results = self._collection.query(
            query_texts=[query_text],
            n_results=min(n_fetch, self._collection.count() or 1),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        docs = results["documents"][0] if results["documents"] else []
        metas = results["metadatas"][0] if results["metadatas"] else []
        dists = results["distances"][0] if results["distances"] else []

        for m in metas:
            m["bbox"] = [
                m.pop("bbox_x0", 0),
                m.pop("bbox_y0", 0),
                m.pop("bbox_x1", 0),
                m.pop("bbox_y1", 0),
            ]

        if rerank and len(docs) > 1:
            import math
            pairs = [(query_text, d) for d in docs]
            scores = self._reranker.predict(pairs)
            ranked = sorted(zip(scores, docs, metas, dists), key=lambda x: x[0], reverse=True)[:top_k]
            docs = [d for _, d, _, _ in ranked]
            metas = [m for _, _, m, _ in ranked]
            # Map raw logit to pseudo cosine distance in [0, 2] so downstream confidence logic works seamlessly
            dists = [round(2.0 * (1.0 - (1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(s))))))), 4) for s, _, _, _ in ranked]

        return docs, metas, dists

    def delete_document(self, doc_id: str):
        try:
            self._collection.delete(where={"doc_id": doc_id})
            logger.info(f"Deleted vectors for doc_id={doc_id}")
        except Exception:
            pass

    def list_documents(self) -> list[dict]:
        """Deduplicated list of indexed documents with chunk counts."""
        all_metas = self._collection.get(include=["metadatas"])["metadatas"]
        doc_map: dict[str, dict] = {}
        for m in all_metas:
            did = m.get("doc_id", "")
            if did not in doc_map:
                doc_map[did] = {
                    "doc_id": did,
                    "filename": m.get("source_file", ""),
                    "chunk_count": 0,
                }
            doc_map[did]["chunk_count"] += 1
        return list(doc_map.values())

    def total_chunks(self) -> int:
        return self._collection.count()
