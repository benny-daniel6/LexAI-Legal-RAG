"""Shared fixtures for the offline unit-test suite.

These tests never load model weights, never touch the network and never need a
running ChromaDB or llama.cpp server. Heavy optional dependencies are replaced
with lightweight stubs *before* any backend module is imported.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _install_chromadb_stub() -> None:
    """backend.models.vector_store imports chromadb at module level. Tests use a
    fake vector store, so a stub module is enough to make the import succeed
    without pulling in chromadb + sentence-transformers."""
    chromadb = types.ModuleType("chromadb")
    utils = types.ModuleType("chromadb.utils")
    embedding_functions = types.ModuleType("chromadb.utils.embedding_functions")

    def _unavailable(*_args, **_kwargs):
        raise RuntimeError("chromadb is stubbed out in the unit tests")

    chromadb.HttpClient = _unavailable
    embedding_functions.SentenceTransformerEmbeddingFunction = _unavailable
    utils.embedding_functions = embedding_functions
    chromadb.utils = utils

    sys.modules["chromadb"] = chromadb
    sys.modules["chromadb.utils"] = utils
    sys.modules["chromadb.utils.embedding_functions"] = embedding_functions


_install_chromadb_stub()


# ── Test doubles ──────────────────────────────────────────────────────────────

class FakeVectorStore:
    """In-memory stand-in for backend.models.vector_store.VectorStore."""

    def __init__(self, docs=None, metas=None, dists=None):
        self.docs = docs or []
        self.metas = metas or []
        self.dists = dists or []
        self.query_calls: list[dict] = []
        self.deleted: list[str] = []
        self.documents = [{"doc_id": "abc123", "filename": "nda.pdf", "chunk_count": 4}]

    def query(self, query_text, doc_id=None, top_k=6):
        self.query_calls.append({"query": query_text, "doc_id": doc_id, "top_k": top_k})
        # Return copies so callers mutating metadata don't affect later calls
        return list(self.docs), [dict(m) for m in self.metas], list(self.dists)

    def total_chunks(self) -> int:
        return len(self.docs)

    def list_documents(self):
        return self.documents

    def delete_document(self, doc_id):
        self.deleted.append(doc_id)


class ScriptedSynthesizer:
    """Stub LLM: returns pre-scripted router decisions, records every call."""

    _backend = "stub"
    is_ready = True

    def __init__(self, router_outputs, answer="final answer"):
        self.router_outputs = list(router_outputs)
        self.answer = answer
        self.raw_prompts: list[str] = []
        self.generate_calls: list[tuple[str, str]] = []

    async def generate_raw(self, prompt, json_mode=False):
        self.raw_prompts.append(prompt)
        if self.router_outputs:
            return self.router_outputs.pop(0)
        return '{"tool": "none", "input": ""}'

    async def generate(self, question, context):
        self.generate_calls.append((question, context))
        return self.answer


@pytest.fixture
def fake_vs():
    return FakeVectorStore(
        docs=["The receiving party shall keep all information confidential."],
        metas=[{"chunk_id": "c1", "source_file": "nda.pdf", "page_num": 2, "bbox": [0, 0, 1, 1]}],
        dists=[0.3],
    )
