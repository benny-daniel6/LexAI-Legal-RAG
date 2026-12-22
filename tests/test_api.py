"""FastAPI routes exercised with TestClient. The lifespan (which would load the
embedding model and connect to ChromaDB / llama.cpp) is not run; app.state is
populated with fakes instead."""
import json

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.models.agent import RAGResponse
from backend.utils.citation_builder import Citation
from tests.conftest import FakeVectorStore


class FakeEngine:
    def __init__(self):
        self.calls = []

    async def query(self, question, doc_id=None, top_k=6, confidence_threshold=0.45, on_step=None):
        self.calls.append({"question": question, "doc_id": doc_id, "top_k": top_k})
        if on_step:
            await on_step({"type": "routing", "iteration": 1, "message": "routing"})
        return RAGResponse(
            question=question,
            answer="The notice period is 30 days.",
            citations=[
                Citation(
                    chunk_id="c1", source_file="employment.pdf", page_num=3, bbox=[1, 2, 3, 4],
                    text_snippet="Either party may terminate with 30 days notice.", raw_score=0.2,
                    confidence=0.9, confidence_label="HIGH", confidence_color="#10b981",
                )
            ],
            model_backend="stub",
            total_chunks_searched=12,
            warning="Tool iterations: 1",
        )


class FakeSynth:
    _backend = "local"
    is_ready = True


@pytest.fixture
def client():
    vs = FakeVectorStore(
        docs=["Either party may terminate with 30 days notice."],
        metas=[{"chunk_id": "c1", "source_file": "employment.pdf", "page_num": 3}],
        dists=[0.4],
    )
    engine = FakeEngine()
    app.state.vector_store = vs
    app.state.synthesizer = FakeSynth()
    app.state.rag_engine = engine
    c = TestClient(app)  # not used as a context manager -> lifespan not triggered
    c.vs, c.engine = vs, engine
    return c


def test_root_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "app": "LexAI"}


def test_query_health_reports_backend(client):
    r = client.get("/api/query/health")
    assert r.json() == {
        "status": "ok",
        "llm_ready": True,
        "llm_backend": "local",
        "airgap_mode": True,
        "web_search_enabled": False,
    }


def test_query_blocks_web_search_in_airgap_mode(client):
    r = client.post("/api/query/", json={"question": "Search NDA online?", "allow_web_search": True})
    assert r.status_code == 403
    assert "AIRGAP_MODE=true" in r.json()["detail"]


def test_query_returns_answer_and_citations(client):
    r = client.post("/api/query/", json={"question": "What is the notice period?", "doc_id": "d1", "top_k": 4})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "The notice period is 30 days."
    assert body["citations"][0]["page_num"] == 3
    assert body["citations"][0]["confidence_label"] == "HIGH"
    assert client.engine.calls[-1] == {"question": "What is the notice period?", "doc_id": "d1", "top_k": 4}


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "hi"},                                   # too short (min_length=5)
        {"question": "What is the notice period?", "top_k": 0},   # top_k >= 1
        {"question": "What is the notice period?", "confidence_threshold": 1.5},
    ],
)
def test_query_validates_input(client, payload):
    assert client.post("/api/query/", json=payload).status_code == 422


def test_semantic_search_maps_distance_to_confidence(client):
    r = client.post("/api/query/search", json={"query": "termination", "top_k": 3})
    assert r.status_code == 200
    assert r.json() == [
        {
            "text": "Either party may terminate with 30 days notice.",
            "source_file": "employment.pdf",
            "page_num": 3,
            "confidence": 0.8,
        }
    ]
    assert client.vs.query_calls[-1]["top_k"] == 3


def test_stream_emits_steps_then_done(client):
    r = client.post("/api/query/stream", json={"question": "What is the notice period?"})
    assert r.status_code == 200
    events = [json.loads(line[len("data: "):]) for line in r.text.splitlines() if line.startswith("data: ")]
    types_ = [e["type"] for e in events if e["type"] != "heartbeat"]
    assert types_ == ["routing", "done"]
    assert events[-1]["answer"] == "The notice period is 30 days."


def test_list_documents(client):
    r = client.get("/api/documents/")
    assert r.json() == [{"doc_id": "abc123", "filename": "nda.pdf", "chunk_count": 4}]


def test_delete_document(client):
    r = client.delete("/api/documents/abc123")
    assert r.status_code == 200
    assert client.vs.deleted == ["abc123"]


def test_upload_rejects_non_pdf(client):
    r = client.post("/api/documents/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400
    assert "Only PDF" in r.json()["detail"]
