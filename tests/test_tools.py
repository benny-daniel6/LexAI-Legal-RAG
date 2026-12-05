import asyncio

import pytest

from backend.models.tools import CalculatorTool, VectorSearchTool
from tests.conftest import FakeVectorStore


def run(coro):
    return asyncio.run(coro)


# ── Calculator ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "expr, expected",
    [
        ("2 + 2", "4"),
        ("2**10", "1024"),
        ("(10 - 4) * 3", "18"),
    ],
)
def test_calculator_evaluates_arithmetic(expr, expected):
    assert run(CalculatorTool().run(expr)) == expected


def test_calculator_returns_float_result():
    assert float(run(CalculatorTool().run("250 * 45 / 3.14"))) == pytest.approx(3582.8025, rel=1e-6)


def test_calculator_reports_syntax_errors_instead_of_raising():
    out = run(CalculatorTool().run("1 +* 2"))
    assert out.startswith("Error evaluating math expression")


@pytest.mark.parametrize(
    "payload",
    [
        '__import__("os").system("echo pwned")',
        "os.getcwd()",
        "().__class__.__bases__",
    ],
)
def test_calculator_rejects_code_injection(payload):
    out = run(CalculatorTool().run(payload))
    assert out.startswith("Error evaluating math expression")


# ── Vector search tool ────────────────────────────────────────────────────────

def test_vector_search_formats_sources_and_collects_citations(fake_vs):
    tool = VectorSearchTool(fake_vs)
    out = run(tool.run("confidentiality"))

    assert out.startswith("Internal Database Results:")
    assert "[SOURCE: nda.pdf, Page 2]" in out
    assert len(tool.last_citations) == 1
    assert tool.last_citations[0].confidence == pytest.approx(0.85)


def test_vector_search_passes_doc_scope_and_params(fake_vs):
    tool = VectorSearchTool(fake_vs)
    tool.set_doc_id("doc-42")
    tool.set_params(top_k=3, confidence_threshold=0.1)
    run(tool.run("termination clause"))

    assert fake_vs.query_calls[-1] == {"query": "termination clause", "doc_id": "doc-42", "top_k": 3}


def test_vector_search_applies_confidence_threshold(fake_vs):
    tool = VectorSearchTool(fake_vs)
    tool.set_params(top_k=6, confidence_threshold=0.95)  # 0.85 < 0.95
    out = run(tool.run("confidentiality"))
    assert out == "Documents found, but none met the confidence threshold."


def test_vector_search_handles_empty_index():
    out = run(VectorSearchTool(FakeVectorStore()).run("anything"))
    assert out == "No relevant documents found in the database."


def test_vector_search_reports_backend_errors():
    class BrokenStore(FakeVectorStore):
        def query(self, *a, **k):
            raise ConnectionError("chroma down")

    out = run(VectorSearchTool(BrokenStore()).run("anything"))
    assert out.startswith("Error during vector search")
    assert "chroma down" in out
