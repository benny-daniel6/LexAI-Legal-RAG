"""ReAct loop, router-output parsing and query cache, driven by a scripted stub LLM."""
import asyncio

import pytest

from backend.models.agent import MAX_ITERATIONS, AgenticRAG, parse_router_output
from tests.conftest import FakeVectorStore, ScriptedSynthesizer


def run(coro):
    return asyncio.run(coro)


# ── Router output parser ──────────────────────────────────────────────────────

def test_parse_plain_json():
    assert parse_router_output('{"tool": "calculator", "input": "2+2"}', "q") == ("calculator", "2+2")


def test_parse_strips_markdown_code_fence():
    raw = '```json\n{"tool": "Web_Scraper", "input": "latest SEBI circular"}\n```'
    assert parse_router_output(raw, "q") == ("web_scraper", "latest SEBI circular")


def test_parse_extracts_json_embedded_in_prose():
    raw = 'Sure! I will use this: {"tool": "calculator", "input": "3*7"} hope that helps'
    assert parse_router_output(raw, "q") == ("calculator", "3*7")


def test_parse_missing_input_defaults_to_question():
    assert parse_router_output('{"tool": "vector_search"}', "what is the notice period?") == (
        "vector_search",
        "what is the notice period?",
    )


def test_parse_garbage_falls_back_to_vector_search():
    assert parse_router_output("I think we should look in the documents", "orig q") == ("vector_search", "orig q")


# ── ReAct loop ────────────────────────────────────────────────────────────────

def test_agent_runs_tool_then_synthesizes_with_observation():
    syn = ScriptedSynthesizer(
        ['{"tool": "calculator", "input": "12 * 12"}', '{"tool": "none", "input": ""}'],
        answer="144",
    )
    agent = AgenticRAG(FakeVectorStore(), syn)

    resp = run(agent.query("What is 12 times 12?"))

    assert resp.answer == "144"
    assert resp.model_backend == "stub"
    assert resp.warning == "Tool iterations: 1"
    # The calculator observation is part of the synthesis context
    question, context = syn.generate_calls[0]
    assert question == "What is 12 times 12?"
    assert "Action: calculator(12 * 12)" in context
    assert "Observation: 144" in context
    # The second routing prompt sees the first observation in its history
    assert "Observation: 144" in syn.raw_prompts[1]


def test_agent_stops_after_max_iterations():
    syn = ScriptedSynthesizer(['{"tool": "calculator", "input": "1+1"}'] * 10)
    agent = AgenticRAG(FakeVectorStore(), syn)

    resp = run(agent.query("keep calculating forever"))

    assert len(syn.raw_prompts) == MAX_ITERATIONS
    assert resp.warning == f"Tool iterations: {MAX_ITERATIONS}"
    assert len(syn.generate_calls) == 1  # exactly one synthesis call


def test_agent_unknown_tool_skips_straight_to_synthesis():
    syn = ScriptedSynthesizer(['{"tool": "send_email", "input": "x"}'])
    agent = AgenticRAG(FakeVectorStore(), syn)

    resp = run(agent.query("do something odd"))

    assert resp.warning == "Tool iterations: 0"
    assert syn.generate_calls[0][1] == ""  # no observations


def test_agent_unparseable_router_output_uses_vector_search_and_returns_citations(fake_vs):
    syn = ScriptedSynthesizer(["not json at all", '{"tool": "none"}'])
    agent = AgenticRAG(fake_vs, syn)

    resp = run(agent.query("What are the confidentiality obligations?", doc_id="abc123"))

    assert fake_vs.query_calls[0]["doc_id"] == "abc123"
    assert [c.source_file for c in resp.citations] == ["nda.pdf"]
    assert resp.total_chunks_searched == 1


def test_agent_degrades_gracefully_when_a_tool_raises():
    class ExplodingTool:
        async def run(self, query):
            raise TimeoutError("upstream timed out")

    syn = ScriptedSynthesizer(['{"tool": "web_scraper", "input": "news"}', '{"tool": "none"}'])
    agent = AgenticRAG(FakeVectorStore(), syn, airgap_mode=False, enable_web_search=True)
    agent.tools["web_scraper"] = ExplodingTool()

    resp = run(agent.query("Any news about the Contract Act?"))

    assert resp.answer == "final answer"
    assert "[TOOL_ERROR] web_scraper failed: upstream timed out" in syn.generate_calls[0][1]


def test_agent_emits_step_events():
    events = []

    async def on_step(evt):
        events.append(evt["type"])

    syn = ScriptedSynthesizer(['{"tool": "calculator", "input": "2+3"}', '{"tool": "none"}'])
    run(AgenticRAG(FakeVectorStore(), syn).query("What is 2 plus 3?", on_step=on_step))

    assert events == ["routing", "tool", "routing", "synthesis"]


# ── Query cache (TTL + LRU) ───────────────────────────────────────────────────

def test_cache_hit_skips_llm():
    syn = ScriptedSynthesizer(['{"tool": "none"}'] * 5)
    agent = AgenticRAG(FakeVectorStore(), syn)

    first = run(agent.query("What is the governing law?"))
    calls_after_first = len(syn.raw_prompts) + len(syn.generate_calls)
    second = run(agent.query("What is the governing law?"))

    assert second is first
    assert len(syn.raw_prompts) + len(syn.generate_calls) == calls_after_first


def test_cache_key_includes_doc_id():
    syn = ScriptedSynthesizer(['{"tool": "none"}'] * 5)
    agent = AgenticRAG(FakeVectorStore(), syn)

    run(agent.query("What is the governing law?", doc_id="doc-a"))
    run(agent.query("What is the governing law?", doc_id="doc-b"))

    assert len(syn.generate_calls) == 2


def test_cache_entries_expire_after_ttl():
    clock = {"now": 0.0}
    syn = ScriptedSynthesizer(['{"tool": "none"}'] * 5)
    agent = AgenticRAG(FakeVectorStore(), syn, cache_ttl=60, cache_timer=lambda: clock["now"])

    run(agent.query("What is the notice period?"))
    clock["now"] = 59.0
    run(agent.query("What is the notice period?"))
    assert len(syn.generate_calls) == 1  # still cached

    clock["now"] = 61.0
    run(agent.query("What is the notice period?"))
    assert len(syn.generate_calls) == 2  # expired -> recomputed


def test_cache_evicts_least_recently_used_entry():
    syn = ScriptedSynthesizer(['{"tool": "none"}'] * 10)
    agent = AgenticRAG(FakeVectorStore(), syn, cache_maxsize=2)

    run(agent.query("question one?"))
    run(agent.query("question two?"))
    run(agent.query("question one?"))    # touch -> "two" is now least recently used
    run(agent.query("question three?"))  # evicts "two"

    keys = list(agent.cache.keys())
    assert "question one?_None" in keys
    assert "question three?_None" in keys
    assert "question two?_None" not in keys


# ── Air-gap enforcement & hybrid isolation ────────────────────────────────────

def test_airgap_mode_excludes_web_scraper_from_tools_and_prompt():
    syn = ScriptedSynthesizer(['{"tool": "web_scraper", "input": "leak"}', '{"tool": "none"}'])
    agent = AgenticRAG(FakeVectorStore(), syn, airgap_mode=True, enable_web_search=True)

    assert "web_scraper" not in agent.tools
    resp = run(agent.query("Search confidential NDA on the web"))
    assert "web_scraper" not in syn.raw_prompts[0]
    assert resp.warning == "Tool iterations: 0"


def test_airgap_mode_rejects_opt_in_web_flag():
    agent = AgenticRAG(FakeVectorStore(), ScriptedSynthesizer([]), airgap_mode=True)
    with pytest.raises(PermissionError):
        run(agent.query("query", allow_web_search=True))


def test_hybrid_cache_key_isolated_from_offline_key():
    syn = ScriptedSynthesizer(['{"tool": "none"}'] * 4)
    agent = AgenticRAG(FakeVectorStore(), syn, airgap_mode=False, enable_web_search=False)
    from backend.models.tools import WebScraperTool
    agent.tools["web_scraper"] = WebScraperTool(airgap_mode=False)

    run(agent.query("Same question?", allow_web_search=False))
    run(agent.query("Same question?", allow_web_search=True))
    assert len(syn.generate_calls) == 2
    assert "Same question?_None" in agent.cache
    assert "Same question?_None_web" in agent.cache
