import json
import re
import time
import uuid
import asyncio
import cachetools
from loguru import logger
from dataclasses import dataclass, field
from typing import List
from backend.utils.citation_builder import Citation

@dataclass
class RAGResponse:
    question: str
    answer: str
    citations: List[Citation]
    model_backend: str
    total_chunks_searched: int
    warning: str = ""

from backend.models.synthesizer import Synthesizer
from backend.models.vector_store import VectorStore
from backend.models.tools import CalculatorTool, WebScraperTool, VectorSearchTool

ROUTER_TOOL_LINES = {
    "calculator": '- calculator: evaluates math expressions. Input should be a math expression (e.g. "250 * 45 / 3.14").',
    "web_scraper": "- web_scraper: searches the web for current events, news, or general info. Input should be a search query.",
    "vector_search": "- vector_search: searches internal legal contracts and uploaded documents. Input should be a search query.",
    "none": "- none: if you have enough information to answer the question, or no tool is needed.",
}

ROUTER_PROMPT_TEMPLATE = """\
You are an intelligent routing assistant. Decide which tool to use to answer the user's question.
Tools available:
{tool_list}

User Query: {query}

Previous Actions and Observations (if any):
{history}

Output ONLY a valid JSON object in the exact following format, without markdown formatting or code blocks:
{{"tool": "tool_name", "input": "input for tool"}}
"""


def build_router_prompt(query: str, history: str, allow_web_search: bool = False) -> str:
    keys = ["calculator", "vector_search", "none"]
    if allow_web_search:
        keys.insert(1, "web_scraper")
    tool_list = "\n".join(ROUTER_TOOL_LINES[k] for k in keys)
    return ROUTER_PROMPT_TEMPLATE.format(tool_list=tool_list, query=query, history=history)


# Backwards-compatible constant for callers referencing ROUTER_PROMPT
ROUTER_PROMPT = ROUTER_PROMPT_TEMPLATE.replace("{tool_list}", "\n".join(ROUTER_TOOL_LINES.values()))

MAX_ITERATIONS = 2


def parse_router_output(route_response: str, question: str, trace_id: str = "") -> tuple[str, str]:
    """Parse the router LLM's JSON tool decision into (tool_name, tool_input).

    Strips markdown code fences, falls back to extracting the first {...} block,
    and if nothing parseable is found defaults to vector_search on the original
    question.
    """
    tool_name = "none"
    tool_input = question

    try:
        # Strip markdown code fences (LLMs often wrap JSON in ```json ... ```)
        clean_response = route_response.strip()
        if clean_response.startswith("```"):
            clean_response = "\n".join(clean_response.split("\n")[1:])
        if clean_response.endswith("```"):
            clean_response = "\n".join(clean_response.split("\n")[:-1])
        clean_response = clean_response.strip()

        parsed = json.loads(clean_response)
        tool_name = parsed.get("tool", "none").lower()
        tool_input = parsed.get("input", question)
    except json.JSONDecodeError:
        # Last resort: try to extract JSON from anywhere in the response
        json_match = re.search(r'\{[^}]+\}', route_response)
        if json_match:
            try:
                parsed = json.loads(json_match.group())
                tool_name = parsed.get("tool", "none").lower()
                tool_input = parsed.get("input", question)
            except json.JSONDecodeError:
                pass
        if tool_name == "none":
            logger.warning(f"[TRACE:{trace_id}] Failed to parse router JSON: {route_response}")
            tool_name = "vector_search"
            tool_input = question

    return tool_name, tool_input


@dataclass
class AgentTrace:
    """Observability trace for a single agent query execution."""
    trace_id: str = ""
    question: str = ""
    steps: list = field(default_factory=list)
    total_latency_ms: float = 0
    cache_hit: bool = False
    final_tool_count: int = 0
    error: str = ""

    def add_step(self, step_type: str, tool: str = "", input_text: str = "", output_text: str = "", latency_ms: float = 0):
        self.steps.append({
            "step": len(self.steps) + 1,
            "type": step_type,
            "tool": tool,
            "input": input_text[:200],
            "output": output_text[:300],
            "latency_ms": round(latency_ms, 1),
        })

    def to_log(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "question": self.question[:100],
            "total_latency_ms": round(self.total_latency_ms, 1),
            "cache_hit": self.cache_hit,
            "tool_iterations": self.final_tool_count,
            "steps": self.steps,
            "error": self.error,
        }


class AgenticRAG:
    def __init__(
        self,
        vector_store: VectorStore,
        synthesizer: Synthesizer,
        cache_maxsize: int = 100,
        cache_ttl: float = 3600,
        cache_timer=time.monotonic,
        airgap_mode: bool = True,
        enable_web_search: bool = False,
    ):
        self._vs = vector_store
        self._syn = synthesizer
        self.airgap_mode = airgap_mode
        self.enable_web_search = enable_web_search and (not airgap_mode)
        self.tools = {
            "calculator": CalculatorTool(),
            "vector_search": VectorSearchTool(self._vs),
        }
        if self.enable_web_search:
            self.tools["web_scraper"] = WebScraperTool(airgap_mode=False)
        # LRU query caching to prevent redundant LLM calls
        self.cache = cachetools.TTLCache(maxsize=cache_maxsize, ttl=cache_ttl, timer=cache_timer)

    async def query(
        self,
        question: str,
        doc_id: str | None = None,
        top_k: int = 6,
        confidence_threshold: float = 0.45,
        on_step=None,
        allow_web_search: bool = False,
    ) -> RAGResponse:
        if allow_web_search and self.airgap_mode:
            raise PermissionError("Web search is hard-disabled in AIRGAP_MODE.")

        effective_web = bool(allow_web_search and not self.airgap_mode and "web_scraper" in self.tools)
        if self.enable_web_search and not allow_web_search and "web_scraper" in self.tools:
            # Server started in hybrid mode (non-airgapped); allow web search by default when registered
            effective_web = True
        active_tools = {
            k: v for k, v in self.tools.items()
            if k != "web_scraper" or effective_web
        }

        trace = AgentTrace(trace_id=uuid.uuid4().hex[:12], question=question)
        query_start = time.perf_counter()

        # Cache isolation: keep base key format for offline queries; suffix hybrid queries
        cache_key = f"{question}_{doc_id}_web" if effective_web else f"{question}_{doc_id}"
        if cache_key in self.cache:
            trace.cache_hit = True
            trace.total_latency_ms = (time.perf_counter() - query_start) * 1000
            logger.info(f"[TRACE:{trace.trace_id}] Cache HIT | {trace.total_latency_ms:.1f}ms")
            return self.cache[cache_key]

        logger.info(f"[TRACE:{trace.trace_id}] Agent routing query (airgap={self.airgap_mode}, web={effective_web}): {question[:80]}")
        
        # Scope vector searches to the user's selected document
        vs_tool = self.tools.get("vector_search")
        if vs_tool and hasattr(vs_tool, "set_doc_id"):
            vs_tool.set_doc_id(doc_id)
            if hasattr(vs_tool, "set_params"):
                vs_tool.set_params(top_k=top_k, confidence_threshold=confidence_threshold)

        context_history = []
        citations = []
        max_iterations = MAX_ITERATIONS
        
        # ReAct Loop: Reason → Act → Observe → Repeat
        for i in range(max_iterations):
            if on_step:
                await on_step({"type": "routing", "iteration": i + 1, "message": f"Reasoning — choosing tool (step {i+1}/{max_iterations})..."})
            step_start = time.perf_counter()
            history_str = "\n".join(context_history) if context_history else "None"
            router_prompt = build_router_prompt(question, history_str, allow_web_search=effective_web)
            route_response = await self._syn.generate_raw(router_prompt, json_mode=True)
            routing_ms = (time.perf_counter() - step_start) * 1000
            
            tool_name, tool_input = parse_router_output(route_response, question, trace.trace_id)

            trace.add_step("routing", tool=tool_name, input_text=tool_input, output_text=route_response, latency_ms=routing_ms)
            logger.info(f"[TRACE:{trace.trace_id}] Iteration {i+1}: routed to '{tool_name}' ({routing_ms:.0f}ms)")
            
            if tool_name == "none" or tool_name not in active_tools:
                break
                
            tool = active_tools[tool_name]
            tool_labels = {"vector_search": "Searching documents", "web_scraper": "Scraping the web", "calculator": "Evaluating expression"}
            if on_step:
                await on_step({"type": "tool", "tool": tool_name, "message": f"{tool_labels.get(tool_name, 'Running tool')} — {tool_input[:60]}..."})
            tool_start = time.perf_counter()
            observation = ""
            tool_failed = False
            try:
                observation = await tool.run(tool_input)
                # If vector search returned citations, collect them
                if tool_name == "vector_search" and hasattr(tool, "last_citations"):
                    citations.extend(tool.last_citations)
            except Exception as e:
                observation = f"[TOOL_ERROR] {tool_name} failed: {e}"
                tool_failed = True
            tool_ms = (time.perf_counter() - tool_start) * 1000
                
            trace.add_step("tool_execution", tool=tool_name, input_text=tool_input, output_text=observation, latency_ms=tool_ms)
            context_history.append(f"Action: {tool_name}({tool_input})\nObservation: {observation}")
            
            # Graceful degradation: on error, the observation (including the error message)
            # is fed back into the ReAct loop so the LLM can see the failure and autonomously
            # decide to try a different tool or synthesize with whatever context it has.
            if tool_failed:
                trace.add_step("degradation", tool=tool_name, output_text=f"Tool failed, re-routing (iteration {i+1}/{max_iterations})")
                logger.warning(f"[TRACE:{trace.trace_id}] Tool '{tool_name}' failed on iteration {i+1}. Agent will re-evaluate.")
                if i == max_iterations - 1:
                    trace.error = f"All {max_iterations} iterations exhausted. Synthesizing with partial context."
                    logger.warning(f"[TRACE:{trace.trace_id}] {trace.error}")
                # Continue the loop — the LLM will see the error in history and re-route

        # Deduplicate accumulated citations by text hash
        import hashlib
        unique_citations = []
        seen = set()
        for c in citations:
            key = hashlib.md5(c.text_snippet.encode('utf-8')).hexdigest()
            if key not in seen:
                seen.add(key)
                unique_citations.append(c)
        citations = unique_citations

        # Synthesis
        if on_step:
            await on_step({"type": "synthesis", "message": "Synthesizing final answer from observations..."})
        synth_start = time.perf_counter()
        final_context = "\n\n".join(context_history)
        answer = await self._syn.generate(question, final_context)
        synth_ms = (time.perf_counter() - synth_start) * 1000
        trace.add_step("synthesis", output_text=answer, latency_ms=synth_ms)

        trace.final_tool_count = len(context_history)
        trace.total_latency_ms = (time.perf_counter() - query_start) * 1000
        
        # Emit structured observability trace
        logger.info(f"[TRACE:{trace.trace_id}] Completed | tools={trace.final_tool_count} | total={trace.total_latency_ms:.0f}ms | trace={json.dumps(trace.to_log())}")
        
        response = RAGResponse(
            question=question,
            answer=answer,
            citations=citations,
            model_backend=self._syn._backend,
            total_chunks_searched=self._vs.total_chunks(),
            warning=f"Tool iterations: {len(context_history)}"
        )
        
        # Save to cache
        self.cache[cache_key] = response
        return response
