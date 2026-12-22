import asyncio
from typing import Any
from loguru import logger
import numexpr

from backend.models.vector_store import VectorStore

class CalculatorTool:
    name = "calculator"
    description = "Useful for answering math questions. Input should be a mathematical expression."

    async def run(self, query: str) -> str:
        try:
            # Safely evaluate math expression
            result = numexpr.evaluate(query)
            return str(result.item() if hasattr(result, "item") else result)
        except Exception as e:
            logger.error(f"Calculator error: {e}")
            return f"Error evaluating math expression: {e}"

from tenacity import retry, stop_after_attempt, wait_exponential

class WebScraperTool:
    name = "web_scraper"
    description = "Useful for answering questions about current events, news, or real-time information not in the database. Input should be a search query."

    def __init__(self, airgap_mode: bool = False):
        self._airgap_mode = airgap_mode

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def run(self, query: str) -> str:
        if self._airgap_mode:
            raise RuntimeError("WebScraperTool is hard-disabled in AIRGAP_MODE.")
        try:
            from duckduckgo_search import AsyncDDGS
            async with AsyncDDGS() as ddgs:
                results = await ddgs.text(query, max_results=3)
            
            if not results:
                return "No search results found."
            
            formatted = "\n\n".join([f"Title: {r['title']}\nSnippet: {r['body']}" for r in results])
            return f"Web Search Results:\n{formatted}"
        except Exception as e:
            logger.error(f"Web Scraper error: {e}")
            return f"Error during web search: {e}"

from backend.utils.citation_builder import build_citations

class VectorSearchTool:
    name = "vector_search"
    description = "Useful for answering questions based on internal knowledge, legal documents, or uploaded contracts. Input should be a search query."

    def __init__(self, vector_store: VectorStore):
        self.vs = vector_store
        self._active_doc_id: str | None = None
        self._top_k = 6
        self._confidence_threshold = 0.45
        self.last_citations = []

    def set_doc_id(self, doc_id: str | None):
        """Set the active document context for scoped searches."""
        self._active_doc_id = doc_id
        
    def set_params(self, top_k: int, confidence_threshold: float):
        self._top_k = top_k
        self._confidence_threshold = confidence_threshold

    async def run(self, query: str) -> str:
        try:
            docs, metas, dists = await asyncio.to_thread(
                self.vs.query, query, doc_id=self._active_doc_id, top_k=self._top_k
            )
            
            if not docs:
                return "No relevant documents found in the database."
                
            self.last_citations = build_citations(docs, metas, dists, self._confidence_threshold)
            
            if not self.last_citations:
                return "Documents found, but none met the confidence threshold."
            
            formatted = "\n\n".join([f"[SOURCE: {c.source_file}, Page {c.page_num}]\n{c.text_snippet}" for c in self.last_citations])
            return f"Internal Database Results:\n{formatted}"
        except Exception as e:
            logger.error(f"Vector Search error: {e}")
            return f"Error during vector search: {e}"
