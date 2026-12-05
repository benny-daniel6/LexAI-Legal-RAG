from __future__ import annotations

import asyncio
from pathlib import Path

from loguru import logger
import httpx

from backend.config import get_settings
from tenacity import retry, stop_after_attempt, wait_exponential

KNOWLEDGE_SYSTEM_PROMPT = """\
You are LexAI, a helpful and intelligent Knowledge Assistant.

INSTRUCTIONS:
- Answer the user's question accurately and concisely.
- If context or tool output is provided, use it to inform your answer.
- If you use the provided context, briefly mention the source.
- If the answer is not in the context and you do not know it, state that you do not know.
- Use a professional yet accessible tone.
"""

def _build_prompt(question: str, context: str) -> str:
    if context:
        return (
            f"CONTEXT / TOOL OUTPUT:\n{context}\n\n"
            f"USER QUESTION: {question}\n\n"
            f"Provide a thorough answer based on the context:"
        )
    return f"USER QUESTION: {question}\n\nProvide a thorough answer:"


class Synthesizer:
    def __init__(self):
        cfg = get_settings()
        self._backend = cfg.llm_backend
        self._max_tokens = cfg.max_answer_tokens
        self._api_url = getattr(cfg, 'llm_api_url', "http://localhost:8080/v1")
        self._gemini = None

        if self._backend != "local":
            self._init_gemini(cfg)

    def _init_gemini(self, cfg):
        if not cfg.gemini_api_key:
            logger.warning("GEMINI_API_KEY not set")
            return
        try:
            import google.generativeai as genai
            genai.configure(api_key=cfg.gemini_api_key)
            self._gemini = genai.GenerativeModel(cfg.gemini_model)
            logger.info(f"Gemini backend ready: {cfg.gemini_model}")
        except Exception as e:
            logger.error(f"Failed to init Gemini: {e}")

    @property
    def is_ready(self) -> bool:
        return True # Since API is separate, assume ready and let requests fail if it's down

    async def generate(self, question: str, context: str) -> str:
        prompt = _build_prompt(question, context)

        if self._backend == "local":
            return await self._generate_local(prompt)
        elif self._gemini:
            return await asyncio.to_thread(self._generate_gemini, prompt)
        else:
            return "No LLM backend configured properly."

    async def generate_raw(self, prompt: str, json_mode: bool = False) -> str:
        if self._backend == "local":
            return await self._generate_local(prompt, json_mode=json_mode)
        elif self._gemini:
            return await asyncio.to_thread(self._generate_gemini, prompt)
        else:
            return "No LLM backend available."

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def _generate_local(self, prompt: str, json_mode: bool = False) -> str:
        # For routing (json_mode), we only need a tiny JSON — cap at 64 tokens
        # and skip the heavy system prompt to dramatically reduce latency
        if json_mode:
            messages = [{"role": "user", "content": prompt}]
            max_tok = 64
        else:
            messages = [
                {"role": "system", "content": KNOWLEDGE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]
            max_tok = self._max_tokens

        payload = {
            "messages": messages,
            "max_tokens": max_tok,
            "temperature": 0.1,
            "top_p": 0.9,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        try:
            async with httpx.AsyncClient(timeout=300.0) as client:
                res = await client.post(f"{self._api_url}/chat/completions", json=payload)
                res.raise_for_status()
                data = res.json()
                return data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            logger.error(f"Local inference API error: {e}")
            return f"[Inference error: {e}]"

    def _generate_gemini(self, prompt: str) -> str:
        full_prompt = f"{KNOWLEDGE_SYSTEM_PROMPT}\n\n{prompt}"
        try:
            response = self._gemini.generate_content(
                full_prompt,
                generation_config={"max_output_tokens": self._max_tokens, "temperature": 0.1},
            )
            return response.text.strip()
        except Exception as e:
            logger.error(f"Gemini inference error: {e}")
            return f"[Gemini error: {e}]"
