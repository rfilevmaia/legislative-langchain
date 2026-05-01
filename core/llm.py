"""
core/llm.py — Ollama LLM factory for all agents.

Single configuration point: all agents import _get_llm() from here.
Model and base URL are read from environment variables with sensible defaults.

Environment variables:
    OLLAMA_BASE_URL  → Ollama server URL  (default: http://localhost:11434)
    OLLAMA_MODEL     → Model name         (default: qwen2.5:14b)
    OLLAMA_TIMEOUT   → Request timeout s  (default: 120)
"""

from __future__ import annotations
import os
from functools import lru_cache

OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL:    str = os.getenv("OLLAMA_MODEL",    "qwen3.5:9b")
OLLAMA_TIMEOUT:  int = int(os.getenv("OLLAMA_TIMEOUT", "120"))


@lru_cache(maxsize=1)
def get_llm():
    """
    Returns a cached ChatOllama instance.

    Using lru_cache ensures the model is loaded only once per process,
    consistent with how nlp_local.py manages its own model lifecycle.
    Temperature=0 for deterministic, reproducible agent decisions.
    """
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        timeout=OLLAMA_TIMEOUT,
        # num_predict mirrors the setting used in nlp_local.py and stance_detector.py
        num_predict=2000,
    )
