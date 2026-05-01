"""
core/executor.py — Shared AgentExecutor factory.

All specialist agents use the same executor configuration so that
timeout, iteration limits, and error handling are consistent across the system.
"""

from __future__ import annotations
from typing import Any
from langchain.agents import AgentExecutor
from langchain.agents import create_react_agent

from langchain.agents.agent import AgentExecutor
from langchain_core.tools import BaseTool
from langchain_core.prompts import PromptTemplate

from core.llm import get_llm


def build_executor(
    tools:      list[BaseTool],
    prompt:     PromptTemplate,
    agent_name: str = "agent",
    max_iterations:     int   = 12,
    max_execution_time: float = 300.0,
    verbose:    bool  = True,
) -> AgentExecutor:
    """
    Creates a ReAct AgentExecutor with standard settings.

    Args:
        tools:               List of BaseTool instances available to this agent.
        prompt:              PromptTemplate built with core.prompts.make_prompt().
        agent_name:          Label used in log output.
        max_iterations:      Hard cap on Thought/Action/Observation cycles.
        max_execution_time:  Timeout in seconds (Ollama can be slow on large models).
        verbose:             Whether to print the ReAct chain to stdout.

    Returns:
        Configured AgentExecutor instance.
    """
    llm   = get_llm()
    agent = create_react_agent(llm, tools, prompt)

    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=verbose,
        handle_parsing_errors=True,   # recover from malformed LLM output
        max_iterations=max_iterations,
        max_execution_time=max_execution_time,
        return_intermediate_steps=True,
        metadata={"agent_name": agent_name},
    )
