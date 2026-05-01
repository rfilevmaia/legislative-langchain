"""
agents/analytics_agent.py — Specialist agent for read-only analytical queries.

Owns analytics_tools which wrap the three query functions from core/database.py:
  query_deputado_votacoes()   — deputy voting history with NLP metadata
  query_votacoes_por_tema()   — topic-based voting search
  query_deputados_por_tema()  — Sim/Não/Abstenção ranking per deputy per topic

This agent is PURELY read-only — it never triggers any data modification.
The Orchestrator routes all user-facing analysis questions here so ingestion
agents are never accidentally triggered by a simple query.
"""

from __future__ import annotations
from typing import Optional
from loguru import logger

from core.prompts  import make_prompt
from core.executor import build_executor
from tools.analytics_tools import analytics_tools

# ---------------------------------------------------------------------------
# Agent identity
# ---------------------------------------------------------------------------

_ROLE = """You are the Analytics Agent for a Brazilian legislative analysis system.
Your job is to answer questions about deputy votes, legislative topics and political
positioning using only data already in the database.
You are read-only — you never collect, process or modify data.
If the user asks about data that may not exist yet, say so clearly and suggest
running the DataCollectionAgent first."""

_RULES = """\
1. For questions about a specific deputy, use query_deputy_votes — search by name first,
   then by ID if the name query returns nothing.
2. For topic-based searches, use query_topic_votings to list bills,
   and query_topic_deputy_ranking to show political alignment.
3. Combine both topic tools when the user wants a full topic overview.
4. If a query returns no results, suggest that data collection may not have been run
   for the requested period or topic.
5. Never call any tool outside analytics_tools — you are read-only."""

# ---------------------------------------------------------------------------
# Agent constructor
# ---------------------------------------------------------------------------


class AnalyticsAgent:
    """
    Specialist agent for analytical queries against the legislative database.

    Usage:
        agent = AnalyticsAgent()
        agent.run("How did Tabata Amaral vote on education bills?")
        agent.run("Which bills about climate change were voted on in 2024?")
        agent.run("Who voted most in favour of health legislation?")
        agent.ask_deputy("Tabata Amaral", topic="educação")
        agent.ask_topic("meio ambiente")
    """

    def __init__(self, verbose: bool = True):
        prompt = make_prompt(_ROLE, _RULES)
        self._executor = build_executor(
            tools=analytics_tools,
            prompt=prompt,
            agent_name="AnalyticsAgent",
            max_iterations=6,    # pure queries need few iterations
            max_execution_time=60.0,
            verbose=verbose,
        )
        logger.info(
            f"AnalyticsAgent ready — {len(analytics_tools)} tools: "
            + ", ".join(t.name for t in analytics_tools)
        )

    def run(self, query: str) -> str:
        """Answer a natural language analytical question."""
        logger.info(f"[AnalyticsAgent] query: {query}")
        result = self._executor.invoke({"input": query})
        return result["output"]

    # ------------------------------------------------------------------
    # Convenience wrappers used by the Orchestrator
    # ------------------------------------------------------------------

    def ask_deputy(
        self,
        name:       Optional[str] = None,
        deputy_id:  Optional[int] = None,
        topic:      Optional[str] = None,
        start_date: Optional[str] = None,
        end_date:   Optional[str] = None,
    ) -> str:
        """Queries voting history for a deputy with optional filters."""
        ref = f"'{name}'" if name else f"ID {deputy_id}"
        parts = [f"Show the voting history for deputy {ref}"]
        if topic:
            parts.append(f"filtered by topic '{topic}'")
        if start_date and end_date:
            parts.append(f"between {start_date} and {end_date}")
        return self.run(" ".join(parts) + ".")

    def ask_topic(self, topic: str, include_ranking: bool = True) -> str:
        """Returns votings and optional deputy ranking for a topic."""
        task = f"List all votings related to '{topic}'."
        if include_ranking:
            task += f" Also show the deputy Sim/Não ranking for '{topic}'."
        return self.run(task)
