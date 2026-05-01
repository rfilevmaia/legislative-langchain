"""
agents/discourse_analysis_agent.py — Specialist agent for speech analysis.

Owns the discourse_tools group which wraps all three sub-agents of
discourse_agent.py:
  ImportAgent          — Parquet ingestion into discursos table
  ResumoDiscursoAgent  — Qwen summary generation for speeches
  CompareAgent         — speech × voting cross-reference with Jaccard + sentiment

Coherence scoring logic (from discourse_agent.py):
  POS sentiment + Sim vote  → coerente  (+1)
  POS sentiment + Não vote  → incoerente (-1)
  NEG sentiment + Não vote  → coerente  (+1)
  NEG sentiment + Sim vote  → incoerente (-1)
  NEU sentiment             → neutro (0)
  Jaccard overlap < 0.05    → indefinido (skipped)

This agent can run standalone after DataCollectionAgent has populated the
votacoes and votacoes_nlp tables.
"""

from __future__ import annotations
from loguru import logger

from core.prompts  import make_prompt
from core.executor import build_executor
from tools.discourse_tools import discourse_tools

# ---------------------------------------------------------------------------
# Agent identity
# ---------------------------------------------------------------------------

_ROLE = """You are the Discourse Analysis Agent for a Brazilian legislative analysis system.
Your job is to import deputy speeches, generate summaries, and measure coherence
between what deputies say in speeches and how they actually vote.
You work exclusively with the tools available — never invent coherence scores."""

_RULES = """\
1. Always import speeches BEFORE generating summaries — generate_speech_summaries
   requires rows already in the discursos table.
2. Always generate summaries BEFORE comparing — compare_speeches_votings uses
   the summaries as part of the keyword overlap computation.
3. compare_speeches_votings requires that votacoes_nlp is populated —
   warn the user if it may not be (DataCollectionAgent should have run first).
4. For a single deputy analysis, use deputy_coherence_report with their integer ID.
5. For system-wide analysis, use incoherence_ranking first, then search_incoherences
   to drill into specific cases.
6. run_full_discourse_pipeline is a convenience shortcut — prefer individual tools
   when the user wants to control each step."""

# ---------------------------------------------------------------------------
# Agent constructor
# ---------------------------------------------------------------------------


class DiscourseAnalysisAgent:
    """
    Specialist agent for speech import and speech-vote coherence analysis.

    Usage:
        agent = DiscourseAnalysisAgent()
        agent.run("Import speeches from /data/speeches.parquet")
        agent.run("Generate summaries for up to 300 speeches")
        agent.run("Compare speeches with votings, limit 1000 pairs")
        agent.run("Show the incoherence ranking")
        agent.run("Search incoherences for deputy 204534 on topic saúde")
    """

    def __init__(self, verbose: bool = True):
        prompt = make_prompt(_ROLE, _RULES)
        self._executor = build_executor(
            tools=discourse_tools,
            prompt=prompt,
            agent_name="DiscourseAnalysisAgent",
            max_iterations=10,
            max_execution_time=480.0,
            verbose=verbose,
        )
        logger.info(
            f"DiscourseAnalysisAgent ready — {len(discourse_tools)} tools: "
            + ", ".join(t.name for t in discourse_tools)
        )

    def run(self, task: str) -> str:
        """Execute a natural language discourse analysis task."""
        logger.info(f"[DiscourseAnalysisAgent] task: {task}")
        result = self._executor.invoke({"input": task})
        return result["output"]

    # ------------------------------------------------------------------
    # Convenience wrappers used by the Orchestrator
    # ------------------------------------------------------------------

    def import_and_analyse(
        self,
        parquet_path:    str,
        summary_limit:   int = 200,
        compare_limit:   int = 500,
    ) -> str:
        """
        Full discourse pipeline: import → summaries → compare → ranking.

        Args:
            parquet_path:   Path to the .parquet file with speeches.
            summary_limit:  Max speeches to summarise.
            compare_limit:  Max speech-voting pairs to compare.
        """
        task = (
            f"Run the following discourse analysis steps in order:\n"
            f"1. Import speeches from '{parquet_path}'.\n"
            f"2. Generate summaries for up to {summary_limit} speeches without one.\n"
            f"3. Compare speeches with votings, limit {compare_limit} pairs.\n"
            f"4. Show the incoherence ranking (top 20, minimum 3 comparisons)."
        )
        return self.run(task)

    def analyse_deputy(self, deputy_id: int, topic: Optional[str] = None) -> str:
        """Generates the coherence profile for a single deputy."""
        task = f"Show the speech-vote coherence report for deputy {deputy_id}."
        if topic:
            task += f" Focus on the topic '{topic}' and search for incoherences on that topic."
        return self.run(task)

    def find_incoherences(
        self,
        deputy_id: Optional[int] = None,
        topic:     Optional[str] = None,
        limit:     int = 30,
    ) -> str:
        """Searches for speech-vote incoherences with optional filters."""
        parts = [f"Search for speech-vote incoherences (limit {limit})"]
        if deputy_id:
            parts.append(f"for deputy {deputy_id}")
        if topic:
            parts.append(f"on topic '{topic}'")
        return self.run(" ".join(parts) + ".")


# avoid circular import issues if type hints reference Optional
from typing import Optional
