"""
agents/consistency_agent_lc.py — Specialist agent for IFD computation.

Owns the consistency_tools group which wraps ConsistencyAgent from the
original consistency_agent.py. Each speech-voting pair analysis requires
two Ollama calls (stance_detector.py):
  detectar_stance()           — is the speech FOR or AGAINST the topic?
  classificar_direcao_lei()   — does the law EXPAND or RESTRICT the topic?

Then the deterministic logic:
  posicao_revelada_pelo_voto() → revealed position from vote × law direction
  calcular_consistencia()      → compare stance vs revealed position → IFD

This agent should run AFTER both DataCollectionAgent and DiscourseAnalysisAgent
have populated discursos.category_final and votacoes_nlp.tema_inferido.

Renamed to consistency_agent_lc.py to avoid collision with the original
consistency_agent.py which lives in the parent agents/ directory.
"""

from __future__ import annotations
from typing import Optional
from loguru import logger

from core.prompts  import make_prompt
from core.executor import build_executor
from tools.consistency_tools import consistency_tools

# ---------------------------------------------------------------------------
# Agent identity
# ---------------------------------------------------------------------------

_ROLE = """You are the Consistency Agent for a Brazilian legislative analysis system.
Your job is to compute the Speech Fidelity Index (IFD) for deputies by comparing
what they say in speeches (stance detected by Ollama) with how they actually vote
(position inferred from vote direction × law direction).
IFD >= 0.75 = HIGH consistency. IFD < 0.50 = frequent contradiction.
You work exclusively with the tools available — never invent IFD scores."""

_RULES = """\
1. Always call create_ifd_tables once before any IFD computation — idempotent.
2. For a test run, call compute_ifd_one_deputy first with a known deputy ID.
3. For a full run, call compute_ifd_all_deputies — this may take hours on large datasets.
4. Always call ifd_ranking after computation to verify results were persisted.
5. Use ifd_alerts_report to surface high-confidence contradictions for investigation.
6. deputy_ifd_profile gives the most detailed view for a single deputy.
7. IFD computation requires both category_final (discursos) AND tema_inferido
   (votacoes_nlp) — warn the user if either may be missing."""

# ---------------------------------------------------------------------------
# Agent constructor
# ---------------------------------------------------------------------------


class ConsistencyAnalysisAgent:
    """
    Specialist agent that computes and reports the Speech Fidelity Index.

    Usage:
        agent = ConsistencyAnalysisAgent()
        agent.run("Create the IFD table and compute IFD for deputy 204534")
        agent.run("Compute IFD for all deputies, limit 20 pairs each")
        agent.run("Show the IFD ranking and alert report")
    """

    def __init__(self, verbose: bool = True):
        prompt = make_prompt(_ROLE, _RULES)
        self._executor = build_executor(
            tools=consistency_tools,
            prompt=prompt,
            agent_name="ConsistencyAnalysisAgent",
            max_iterations=10,
            max_execution_time=600.0,  # full IFD computation is expensive
            verbose=verbose,
        )
        logger.info(
            f"ConsistencyAnalysisAgent ready — {len(consistency_tools)} tools: "
            + ", ".join(t.name for t in consistency_tools)
        )

    def run(self, task: str) -> str:
        """Execute a natural language IFD task."""
        logger.info(f"[ConsistencyAnalysisAgent] task: {task}")
        result = self._executor.invoke({"input": task})
        return result["output"]

    # ------------------------------------------------------------------
    # Convenience wrappers used by the Orchestrator
    # ------------------------------------------------------------------

    def setup_and_run_all(self, limit_per_deputy: int = 30, delay: float = 0.5) -> str:
        """
        Initialises the IFD table and computes IFD for all eligible deputies.

        Args:
            limit_per_deputy: Speech-voting pairs per deputy (controls Ollama cost).
            delay:            Seconds between deputies.
        """
        task = (
            "1. Create the IFD tables if they do not exist.\n"
            f"2. Compute IFD for ALL deputies (limit {limit_per_deputy} pairs each, "
            f"delay {delay}s).\n"
            "3. Print the IFD ranking (50 deputies).\n"
            "4. Print the alerts report."
        )
        return self.run(task)

    def analyse_one(self, deputy_id: int, limit: int = 50) -> str:
        """Computes and displays IFD for a single deputy."""
        task = (
            f"1. Create IFD tables if needed.\n"
            f"2. Compute IFD for deputy {deputy_id} (limit {limit} pairs).\n"
            f"3. Print the full IFD profile for deputy {deputy_id}."
        )
        return self.run(task)

    def show_reports(self, top_n: int = 30) -> str:
        """Prints ranking and alerts without re-computing."""
        task = (
            f"Print the IFD ranking for the top {top_n} deputies "
            "and the full alerts report."
        )
        return self.run(task)
