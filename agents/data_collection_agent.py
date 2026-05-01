"""
agents/data_collection_agent.py — Specialist agent for data ingestion.

Owns three tool groups:
  collector_tools   — Câmara API fetching and DB persistence
  nlp_tools         — BERTimbau keywords + Qwen summary + BERTopic topic
  enrichment_tools  — 5-layer cascade classifier + status lifecycle management

Responsibilities:
  • Collect voting data for date ranges
  • Run the basic NLP pipeline (keywords / summary / topic)
  • Run the deep enrichment cascade (Layer 1–5) to resolve uncategorized votings
  • Report enrichment status and topic distribution

This agent should be invoked FIRST in any pipeline that needs fresh data.
The Orchestrator calls it before handing off to DiscourseAgent or ConsistencyAgent.
"""

from __future__ import annotations
from loguru import logger

from core.prompts  import make_prompt
from core.executor import build_executor
from tools.collector_tools   import collector_tools
from tools.nlp_tools         import nlp_tools
from tools.enrichment_tools  import enrichment_tools

# ---------------------------------------------------------------------------
# Agent identity
# ---------------------------------------------------------------------------

_ROLE = """You are the Data Collection Agent for a Brazilian legislative analysis system.
Your job is to ingest voting data from the Câmara dos Deputados REST API and enrich it
with NLP-derived keywords, summaries and topic classifications.
You work exclusively with the tools available — never fabricate data."""

_RULES = """\
0. ALWAYS output Action Input as a flat JSON object with individual fields. "
    "NEVER nest JSON inside a string. NEVER wrap the JSON in quotes. "
   
1. Always call collect_period before process_votings_nlp — NLP requires persisted votings.
2. After collect_period, pass ALL returned voting IDs to process_votings_nlp in one call.
3. After NLP, call triage_no_votes first, then enrich_pending — this ordering avoids
   wasting Ollama Layer 5 calls on votings with no nominal votes.
4. If asked to sync deputies, call sync_deputies BEFORE collect_period.
5. For monitoring tasks, call enrichment_status_report and topic_distribution_report.
6. Never call enrichment tools before NLP tools — enrichment builds on top of NLP results."""

# ---------------------------------------------------------------------------
# Agent constructor
# ---------------------------------------------------------------------------

_ALL_TOOLS = collector_tools + nlp_tools + enrichment_tools


class DataCollectionAgent:
    """
    Specialist agent that handles the full data ingestion stack.

    Usage:
        agent = DataCollectionAgent()
        agent.run("Collect votings from 2024-03-01 to 2024-03-31 and run NLP")
        agent.run("Enrich pending votings with the cascade classifier, limit 200")
        agent.run("Show enrichment status and topic distribution")
    """

    def __init__(self, verbose: bool = True):
        prompt = make_prompt(_ROLE, _RULES)
        self._executor = build_executor(
            tools=_ALL_TOOLS,
            prompt=prompt,
            agent_name="DataCollectionAgent",
            max_iterations=14,
            max_execution_time=600.0,  # collection + NLP can be slow
            verbose=verbose,
        )
        logger.info(
            f"DataCollectionAgent ready — {len(_ALL_TOOLS)} tools: "
            + ", ".join(t.name for t in _ALL_TOOLS)
        )

    def run(self, task: str) -> str:
        """Execute a natural language ingestion task."""
        logger.info(f"[DataCollectionAgent] task: {task}")
        result = self._executor.invoke({"input": task})
        return result["output"]

    # ------------------------------------------------------------------
    # Convenience wrappers used by the Orchestrator
    # ------------------------------------------------------------------

    def collect_and_enrich(
        self,
        start_date:         str,
        end_date:           str,
        sync_deputies:      bool = False,
        enrich_cascade:     bool = True,
        enrich_limit:       int  = 100,
    ) -> str:
        """
        Full ingestion pipeline: sync deputies (optional) → collect → NLP → enrich.

        Args:
            start_date:      Collection start date (YYYY-MM-DD).
            end_date:        Collection end date (YYYY-MM-DD).
            sync_deputies:   If True, synchronises the deputies table first.
            enrich_cascade:  If True, runs the 5-layer cascade after NLP.
            enrich_limit:    Maximum votings to enrich in the cascade step.
        """
        steps = []
        if sync_deputies:
            steps.append("1. Sync deputies from the Câmara API.")
        steps.append(f"2. Collect all votings between {start_date} and {end_date}.")
        steps.append("3. Run NLP (keywords + summary + topic) on all collected votings.")
        if enrich_cascade:
            steps.append("4. Triage votings without nominal votes (triage_no_votes).")
            steps.append(
                f"5. Enrich up to {enrich_limit} pending votings with the cascade classifier."
            )
            steps.append("6. Print enrichment status and topic distribution reports.")

        task = "Execute the following data ingestion steps in order:\n" + "\n".join(steps)
        return self.run(task)

    def enrich_backlog(self, limit: int = 200) -> str:
        """Enriches the backlog of uncategorised votings without re-collecting."""
        task = (
            f"Triage votings without nominal votes, then enrich up to {limit} "
            "pending or uncategorized votings. Show the topic distribution when done."
        )
        return self.run(task)
