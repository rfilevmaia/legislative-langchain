"""
orchestrator.py — CongressoOrchestrator: multi-agent coordination layer.

Architecture:
  ┌──────────────────────────────────────────────────────────────────┐
  │                     CongressoOrchestrator                        │
  │  (routes tasks, enforces pipeline ordering, aggregates results)  │
  └────────┬──────────────┬────────────────┬───────────────┬─────────┘
           │              │                │               │
  ┌────────▼──────┐ ┌─────▼───────┐ ┌─────▼──────┐ ┌─────▼──────┐
  │  DataCollection│ │  Discourse  │ │ Consistency│ │ Analytics  │
  │     Agent      │ │  Analysis   │ │  Analysis  │ │   Agent    │
  │                │ │   Agent     │ │   Agent    │ │            │
  │ collector_tools│ │discourse_   │ │consistency_│ │analytics_  │
  │ nlp_tools      │ │tools        │ │tools       │ │tools       │
  │ enrichment_    │ │             │ │            │ │            │
  │ tools          │ │             │ │            │ │            │
  └────────────────┘ └─────────────┘ └────────────┘ └────────────┘

Each specialist agent:
  • Has its own LLM instance (same Ollama model, separate chain)
  • Sees ONLY its own set of tools — no cross-agent tool access
  • Runs independently and can be called without the Orchestrator

The Orchestrator:
  • Decides WHICH specialist agent handles each task
  • Enforces the correct pipeline ordering for multi-step workflows
  • Passes outputs between agents (e.g. voting IDs from collection → NLP)
  • Exposes a single run() entry point for natural language commands

Pipeline ordering enforced by the Orchestrator:
  1. DataCollectionAgent   — must run first; populates votacoes + votacoes_nlp
  2. DiscourseAnalysisAgent — requires votacoes_nlp populated; populates discursos
  3. ConsistencyAnalysisAgent — requires discursos.category_final + votacoes_nlp.tema_inferido
  4. AnalyticsAgent        — read-only; can run any time after step 1

Usage:
    from orchestrator import CongressoOrchestrator

    orc = CongressoOrchestrator()

    # Full pipeline
    orc.run_full_pipeline(
        start_date="2024-03-01",
        end_date="2024-03-31",
        parquet_path="/data/speeches.parquet",
    )

    # Natural language — orchestrator routes to correct agent
    orc.run("Collect votings from January 2024 and enrich topics")
    orc.run("Import speeches from /data/speeches.parquet and compare with votings")
    orc.run("Compute IFD for deputy 204534")
    orc.run("How did Tabata Amaral vote on education?")
    orc.run("Show incoherence ranking")

    # Direct agent access (bypass routing)
    orc.collection.run("Collect 2024-01-01 to 2024-01-31")
    orc.discourse.run("Import /data/speeches.parquet")
    orc.consistency.run("Compute IFD for all deputies")
    orc.analytics.run("Which deputies supported health reform?")
"""

from __future__ import annotations
import re
from typing import Optional
from loguru import logger

from agents.data_collection_agent      import DataCollectionAgent
from agents.discourse_analysis_agent   import DiscourseAnalysisAgent
from agents.consistency_analysis_agent import ConsistencyAnalysisAgent
from agents.analytics_agent            import AnalyticsAgent


# ---------------------------------------------------------------------------
# Routing heuristics
# ---------------------------------------------------------------------------
# Simple keyword-based router — keeps the orchestrator lightweight and avoids
# spending an extra Ollama call just to route a task.

_COLLECTION_KEYWORDS = re.compile(
    r"\b(collect|colect|ingest|fetch|sync|deputies|periodo|period|nlp|enrich|cascade|"
    r"bertopic|keyword|summary|summari|topic|tema|enrichment|process_pending|"
    r"processar|coletar|enriquecer)\b",
    re.IGNORECASE,
)

_DISCOURSE_KEYWORDS = re.compile(
    r"\b(speech|discurso|parquet|import|coher|incoher|compare|sentiment|fidelidade|"
    r"ranking.*incoher|incoher.*ranking|resumo.*discurso|speech.*summar)\b",
    re.IGNORECASE,
)

_CONSISTENCY_KEYWORDS = re.compile(
    r"\b(ifd|fidelity|index|stance|detectar|law direction|direcao|alertas?|alerts?|"
    r"contradict|consist|perfil.*ifd|ifd.*profile)\b",
    re.IGNORECASE,
)

_ANALYTICS_KEYWORDS = re.compile(
    r"\b(how did|votou|voted|vote.*history|historico|ranking.*tema|tema.*ranking|"
    r"who voted|quem votou|which bill|qual.*projeto|search|buscar|find|query)\b",
    re.IGNORECASE,
)


def _route(task: str) -> str:
    """
    Returns the name of the specialist agent best suited for the task.
    Precedence: consistency > discourse > collection > analytics (default).
    """
    if _CONSISTENCY_KEYWORDS.search(task):
        return "consistency"
    if _DISCOURSE_KEYWORDS.search(task):
        return "discourse"
    if _COLLECTION_KEYWORDS.search(task):
        return "collection"
    return "analytics"


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class CongressoOrchestrator:
    """
    Central coordinator for the Brazilian legislative analysis multi-agent system.

    Instantiates and holds all four specialist agents. The run() method routes
    natural language tasks to the correct agent. Structured pipeline methods
    call agents in the correct order without LLM routing.
    """

    def __init__(self, verbose: bool = True):
        logger.info("Initialising CongressoOrchestrator...")

        self.collection   = DataCollectionAgent(verbose=verbose)
        self.discourse    = DiscourseAnalysisAgent(verbose=verbose)
        self.consistency  = ConsistencyAnalysisAgent(verbose=verbose)
        self.analytics    = AnalyticsAgent(verbose=verbose)

        self._verbose = verbose
        logger.info("CongressoOrchestrator ready — 4 specialist agents online.")

    # ------------------------------------------------------------------
    # Natural language entry point
    # ------------------------------------------------------------------

    def run(self, task: str) -> str:
        """
        Routes a natural language task to the correct specialist agent.

        The routing is keyword-based (no extra LLM call) using the heuristics
        defined in _route(). For ambiguous tasks, prefer to call a specific
        agent method directly.

        Args:
            task: Free-text instruction or question in Portuguese or English.

        Returns:
            The specialist agent's Final Answer.
        """
        agent_name = _route(task)
        logger.info(f"[Orchestrator] routing '{task[:60]}...' → {agent_name}")

        agent_map = {
            "collection":  self.collection,
            "discourse":   self.discourse,
            "consistency": self.consistency,
            "analytics":   self.analytics,
        }
        return agent_map[agent_name].run(task)

    # ------------------------------------------------------------------
    # Structured pipelines (deterministic ordering, no LLM routing)
    # ------------------------------------------------------------------

    def run_ingestion_pipeline(
        self,
        start_date:      str,
        end_date:        str,
        sync_deputies:   bool = False,
        enrich_cascade:  bool = True,
        enrich_limit:    int  = 100,
    ) -> str:
        """
        Step 1 of the full pipeline — data ingestion only.

        Delegates entirely to DataCollectionAgent.
        Safe to call repeatedly; upserts are idempotent.

        Returns:
            Summary string from DataCollectionAgent.
        """
        logger.info(f"[Orchestrator] ingestion pipeline {start_date} → {end_date}")
        return self.collection.collect_and_enrich(
            start_date=start_date,
            end_date=end_date,
            sync_deputies=sync_deputies,
            enrich_cascade=enrich_cascade,
            enrich_limit=enrich_limit,
        )

    def run_discourse_pipeline(
        self,
        parquet_path:  str,
        summary_limit: int = 200,
        compare_limit: int = 500,
    ) -> str:
        """
        Step 2 of the full pipeline — speech import and coherence analysis.

        Requires that run_ingestion_pipeline has been called first so that
        votacoes_nlp rows exist for the cross-reference query.

        Returns:
            Summary string from DiscourseAnalysisAgent.
        """
        logger.info(f"[Orchestrator] discourse pipeline '{parquet_path}'")
        return self.discourse.import_and_analyse(
            parquet_path=parquet_path,
            summary_limit=summary_limit,
            compare_limit=compare_limit,
        )

    def run_consistency_pipeline(
        self,
        limit_per_deputy: int = 30,
        delay: float = 0.5,
    ) -> str:
        """
        Step 3 of the full pipeline — IFD computation.

        Requires:
          • discursos.category_final populated (DiscourseAnalysisAgent)
          • votacoes_nlp.tema_inferido populated (DataCollectionAgent)

        Returns:
            Summary string from ConsistencyAnalysisAgent.
        """
        logger.info("[Orchestrator] consistency pipeline (IFD computation)")
        return self.consistency.setup_and_run_all(
            limit_per_deputy=limit_per_deputy,
            delay=delay,
        )

    def run_full_pipeline(
        self,
        start_date:       str,
        end_date:         str,
        parquet_path:     str,
        sync_deputies:    bool  = False,
        enrich_limit:     int   = 100,
        summary_limit:    int   = 200,
        compare_limit:    int   = 500,
        ifd_limit:        int   = 30,
    ) -> dict:
        """
        Runs all three pipeline stages in the correct order.

        Stage 1 — Data ingestion   (DataCollectionAgent)
        Stage 2 — Discourse analysis (DiscourseAnalysisAgent)
        Stage 3 — IFD computation  (ConsistencyAnalysisAgent)

        Args:
            start_date:    Voting collection start (YYYY-MM-DD).
            end_date:      Voting collection end   (YYYY-MM-DD).
            parquet_path:  Path to speech Parquet file.
            sync_deputies: Sync deputy roster before collection.
            enrich_limit:  Max cascade enrichments per run.
            summary_limit: Max speech summaries to generate.
            compare_limit: Max speech-voting pairs to compare.
            ifd_limit:     Speech-voting pairs per deputy for IFD.

        Returns:
            Dict with one key per stage and its output string.
        """
        logger.info("=== CongressoOrchestrator: FULL PIPELINE START ===")

        results: dict[str, str] = {}

        logger.info("--- Stage 1: Data Ingestion ---")
        results["ingestion"] = self.run_ingestion_pipeline(
            start_date=start_date,
            end_date=end_date,
            sync_deputies=sync_deputies,
            enrich_cascade=True,
            enrich_limit=enrich_limit,
        )

        logger.info("--- Stage 2: Discourse Analysis ---")
        results["discourse"] = self.run_discourse_pipeline(
            parquet_path=parquet_path,
            summary_limit=summary_limit,
            compare_limit=compare_limit,
        )

        logger.info("--- Stage 3: IFD Computation ---")
        results["consistency"] = self.run_consistency_pipeline(
            limit_per_deputy=ifd_limit,
        )

        logger.info("=== CongressoOrchestrator: FULL PIPELINE COMPLETE ===")
        return results

    # ------------------------------------------------------------------
    # Analytics shortcuts (always routed to AnalyticsAgent)
    # ------------------------------------------------------------------

    def ask(self, question: str) -> str:
        """Routes any analytical question directly to the AnalyticsAgent."""
        return self.analytics.run(question)

    def deputy_analysis(
        self,
        name:       Optional[str] = None,
        deputy_id:  Optional[int] = None,
        topic:      Optional[str] = None,
    ) -> str:
        """Retrieves a deputy's voting history with optional topic filter."""
        return self.analytics.ask_deputy(name=name, deputy_id=deputy_id, topic=topic)

    def topic_analysis(self, topic: str) -> str:
        """Returns all votings and deputy ranking for a legislative topic."""
        return self.analytics.ask_topic(topic, include_ranking=True)

    # ------------------------------------------------------------------
    # Cross-agent analysis shortcuts
    # ------------------------------------------------------------------

    def full_deputy_profile(self, deputy_id: int) -> str:
        """
        Produces a combined analytical profile for a single deputy:
          1. Voting history (AnalyticsAgent)
          2. Speech-vote coherence report (DiscourseAnalysisAgent)
          3. IFD profile (ConsistencyAnalysisAgent)
        """
        logger.info(f"[Orchestrator] full_deputy_profile({deputy_id})")
        results = []

        results.append("=== VOTING HISTORY ===")
        results.append(self.analytics.ask_deputy(deputy_id=deputy_id))

        results.append("\n=== SPEECH-VOTE COHERENCE ===")
        results.append(self.discourse.analyse_deputy(deputy_id))

        results.append("\n=== SPEECH FIDELITY INDEX (IFD) ===")
        results.append(self.consistency.analyse_one(deputy_id))

        return "\n".join(results)

    def incoherence_investigation(
        self,
        topic: Optional[str] = None,
        top_n: int = 20,
    ) -> str:
        """
        Cross-agent incoherence investigation:
          1. IFD ranking + alerts (ConsistencyAnalysisAgent)
          2. Keyword-overlap incoherence search (DiscourseAnalysisAgent)
          3. Deputy positioning on the topic (AnalyticsAgent)
        """
        logger.info(f"[Orchestrator] incoherence_investigation(topic={topic})")
        results = []

        results.append("=== IFD ALERTS (stance-level contradictions) ===")
        results.append(self.consistency.show_reports(top_n=top_n))

        results.append("\n=== KEYWORD-OVERLAP INCOHERENCES ===")
        results.append(self.discourse.find_incoherences(topic=topic))

        if topic:
            results.append(f"\n=== DEPUTY POSITIONING ON '{topic}' ===")
            results.append(self.analytics.ask_topic(topic, include_ranking=True))

        return "\n".join(results)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    orc = CongressoOrchestrator(verbose=True)

    if len(sys.argv) == 1:
        # Interactive REPL
        print("\n🏛️  CongressoOrchestrator — Brazilian Legislative Analysis")
        print("Commands:")
        print("  :collect <start> <end>   — run ingestion pipeline")
        print("  :discourse <parquet>     — run discourse pipeline")
        print("  :ifd                     — run IFD computation")
        print("  :deputy <id>             — full deputy profile")
        print("  :topic <topic>           — topic analysis")
        print("  <any text>               — route to specialist agent")
        print("  Ctrl+C to exit\n")

        while True:
            try:
                raw = input(">>> ").strip()
                if not raw:
                    continue

                if raw.startswith(":collect "):
                    parts = raw.split()
                    print(orc.run_ingestion_pipeline(parts[1], parts[2]))

                elif raw.startswith(":discourse "):
                    path = raw.split(" ", 1)[1]
                    print(orc.run_discourse_pipeline(path))

                elif raw == ":ifd":
                    print(orc.run_consistency_pipeline())

                elif raw.startswith(":deputy "):
                    dep_id = int(raw.split()[1])
                    print(orc.full_deputy_profile(dep_id))

                elif raw.startswith(":topic "):
                    topic = raw.split(" ", 1)[1]
                    print(orc.topic_analysis(topic))

                else:
                    print(orc.run(raw))

                print()

            except KeyboardInterrupt:
                print("\nExiting.")
                break
            except Exception as e:
                print(f"Error: {e}")

    elif len(sys.argv) == 4:
        # Full pipeline: python orchestrator.py 2024-03-01 2024-03-31 /data/speeches.parquet
        result = orc.run_full_pipeline(
            start_date=sys.argv[1],
            end_date=sys.argv[2],
            parquet_path=sys.argv[3],
        )
        for stage, output in result.items():
            print(f"\n[{stage.upper()}]\n{output}")

    elif len(sys.argv) == 2:
        # Free-form query: python orchestrator.py "How did Tabata Amaral vote?"
        print(orc.run(" ".join(sys.argv[1:])))

    else:
        print("Usage:")
        print("  python orchestrator.py                              # interactive REPL")
        print("  python orchestrator.py 2024-03-01 2024-03-31 /f.parquet  # full pipeline")
        print('  python orchestrator.py "How did Tabata vote?"      # single query')
