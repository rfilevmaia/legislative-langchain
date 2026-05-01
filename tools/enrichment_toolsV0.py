"""
tools/enrichment_tools.py — LangChain tools wrapping EnrichmentAgent.

Covers the 5-layer cascading topic classifier:
  Layer 1 — Câmara API temas field  (CAMARA_TO_CATEGORY mapping, no LLM)
  Layer 2 — keywords_api → BERTopic
  Layer 3 — ementaDetalhada → BERTopic
  Layer 4 — ementa curta → BERTopic
  Layer 5 — Ollama reads full law text (_classificar_por_resumo_ollama)

Also covers the status lifecycle:
  None / pendente  → needs processing
  enriquecido      → done
  sem_texto        → no text available — skip
  sem_votos        → no votes — no analytical value — skip
"""

from __future__ import annotations
from typing import Type
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool

from agents.enrichment_agent import EnrichmentAgent

_enrichment = EnrichmentAgent()


# ---------------------------------------------------------------------------
# Input schemas
# ---------------------------------------------------------------------------

class TriageNoVotesInput(BaseModel):
    pass  # no parameters — pure SQL batch update


class EnrichPendingInput(BaseModel):
    limit: int = Field(
        default=100,
        description=(
            "Maximum number of votings to enrich in this run. "
            "Only votings WITH votes and status pendente/uncategorized/outros are selected."
        ),
    )


class EnrichSingleInput(BaseModel):
    voting_id: str = Field(
        description="Voting ID to force-enrich, bypassing its current status."
    )


class StatusReportInput(BaseModel):
    pass


class TopicReportInput(BaseModel):
    pass


class SourceReportInput(BaseModel):
    pass


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

class TriageNoVotesTool(BaseTool):
    """Marks votings that have no nominal votes as sem_votos."""

    name: str = "triage_no_votes"
    description: str = (
        "Batch-marks all votacoes_nlp rows as 'sem_votos' where the voting has no "
        "entries in the votos table. "
        "Purely local SQL — no HTTP calls. Run this before enrich_pending to avoid "
        "wasting Layer 5 Ollama calls on votings with zero analytical value. "
        "Returns the number of rows updated."
    )
    args_schema: Type[BaseModel] = TriageNoVotesInput

    def _run(self) -> str:
        n = _enrichment.triar_sem_votos()
        return f"{n} votings marked as 'sem_votos' (no nominal votes found)."

    async def _arun(self) -> str:
        raise NotImplementedError


class EnrichPendingTool(BaseTool):
    """Runs the 5-layer cascade classifier on pending votings."""

    name: str = "enrich_pending"
    description: str = (
        "Processes votings that have nominal votes but are missing a valid topic "
        "(status is NULL, pendente, 'outros' or 'uncategorized'). "
        "For each voting applies the 5-layer cascade: "
        "Layer 1 Câmara API temas → Layer 2-4 BERTopic variants → Layer 5 Ollama law text. "
        "Stops at the first layer that returns a confident classification. "
        "Updates votacoes_nlp.status_enriquecimento and tema_inferido. "
        "Returns the number of votings successfully enriched."
    )
    args_schema: Type[BaseModel] = EnrichPendingInput

    def _run(self, limit: int = 100) -> str:
        n = _enrichment.enriquecer_pendentes(limite=limit)
        if n == 0:
            return "No pending votings found for enrichment."
        return f"{n} votings enriched with topic classification."

    async def _arun(self, **_) -> str:
        raise NotImplementedError


class EnrichSingleVotingTool(BaseTool):
    """Force-enriches one specific voting through the full cascade."""

    name: str = "enrich_single_voting"
    description: str = (
        "Forces the complete 5-layer topic cascade to re-run for one voting ID, "
        "ignoring its current status_enriquecimento. "
        "Use to correct a misclassified topic or test classification on a known voting."
    )
    args_schema: Type[BaseModel] = EnrichSingleInput

    def _run(self, voting_id: str) -> str:
        status = _enrichment.enriquecer_votacao(voting_id)
        return f"Voting {voting_id} processed. Final status: {status}."

    async def _arun(self, **_) -> str:
        raise NotImplementedError


class EnrichmentStatusReportTool(BaseTool):
    """Prints the distribution of enrichment statuses."""

    name: str = "enrichment_status_report"
    description: str = (
        "Prints a breakdown of votings by status_enriquecimento "
        "(enriquecido / sem_votos / sem_texto / pendente / NULL). "
        "Use to monitor pipeline progress and spot backlogs."
    )
    args_schema: Type[BaseModel] = StatusReportInput

    def _run(self) -> str:
        _enrichment.relatorio_status()
        return "Enrichment status report printed to console."

    async def _arun(self) -> str:
        raise NotImplementedError


class TopicDistributionReportTool(BaseTool):
    """Prints topic distribution across enriched votings."""

    name: str = "topic_distribution_report"
    description: str = (
        "Prints the distribution of inferred topics (tema_inferido) "
        "for votings that have nominal votes, with count and percentage. "
        "Use to audit classification coverage and identify dominant legislative themes."
    )
    args_schema: Type[BaseModel] = TopicReportInput

    def _run(self) -> str:
        _enrichment.relatorio_temas()
        return "Topic distribution report printed to console."

    async def _arun(self) -> str:
        raise NotImplementedError


class ClassificationSourceReportTool(BaseTool):
    """Shows which cascade layer classified each topic."""

    name: str = "classification_source_report"
    description: str = (
        "Shows which cascade layer was responsible for each topic assignment: "
        "Layer 1 Câmara API / Layer 2-4 BERTopic variants / Layer 5 Ollama. "
        "Use to audit classification quality — high Layer 5 usage may indicate "
        "that the BERTopic model needs retraining."
    )
    args_schema: Type[BaseModel] = SourceReportInput

    def _run(self) -> str:
        _enrichment.relatorio_fontes_tema()
        return "Classification source report printed to console."

    async def _arun(self) -> str:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Exported list
# ---------------------------------------------------------------------------

enrichment_tools: list[BaseTool] = [
    TriageNoVotesTool(),
    EnrichPendingTool(),
    EnrichSingleVotingTool(),
    EnrichmentStatusReportTool(),
    TopicDistributionReportTool(),
    ClassificationSourceReportTool(),
]
