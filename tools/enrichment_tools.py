"""
tools/enrichment_tools.py — LangChain tools wrapping EnrichmentAgent.
"""

from __future__ import annotations
from typing import Type
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool

from agents.enrichment_agent import EnrichmentAgent
from core.tool_mixin import QwenToolMixin

_enrichment = EnrichmentAgent()


class TriageNoVotesInput(BaseModel):
    pass


class EnrichPendingInput(BaseModel):
    limit: int = Field(
        default=100,
        description="Maximum number of votings to enrich in this run.",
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


class TriageNoVotesTool(QwenToolMixin, BaseTool):
    name: str = "triage_no_votes"
    description: str = (
        "Batch-marks all votacoes_nlp rows as 'sem_votos' where the voting has no "
        "entries in the votos table. Purely local SQL — no HTTP calls. "
        "Run this before enrich_pending to avoid wasting Ollama calls. "
        "Returns the number of rows updated."
    )
    args_schema: Type[BaseModel] = TriageNoVotesInput

    def _run(self) -> str:
        n = _enrichment.triar_sem_votos()
        return f"{n} votings marked as 'sem_votos' (no nominal votes found)."

    async def _arun(self) -> str:
        raise NotImplementedError


class EnrichPendingTool(QwenToolMixin, BaseTool):
    name: str = "enrich_pending"
    description: str = (
        "Processes votings that have nominal votes but are missing a valid topic. "
        "Applies 5-layer cascade: Câmara API temas → BERTopic variants → Ollama law text. "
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


class EnrichSingleVotingTool(QwenToolMixin, BaseTool):
    name: str = "enrich_single_voting"
    description: str = (
        "Forces the complete 5-layer topic cascade to re-run for one voting ID, "
        "ignoring its current status_enriquecimento."
    )
    args_schema: Type[BaseModel] = EnrichSingleInput

    def _run(self, voting_id: str) -> str:
        status = _enrichment.enriquecer_votacao(voting_id)
        return f"Voting {voting_id} processed. Final status: {status}."

    async def _arun(self, **_) -> str:
        raise NotImplementedError


class EnrichmentStatusReportTool(QwenToolMixin, BaseTool):
    name: str = "enrichment_status_report"
    description: str = (
        "Prints a breakdown of votings by status_enriquecimento. "
        "Use to monitor pipeline progress and spot backlogs."
    )
    args_schema: Type[BaseModel] = StatusReportInput

    def _run(self) -> str:
        _enrichment.relatorio_status()
        return "Enrichment status report printed to console."

    async def _arun(self) -> str:
        raise NotImplementedError


class TopicDistributionReportTool(QwenToolMixin, BaseTool):
    name: str = "topic_distribution_report"
    description: str = (
        "Prints the distribution of inferred topics for votings that have nominal votes."
    )
    args_schema: Type[BaseModel] = TopicReportInput

    def _run(self) -> str:
        _enrichment.relatorio_temas()
        return "Topic distribution report printed to console."

    async def _arun(self) -> str:
        raise NotImplementedError


class ClassificationSourceReportTool(QwenToolMixin, BaseTool):
    name: str = "classification_source_report"
    description: str = (
        "Shows which cascade layer was responsible for each topic assignment."
    )
    args_schema: Type[BaseModel] = SourceReportInput

    def _run(self) -> str:
        _enrichment.relatorio_fontes_tema()
        return "Classification source report printed to console."

    async def _arun(self) -> str:
        raise NotImplementedError


enrichment_tools: list[BaseTool] = [
    TriageNoVotesTool(),
    EnrichPendingTool(),
    EnrichSingleVotingTool(),
    EnrichmentStatusReportTool(),
    TopicDistributionReportTool(),
    ClassificationSourceReportTool(),
]
