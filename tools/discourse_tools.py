"""
tools/discourse_tools.py — LangChain tools wrapping DiscourseAgent.
"""

from __future__ import annotations
from typing import Optional, Type
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool

from agents.discourse_agent import (
    DiscourseAgent,
    relatorio_coerencia_deputado,
    ranking_incoerencia,
    buscar_incoerencias,
)
from core.tool_mixin import QwenToolMixin

_discourse = DiscourseAgent()


class ImportSpeechesInput(BaseModel):
    parquet_path: str = Field(description="Full path to the .parquet file containing speeches.")


class GenerateSummariesInput(BaseModel):
    limit: int = Field(default=200, description="Maximum number of speeches without a summary to process.")


class CompareSpeechesInput(BaseModel):
    limit: int = Field(default=500, description="Maximum number of speech-voting pairs to compare.")


class DeputyCoherenceReportInput(BaseModel):
    deputy_id: int = Field(description="Deputy database ID.")
    min_overlap: float = Field(default=0.05, description="Minimum Jaccard score.")


class IncoherenceRankingInput(BaseModel):
    limit: int = Field(default=20, description="Number of deputies to show.")
    min_comparisons: int = Field(default=5, description="Minimum comparisons to appear.")


class SearchIncoherencesInput(BaseModel):
    deputy_id: Optional[int] = Field(default=None, description="Filter by deputy ID (optional).")
    topic: Optional[str] = Field(default=None, description="Filter by topic keyword (optional).")
    limit: int = Field(default=50, description="Maximum number of records to return.")


class FullDiscourseInput(BaseModel):
    parquet_path: str = Field(description="Path to .parquet file.")


class ImportSpeechesTool(QwenToolMixin, BaseTool):
    name: str = "import_speeches"
    description: str = (
        "Reads a .parquet file and persists all speeches in the discursos table. "
        "Idempotent: rows with the same id_deputado + data are skipped. "
        "Returns the number of newly inserted speeches."
    )
    args_schema: Type[BaseModel] = ImportSpeechesInput

    def _run(self, parquet_path: str) -> str:
        n = _discourse.importar(parquet_path)
        return f"{n} speeches imported from '{parquet_path}'."

    async def _arun(self, **_) -> str:
        raise NotImplementedError


class GenerateSpeechSummariesTool(QwenToolMixin, BaseTool):
    name: str = "generate_speech_summaries"
    description: str = (
        "Generates Portuguese summaries for discursos rows where resumo IS NULL. "
        "Uses transcricao_limpa as input and calls Ollama Qwen. "
        "Returns the number of summaries generated."
    )
    args_schema: Type[BaseModel] = GenerateSummariesInput

    def _run(self, limit: int = 200) -> str:
        n = _discourse.gerar_resumos(limite=limit)
        return f"{n} speech summaries generated."

    async def _arun(self, **_) -> str:
        raise NotImplementedError


class CompareSpeechesVotingsTool(QwenToolMixin, BaseTool):
    name: str = "compare_speeches_votings"
    description: str = (
        "Cross-references speeches with votings sharing topic keywords (Jaccard >= 0.05) "
        "within a 90-day window and computes coherence score. "
        "Returns the number of pairs persisted."
    )
    args_schema: Type[BaseModel] = CompareSpeechesInput

    def _run(self, limit: int = 500) -> str:
        n = _discourse.comparar(limite=limit)
        return f"{n} speech-voting pairs compared and persisted."

    async def _arun(self, **_) -> str:
        raise NotImplementedError


class DeputyCoherenceReportTool(QwenToolMixin, BaseTool):
    name: str = "deputy_coherence_report"
    description: str = (
        "Prints the speech-vote coherence profile of a single deputy by topic."
    )
    args_schema: Type[BaseModel] = DeputyCoherenceReportInput

    def _run(self, deputy_id: int, min_overlap: float = 0.05) -> str:
        relatorio_coerencia_deputado(deputy_id, min_overlap=min_overlap)
        return f"Coherence report for deputy {deputy_id} printed to console."

    async def _arun(self, **_) -> str:
        raise NotImplementedError


class IncoherenceRankingTool(QwenToolMixin, BaseTool):
    name: str = "incoherence_ranking"
    description: str = (
        "Ranks deputies by percentage of speech-vote pairs classified as incoherent."
    )
    args_schema: Type[BaseModel] = IncoherenceRankingInput

    def _run(self, limit: int = 20, min_comparisons: int = 5) -> str:
        ranking_incoerencia(limite=limit, min_comparacoes=min_comparisons)
        return "Incoherence ranking printed to console."

    async def _arun(self, **_) -> str:
        raise NotImplementedError


class SearchIncoherencesTool(QwenToolMixin, BaseTool):
    name: str = "search_incoherences"
    description: str = (
        "Returns a list of speech-voting pairs where the deputy was incoherent. "
        "Filterable by deputy_id and/or topic keyword."
    )
    args_schema: Type[BaseModel] = SearchIncoherencesInput

    def _run(self, deputy_id: Optional[int] = None, topic: Optional[str] = None, limit: int = 50) -> str:
        results = buscar_incoerencias(id_deputado=deputy_id, tema=topic, limite=limit)
        if not results:
            return "No incoherences found with the given filters."
        lines = [f"Found {len(results)} incoherence records:\n"]
        for r in results[:10]:
            lines.append(
                f"• {r['nome_eleitoral']} ({r['partido']}/{r['uf']}) | "
                f"Topic: {r['tema']} | Speech: {r['sentimento']} | Vote: {r['voto']} | "
                f"Score: {r['score_coerencia']:.2f}"
            )
        if len(results) > 10:
            lines.append(f"... and {len(results) - 10} more records.")
        return "\n".join(lines)

    async def _arun(self, **_) -> str:
        raise NotImplementedError


class FullDiscourcePipelineTool(QwenToolMixin, BaseTool):
    name: str = "run_full_discourse_pipeline"
    description: str = (
        "Runs all three discourse stages in sequence: "
        "import_speeches → generate_speech_summaries → compare_speeches_votings → ranking."
    )
    args_schema: Type[BaseModel] = FullDiscourseInput

    def _run(self, parquet_path: str) -> str:
        _discourse.pipeline_completo(parquet_path)
        return "Full discourse pipeline completed successfully."

    async def _arun(self, **_) -> str:
        raise NotImplementedError


discourse_tools: list[BaseTool] = [
    ImportSpeechesTool(),
    GenerateSpeechSummariesTool(),
    CompareSpeechesVotingsTool(),
    DeputyCoherenceReportTool(),
    IncoherenceRankingTool(),
    SearchIncoherencesTool(),
    FullDiscourcePipelineTool(),
]
