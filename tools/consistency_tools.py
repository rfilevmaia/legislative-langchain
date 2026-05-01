"""
tools/consistency_tools.py — LangChain tools wrapping ConsistencyAgent.
"""

from __future__ import annotations
from typing import Type
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool

from agents.consistency_agent import ConsistencyAgent
from core.tool_mixin import QwenToolMixin

_consistency = ConsistencyAgent()


class CreateTablesInput(BaseModel):
    pass


class ProcessAllDeputiesInput(BaseModel):
    limit_per_deputy: int = Field(default=30, description="Max speech-voting pairs per deputy.")
    delay: float = Field(default=0.5, description="Seconds to wait between deputies.")


class ProcessOneDeputyInput(BaseModel):
    deputy_id: int = Field(description="Database ID of the deputy to compute IFD for.")
    limit: int = Field(default=50, description="Maximum speech-voting pairs to analyse.")


class IFDRankingInput(BaseModel):
    limit: int = Field(default=50, description="Number of deputies to show (lowest IFD first).")


class AlertsReportInput(BaseModel):
    min_alerts: int = Field(default=1, description="Minimum number of alerts to appear.")


class DeputyProfileInput(BaseModel):
    deputy_id: int = Field(description="Deputy ID for the full IFD profile printout.")


class CreateIFDTablesTool(QwenToolMixin, BaseTool):
    name: str = "create_ifd_tables"
    description: str = (
        "Creates the 'ifd_deputados' table if it does not exist. Run once before any IFD computation."
    )
    args_schema: Type[BaseModel] = CreateTablesInput

    def _run(self) -> str:
        _consistency.criar_tabelas()
        return "Table 'ifd_deputados' is ready."

    async def _arun(self) -> str:
        raise NotImplementedError


class ProcessAllDeputiesIFDTool(QwenToolMixin, BaseTool):
    name: str = "compute_ifd_all_deputies"
    description: str = (
        "Computes the Speech Fidelity Index (IFD) for every eligible deputy. "
        "Results are upserted in ifd_deputados. "
        "Returns the count of deputies successfully processed."
    )
    args_schema: Type[BaseModel] = ProcessAllDeputiesInput

    def _run(self, limit_per_deputy: int = 30, delay: float = 0.5) -> str:
        n = _consistency.processar_todos(limite_por_deputado=limit_per_deputy, delay=delay)
        return f"IFD computed for {n} deputies and stored in ifd_deputados."

    async def _arun(self, **_) -> str:
        raise NotImplementedError


class ProcessOneDeputyIFDTool(QwenToolMixin, BaseTool):
    name: str = "compute_ifd_one_deputy"
    description: str = (
        "Computes and persists the IFD for one deputy. "
        "Returns IFD score, consistent pairs, total pairs and contradiction alerts."
    )
    args_schema: Type[BaseModel] = ProcessOneDeputyInput

    def _run(self, deputy_id: int, limit: int = 50) -> str:
        result = _consistency.processar_deputado(deputy_id, limite=limit)
        total = result.get("total_validos", 0)
        if total == 0:
            return f"Deputy {deputy_id} has no valid speech-voting pairs."
        ifd      = result.get("ifd", 0.0)
        cons     = result.get("consistentes", 0)
        n_alerts = len(result.get("alertas", []))
        level    = "HIGH" if ifd >= 0.75 else "MEDIUM" if ifd >= 0.50 else "LOW"
        return f"Deputy {deputy_id} IFD: {ifd:.1%} ({level}). Pairs: {cons}/{total}. Alerts: {n_alerts}."

    async def _arun(self, **_) -> str:
        raise NotImplementedError


class IFDRankingTool(QwenToolMixin, BaseTool):
    name: str = "ifd_ranking"
    description: str = "Prints the IFD leaderboard from lowest to highest."
    args_schema: Type[BaseModel] = IFDRankingInput

    def _run(self, limit: int = 50) -> str:
        _consistency.relatorio_ifd(limit=limit)
        return f"IFD ranking (top {limit}) printed to console."

    async def _arun(self, **_) -> str:
        raise NotImplementedError


class AlertsReportTool(QwenToolMixin, BaseTool):
    name: str = "ifd_alerts_report"
    description: str = "Prints detailed contradiction alerts from ifd_deputados."
    args_schema: Type[BaseModel] = AlertsReportInput

    def _run(self, min_alerts: int = 1) -> str:
        _consistency.relatorio_alertas(min_alertas=min_alerts)
        return "IFD alerts report printed to console."

    async def _arun(self, **_) -> str:
        raise NotImplementedError


class DeputyIFDProfileTool(QwenToolMixin, BaseTool):
    name: str = "deputy_ifd_profile"
    description: str = "Prints the complete IFD profile for one deputy."
    args_schema: Type[BaseModel] = DeputyProfileInput

    def _run(self, deputy_id: int) -> str:
        _consistency.perfil_deputado(deputy_id)
        return f"IFD profile for deputy {deputy_id} printed to console."

    async def _arun(self, **_) -> str:
        raise NotImplementedError


consistency_tools: list[BaseTool] = [
    CreateIFDTablesTool(),
    ProcessAllDeputiesIFDTool(),
    ProcessOneDeputyIFDTool(),
    IFDRankingTool(),
    AlertsReportTool(),
    DeputyIFDProfileTool(),
]
