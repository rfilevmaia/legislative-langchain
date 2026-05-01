"""
tools/collector_tools.py — LangChain tools wrapping CollectorAgent.
"""

from __future__ import annotations
from typing import Optional, Type
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool

from agents.collector_agent import CollectorAgent
from core.tool_mixin import QwenToolMixin

_collector = CollectorAgent()


# ---------------------------------------------------------------------------
# Input schemas
# ---------------------------------------------------------------------------

class SyncDeputiesInput(BaseModel):
    legislature: Optional[int] = Field(
        default=None,
        description="Legislature number (e.g. 57 = current). None = current legislature.",
    )


class CollectPeriodInput(BaseModel):
    start_date: str = Field(description="Start date in YYYY-MM-DD format.")
    end_date:   str = Field(description="End date in YYYY-MM-DD format.")
    proposition_id: Optional[int] = Field(
        default=None,
        description="Filter by a specific proposition ID (optional).",
    )


class CollectSingleVotingInput(BaseModel):
    voting_id: str = Field(description="Voting ID to collect and persist.")


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

class SyncDeputiesTool(QwenToolMixin, BaseTool):
    name: str = "sync_deputies"
    description: str = (
        "Synchronises the deputies table in the database from the Câmara API. "
        "Calls /deputados with optional legislature filter, then upserts each record. "
        "Returns the number of deputies synchronised. "
        "Run this before any period collection when the deputy roster may have changed."
    )
    args_schema: Type[BaseModel] = SyncDeputiesInput

    def _run(self, legislature: Optional[int] = None) -> str:
        n = _collector.coletar_deputados(legislatura=legislature)
        return f"Synchronised {n} deputies (legislature={legislature or 'current'})."

    async def _arun(self, **_) -> str:
        raise NotImplementedError


class CollectPeriodTool(QwenToolMixin, BaseTool):
    name: str = "collect_period"
    description: str = (
        "Fetches all votings between start_date and end_date from the Câmara API. "
        "Persists votings, votes and propositions in the database. "
        "Returns a comma-separated list of collected voting IDs."
    )
    args_schema: Type[BaseModel] = CollectPeriodInput

    def _run(self, start_date: str, end_date: str, proposition_id: Optional[int] = None) -> str:
        ids = _collector.coletar_periodo(
            data_inicio=start_date,
            data_fim=end_date,
            id_proposicao=proposition_id,
        )
        if not ids:
            return "No votings found for the given period."
        preview = ", ".join(ids[:10]) + ("..." if len(ids) > 10 else "")
        return f"Collected {len(ids)} votings. IDs: {preview}"

    async def _arun(self, **_) -> str:
        raise NotImplementedError


class CollectSingleVotingTool(QwenToolMixin, BaseTool):
    name: str = "collect_single_voting"
    description: str = (
        "Collects and persists one specific voting by its ID. "
        "Useful for targeted reprocessing without re-running an entire period."
    )
    args_schema: Type[BaseModel] = CollectSingleVotingInput

    def _run(self, voting_id: str) -> str:
        collected = _collector.coletar_votacao_unica(voting_id)
        return f"Voting {collected} collected and persisted successfully."

    async def _arun(self, **_) -> str:
        raise NotImplementedError


collector_tools: list[BaseTool] = [
    SyncDeputiesTool(),
    CollectPeriodTool(),
    CollectSingleVotingTool(),
]
