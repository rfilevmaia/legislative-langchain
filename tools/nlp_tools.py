"""
tools/nlp_tools.py — LangChain tools wrapping NLPAgent.
"""

from __future__ import annotations
from typing import List, Type
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool

from agents.nlp_agent import NLPAgent
from core.tool_mixin import QwenToolMixin

_nlp = NLPAgent()


class ProcessVotingListInput(BaseModel):
    voting_ids: List[str] = Field(
        description="List of voting IDs to enrich with NLP (keywords, summary, topic)."
    )


class ProcessPendingInput(BaseModel):
    limit: int = Field(
        default=500,
        description="Maximum number of votings without NLP to process.",
    )


class ReprocessVotingInput(BaseModel):
    voting_id: str = Field(
        description="Voting ID to force-reprocess even if NLP data already exists."
    )


class ProcessVotingListTool(QwenToolMixin, BaseTool):
    name: str = "process_votings_nlp"
    description: str = (
        "Runs BERTimbau keyword extraction + Qwen summary + BERTopic topic inference "
        "for each voting ID in the list. "
        "Call this immediately after collect_period with the returned voting IDs. "
        "Returns how many votings were successfully processed."
    )
    args_schema: Type[BaseModel] = ProcessVotingListInput

    def _run(self, voting_ids: List[str]) -> str:
        n = _nlp.processar_votacoes(voting_ids)
        return f"NLP complete: {n}/{len(voting_ids)} votings processed successfully."

    async def _arun(self, **_) -> str:
        raise NotImplementedError


class ProcessPendingNLPTool(QwenToolMixin, BaseTool):
    name: str = "process_pending_nlp"
    description: str = (
        "Queries the database for votings that have no entry in votacoes_nlp "
        "and runs the full NLP pipeline on them. "
        "Returns the number of votings enriched."
    )
    args_schema: Type[BaseModel] = ProcessPendingInput

    def _run(self, limit: int = 500) -> str:
        n = _nlp.processar_pendentes(limite=limit)
        if n == 0:
            return "No pending votings found — NLP is up to date."
        return f"Processed {n} pending votings with NLP."

    async def _arun(self, **_) -> str:
        raise NotImplementedError


class ReprocessVotingNLPTool(QwenToolMixin, BaseTool):
    name: str = "reprocess_voting_nlp"
    description: str = (
        "Forces the full NLP pipeline to re-run for one voting ID, "
        "overwriting any existing keywords / summary / topic in votacoes_nlp."
    )
    args_schema: Type[BaseModel] = ReprocessVotingInput

    def _run(self, voting_id: str) -> str:
        ok = _nlp.reprocessar_votacao(voting_id)
        if ok:
            return f"Voting {voting_id} reprocessed successfully."
        return f"Failed to reprocess voting {voting_id}. Check the logs."

    async def _arun(self, **_) -> str:
        raise NotImplementedError


nlp_tools: list[BaseTool] = [
    ProcessVotingListTool(),
    ProcessPendingNLPTool(),
    ReprocessVotingNLPTool(),
]
