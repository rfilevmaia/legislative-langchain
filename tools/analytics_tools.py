"""
tools/analytics_tools.py — LangChain tools for analytical queries.
"""

from __future__ import annotations
from typing import Optional, Type
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool

from core.database import (
    query_deputado_votacoes,
    query_votacoes_por_tema,
    query_deputados_por_tema,
)
from core.tool_mixin import QwenToolMixin


class DeputyVotesInput(BaseModel):
    name: Optional[str] = Field(default=None, description="Deputy electoral name — partial match.")
    deputy_id: Optional[int] = Field(default=None, description="Deputy integer ID.")
    topic: Optional[str] = Field(default=None, description="Filter by topic keyword.")
    start_date: Optional[str] = Field(default=None, description="Filter from YYYY-MM-DD.")
    end_date:   Optional[str] = Field(default=None, description="Filter until YYYY-MM-DD.")


class TopicVotingsInput(BaseModel):
    topic: str = Field(description="Topic term to search.")
    limit: int = Field(default=50, description="Maximum number of votings to return.")


class TopicRankingInput(BaseModel):
    topic: str = Field(description="Topic to build the deputy vote-count ranking for.")


class DeputyVotesTool(QwenToolMixin, BaseTool):
    name: str = "query_deputy_votes"
    description: str = (
        "Returns the voting history for a deputy from the database. "
        "Each record includes deputy name, party, UF, voting date, description, "
        "vote cast, approval result, NLP topic, keywords and summary. "
        "Filterable by topic and date range."
    )
    args_schema: Type[BaseModel] = DeputyVotesInput

    def _run(self, name=None, deputy_id=None, topic=None, start_date=None, end_date=None) -> str:
        if not name and not deputy_id:
            return "Please provide at least the deputy name or ID."
        rows = query_deputado_votacoes(
            nome_deputado=name, deputado_id=deputy_id,
            tema_keyword=topic, data_inicio=start_date, data_fim=end_date,
        )
        if not rows:
            return f"No votes found for deputy '{name or deputy_id}'."
        dep  = rows[0]
        head = f"Deputy: {dep['nome_deputado']} ({dep['partido']}/{dep['uf']})\nTotal: {len(rows)}\n"
        lines = []
        for v in rows[:20]:
            status = "APPROVED" if v["aprovacao"] is True else "REJECTED" if v["aprovacao"] is False else "?"
            lines.append(f"  [{v['data_votacao']}] {status} | Vote: {v['voto']} | Topic: {v.get('tema_inferido','N/A')} | {(v['descricao'] or '')[:80]}...")
        if len(rows) > 20:
            lines.append(f"  ... and {len(rows)-20} more.")
        return head + "\n".join(lines)

    async def _arun(self, **_) -> str:
        raise NotImplementedError


class TopicVotingsTool(QwenToolMixin, BaseTool):
    name: str = "query_topic_votings"
    description: str = (
        "Searches the database for votings whose NLP topic, keywords or description "
        "match the given term."
    )
    args_schema: Type[BaseModel] = TopicVotingsInput

    def _run(self, topic: str, limit: int = 50) -> str:
        rows = query_votacoes_por_tema(topic, limit=limit)
        if not rows:
            return f"No votings found for topic '{topic}'."
        lines = [f"Votings related to '{topic}' ({len(rows)} found):\n"]
        for v in rows[:20]:
            status = "APPROVED" if v.get("aprovacao") is True else "REJECTED" if v.get("aprovacao") is False else "?"
            lines.append(f"  [{v.get('data','?')}] {status} | {(v.get('descricao') or '')[:100]}...")
        if len(rows) > 20:
            lines.append(f"  ... and {len(rows)-20} more.")
        return "\n".join(lines)

    async def _arun(self, **_) -> str:
        raise NotImplementedError


class TopicRankingTool(QwenToolMixin, BaseTool):
    name: str = "query_topic_deputy_ranking"
    description: str = (
        "For a given topic, returns how each deputy voted: counts of Yes, No, Abstention."
    )
    args_schema: Type[BaseModel] = TopicRankingInput

    def _run(self, topic: str) -> str:
        rows = query_deputados_por_tema(topic)
        if not rows:
            return f"No deputy positioning data found for topic '{topic}'."
        header = f"Deputy ranking for '{topic}':\n{'NAME':<30} {'PARTY':<10} {'UF':<4} {'YES':>5} {'NO':>5} {'ABS':>5}\n" + "-"*60
        lines  = []
        for r in rows[:25]:
            lines.append(
                f"{str(r.get('nome_eleitoral','')):<30} "
                f"{str(r.get('partido','')):<10} "
                f"{str(r.get('uf','')):<4} "
                f"{r.get('votos_sim',0):>5} "
                f"{r.get('votos_nao',0):>5} "
                f"{r.get('abstencoes',0):>5}"
            )
        return header + "\n" + "\n".join(lines)

    async def _arun(self, **_) -> str:
        raise NotImplementedError


analytics_tools: list[BaseTool] = [
    DeputyVotesTool(),
    TopicVotingsTool(),
    TopicRankingTool(),
]
