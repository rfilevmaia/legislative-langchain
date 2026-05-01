# Congresso NLP — LangChain Multi-Agent System

LangChain refactoring of the Brazilian legislative analysis pipeline.
Four specialist agents, each with an isolated set of tools, coordinated by a single orchestrator.
**Only Ollama is used as the LLM** — fully local, no external API keys required.

---

## Architecture

```
CongressoOrchestrator          (orchestrator.py)
├── DataCollectionAgent        — ingestion: Câmara API → DB → NLP → enrichment
├── DiscourseAnalysisAgent     — speeches: import → summaries → coherence scoring
├── ConsistencyAnalysisAgent   — IFD: stance detection → consistency score → alerts
└── AnalyticsAgent             — read-only queries: deputies, topics, rankings
```

Each specialist agent:
- Has its own **isolated tool set** — agents cannot accidentally call each other's tools
- Shares a single **Ollama LLM instance** cached via `lru_cache` in `core/llm.py`
- Uses a **ReAct** reasoning loop with a domain-specific system prompt
- Can be called **independently** — the orchestrator is optional

---

## Directory Structure

```
langchain_agents/
├── orchestrator.py                       # Entry point — routes and coordinates agents
├── requirements.txt
│
├── core/
│   ├── llm.py                            # Ollama factory — single source of truth
│   ├── prompts.py                        # Shared ReAct prompt template
│   ├── executor.py                       # Shared AgentExecutor factory
│   └── tool_mixin.py                     # QwenToolMixin — fixes Qwen JSON parsing bug
│
├── agents/
│   ├── data_collection_agent.py          # Collector + NLP + Enrichment
│   ├── discourse_analysis_agent.py       # Import + Summaries + Compare
│   ├── consistency_analysis_agent.py     # IFD computation
│   └── analytics_agent.py               # Read-only DB queries
│
└── tools/
    ├── collector_tools.py                # sync_deputies · collect_period · collect_single
    ├── nlp_tools.py                      # process_votings_nlp · process_pending · reprocess
    ├── enrichment_tools.py               # triage · enrich_pending · reports
    ├── discourse_tools.py                # import · summaries · compare · reports
    ├── consistency_tools.py              # create_tables · compute_ifd · ranking · alerts
    └── analytics_tools.py               # query_deputy · query_topic · topic_ranking
```

---

## Requirements

- Python 3.12
- Ollama running locally with the desired model pulled
- PostgreSQL database populated by the original pipeline

```bash
pip install -r requirements.txt
```

### LangChain version — important

The system requires **LangChain 0.3.x**. Version 1.x migrated to LangGraph and removed `AgentExecutor`.

```bash
pip install \
  "langchain==0.3.25" \
  "langchain-core==0.3.59" \
  "langchain-community==0.3.24" \
  "langchain-ollama==0.2.3"
```

Verify the install:
```bash
python -c "from langchain.agents import AgentExecutor, create_react_agent; print('OK')"
```

---

## Configuration

All configuration is done via environment variables. No API keys required.

```bash
export OLLAMA_BASE_URL="http://localhost:11434"   # default
export OLLAMA_MODEL="qwen3.5:9b"                  # match your installed model
export OLLAMA_TIMEOUT="120"                        # seconds
export DATABASE_URL="postgresql://user:pass@localhost/congresso"
```

Check which model you have installed:
```bash
ollama list
```

---

## Quick Start

### Interactive REPL

```bash
cd /path/to/congresso
python orchestrator.py
```

```
>>> Collect votings from 2024-03-01 to 2024-03-31
>>> How did Tabata Amaral vote on education?
>>> Show IFD ranking
>>> :deputy 204534    # full deputy profile
>>> :topic saúde      # topic analysis
>>> Ctrl+C to exit
```

### Pipeline via command line

```bash
# Full pipeline: collect + NLP + enrichment + discourse + IFD
python orchestrator.py 2024-03-01 2024-03-31 /data/speeches.parquet

# Single free-form query
python orchestrator.py "Who voted most in favour of environmental bills?"
```

### Python API

```python
from orchestrator import CongressoOrchestrator

orc = CongressoOrchestrator()

# ── Full pipeline ──────────────────────────────────────────
orc.run_full_pipeline(
    start_date="2024-03-01",
    end_date="2024-03-31",
    parquet_path="/data/speeches.parquet",
)

# ── Individual stages ──────────────────────────────────────
orc.run_ingestion_pipeline("2024-01-01", "2024-01-31", sync_deputies=True)
orc.run_discourse_pipeline("/data/speeches.parquet")
orc.run_consistency_pipeline(limit_per_deputy=20)

# ── Natural language — auto-routed ────────────────────────
orc.run("Collect votings from 2024-Q1 and run NLP")
orc.run("Import speeches from /data/speeches.parquet")
orc.run("Compute IFD for all deputies with limit 15 pairs each")
orc.run("How did Tabata Amaral vote on education?")

# ── Analytical shortcuts ──────────────────────────────────
orc.deputy_analysis(name="Tabata Amaral", topic="educação")
orc.topic_analysis("meio ambiente")
orc.full_deputy_profile(204534)           # voting + coherence + IFD
orc.incoherence_investigation("saúde")   # IFD alerts + keyword overlap + ranking

# ── Direct agent access (bypass routing) ─────────────────
orc.collection.run("Enrich up to 200 pending votings")
orc.discourse.find_incoherences(topic="saúde", limit=20)
orc.consistency.analyse_one(204534)
orc.analytics.ask_topic("reforma tributária")
```

---

## Tool Inventory

### DataCollectionAgent (12 tools)

| Tool | Wraps | Description |
|---|---|---|
| `sync_deputies` | `CollectorAgent.coletar_deputados` | Sync deputy roster from Câmara API |
| `collect_period` | `CollectorAgent.coletar_periodo` | Collect all votings in a date range |
| `collect_single_voting` | `CollectorAgent.coletar_votacao_unica` | Collect one voting by ID |
| `process_votings_nlp` | `NLPAgent.processar_votacoes` | Run NLP on a list of voting IDs |
| `process_pending_nlp` | `NLPAgent.processar_pendentes` | Run NLP on all votings missing enrichment |
| `reprocess_voting_nlp` | `NLPAgent.reprocessar_votacao` | Force-reprocess one voting |
| `triage_no_votes` | `EnrichmentAgent.triar_sem_votos` | Mark votings with no nominal votes |
| `enrich_pending` | `EnrichmentAgent.enriquecer_pendentes` | Run 5-layer cascade classifier |
| `enrich_single_voting` | `EnrichmentAgent.enriquecer_votacao` | Force-enrich one voting |
| `enrichment_status_report` | `EnrichmentAgent.relatorio_status` | Show enrichment status breakdown |
| `topic_distribution_report` | `EnrichmentAgent.relatorio_temas` | Show topic distribution |
| `classification_source_report` | `EnrichmentAgent.relatorio_fontes_tema` | Show which cascade layer classified each topic |

### DiscourseAnalysisAgent (7 tools)

| Tool | Wraps | Description |
|---|---|---|
| `import_speeches` | `DiscourseAgent.importar` | Import speeches from Parquet |
| `generate_speech_summaries` | `DiscourseAgent.gerar_resumos` | Generate summaries via Ollama |
| `compare_speeches_votings` | `DiscourseAgent.comparar` | Cross-reference speeches × votings |
| `deputy_coherence_report` | `relatorio_coerencia_deputado` | Per-topic coherence for one deputy |
| `incoherence_ranking` | `ranking_incoerencia` | Rank deputies by incoherence % |
| `search_incoherences` | `buscar_incoerencias` | Search incoherence records |
| `run_full_discourse_pipeline` | `DiscourseAgent.pipeline_completo` | Run all stages in one call |

### ConsistencyAnalysisAgent (6 tools)

| Tool | Wraps | Description |
|---|---|---|
| `create_ifd_tables` | `ConsistencyAgent.criar_tabelas` | Create ifd_deputados table |
| `compute_ifd_all_deputies` | `ConsistencyAgent.processar_todos` | Compute IFD for all eligible deputies |
| `compute_ifd_one_deputy` | `ConsistencyAgent.processar_deputado` | Compute IFD for one deputy |
| `ifd_ranking` | `ConsistencyAgent.relatorio_ifd` | IFD ranking — lowest first |
| `ifd_alerts_report` | `ConsistencyAgent.relatorio_alertas` | High-confidence contradictions |
| `deputy_ifd_profile` | `ConsistencyAgent.perfil_deputado` | Full IFD profile for one deputy |

### AnalyticsAgent (3 tools — read-only)

| Tool | Wraps | Description |
|---|---|---|
| `query_deputy_votes` | `query_deputado_votacoes` | Deputy voting history with NLP metadata |
| `query_topic_votings` | `query_votacoes_por_tema` | All votings related to a topic |
| `query_topic_deputy_ranking` | `query_deputados_por_tema` | Yes/No/Abstention ranking per deputy per topic |

---

## Pipeline Ordering

The stages must run in this order. Each stage depends on the output of the previous one.

```
DataCollectionAgent
  sync_deputies          (optional)
  collect_period         → populates votacoes + votos + proposicoes
  process_votings_nlp    → populates votacoes_nlp (keywords, summary, topic)
  triage_no_votes        → marks votings with no analytical value
  enrich_pending         → resolves uncategorised topics via 5-layer cascade

DiscourseAnalysisAgent   (requires votacoes_nlp populated)
  import_speeches        → populates discursos
  generate_summaries     → adds resumo to discursos
  compare_speeches       → populates discurso_votacao_comparacoes

ConsistencyAnalysisAgent (requires discursos.category_final + votacoes_nlp.tema_inferido)
  create_ifd_tables
  compute_ifd_all        → populates ifd_deputados

AnalyticsAgent           (read-only — can run after enrich_pending)
  query_deputy_votes
  query_topic_votings
  query_topic_deputy_ranking
```

---


## Deputy Profile

The orchestrator provides a combined analytical profile for any deputy in a single call:

```python
orc.full_deputy_profile(204534)
```

This combines three agents in sequence:
1. **Voting history** (AnalyticsAgent) — all votes with NLP topic and approval result
2. **Speech-vote coherence** (DiscourseAnalysisAgent) — Jaccard overlap and coherence score
3. **IFD profile** (ConsistencyAnalysisAgent) — fidelity score, pair counts and contradiction alerts

> **IFD** (Índice de Fidelidade Discurso) measures how often a deputy votes in line with what they say in their speeches.
> IFD ≥ 0.75 = HIGH · IFD ≥ 0.50 = MEDIUM · IFD < 0.50 = LOW

---
