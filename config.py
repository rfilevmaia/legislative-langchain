"""
config.py — Configurações centralizadas via variáveis de ambiente.
Copie .env.example para .env e preencha com suas credenciais.
"""

import os
from dotenv import load_dotenv

load_dotenv()


# ── API da Câmara dos Deputados ────────────────────────────────────────────────
CAMARA_API_BASE = "https://dadosabertos.camara.leg.br/api/v2"
CAMARA_API_TIMEOUT = 30        # segundos
CAMARA_PAGE_SIZE = 100         # máximo suportado pela API

# -- Banco de dados (PostgreSQL local) -----------------------------------------
# Mesma interface SQLAlchemy do plano AWS — so a URL muda.
# Para migrar para RDS no futuro: troque apenas o valor de DATABASE_URL no .env
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://congresso:congresso@127.0.0.1:5432/congresso_nlp"
)

# ── NLP Local — Keywords (BERTimbau / DeBERTinha) ────────────────────────────
# Modelo primário: BERTimbau Large (melhor qualidade, ~1.3 GB)
# Alternativa leve: "Emanuel/debertinha" (~120 MB, ideal para M1 8 GB)
KEYWORD_MODEL = os.getenv(
    "KEYWORD_MODEL",
    "neuralmind/bert-large-portuguese-cased"   # BERTimbau Large
)
KEYWORD_TOP_N = int(os.getenv("KEYWORD_TOP_N", "8"))
KEYWORD_DEVICE = os.getenv("KEYWORD_DEVICE", "mps")  # mps = Apple Silicon GPU

# ── NLP Local — Resumo (Ollama + Qwen3.5) ────────────────────────────────────
#
# Instalar Ollama (macOS):
#   brew install ollama
#
# Escolha do modelo por RAM disponível:
#
#   iMac M3 16 GB  → qwen3.5:9b   (~6.6 GB, 40-60 tok/s)  ← RECOMENDADO
#   iMac M3 24 GB  → qwen3.5:27b  (~17 GB,  8-12 tok/s)
#
#   ollama pull qwen3.5:9b
#
# Por que Qwen3.5-9B supera Qwen2.5-14B?
#   - Arquitetura mais recente (mar/2026 vs set/2024)
#   - Vence Qwen2.5-14B em GPQA, MMLU-Pro e MMLU-Redux com menos parâmetros
#   - Suporta "thinking mode" (raciocínio encadeado) e visão multimodal
#   - Contexto de 256K tokens (vs 33K do Qwen2.5-14B)
#   - Ocupa 6.6 GB vs ~9 GB do Qwen2.5-14B — cabe com folga em 16 GB
#
# Thinking mode (opcional):
#   Por padrão o modo thinking fica DESATIVADO nos modelos small (0.8B-9B)
#   para manter velocidade. Para ativar, passe extra_options={"think": True}
#   na chamada — veja nlp_local.py.
#
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL", "qwen3.5:9b")   # padrão para M3 16 GB
OLLAMA_TIMEOUT  = int(os.getenv("OLLAMA_TIMEOUT", "120"))
OLLAMA_THINKING = os.getenv("OLLAMA_THINKING", "false").lower() == "true"  # thinking mode

# ── Pipeline ──────────────────────────────────────────────────────────────────
PIPELINE_RETRY_ATTEMPTS = 3
PIPELINE_RETRY_WAIT_SECONDS = 5
