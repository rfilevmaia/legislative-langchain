# test_pipeline.py
from orchestrator import CongressoOrchestrator

orc = CongressoOrchestrator(verbose=True)

# ── Stage 1: collect a small NEW period ──────────────────────
print("\n=== Stage 1: Collection ===")
#result = orc.collection.run(
#    "Collect votings from 2024-06-01 to 2024-06-07. "   # adjust to a period NOT yet in DB
#    "Then run NLP on all collected votings."
#)
#print(result)

# ── Stage 2: check what came in ──────────────────────────────
print("\n=== Stage 2: Analytics check ===")
result = orc.analytics.run(
    "Show all votings in the database for the period 2024-06-01 to 2024-06-07. "
    "Use the query_deputy_votes tool with start_date='2024-06-01' and end_date='2024-06-07'."
)
print(result)

# ── Stage 3: enrich only the new ones ────────────────────────
print("\n=== Stage 3: Enrichment ===")
result = orc.collection.run(
    "Triage votings without votes. "
    "Then enrich up to 20 pending votings with the cascade classifier. "
    "Show the topic distribution report when done."
)
print(result)
