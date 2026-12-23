# FTSE Annual Report Assistant

Ask questions about HSBC, Shell and AstraZeneca 2024 annual reports and get answers cited to company, year and page. Cross-company comparisons work too.

**Live demo:** https://ftse-annual-report-rag.onrender.com/ (first request after idle can take up to a minute while the free-tier server wakes)

Educational only, not financial advice.

## What it does

- Single-company questions: profit, revenue, CET1, dividends, EPS
- Cross-company comparisons with definitions kept distinct per company
- Every figure cited like (HSBC, 2024, p.386)
- Refuses buy/sell advice, price predictions, and companies or figures not in the ingested reports instead of guessing

Example questions:

- What was HSBC's profit before tax in 2024?
- Compare HSBC, Shell and AstraZeneca revenue in 2024
- Which paid a higher dividend per share in 2024, Shell or AstraZeneca?
- What was AstraZeneca's Reported EPS and Core EPS in 2024?

## Architecture

PDF reports -> page-by-page extraction and chunking (1000 chars, 100 overlap, chunks do not cross pages so citations are unambiguous) -> embeddings (OpenAI text-embedding-3-small, 1536 dimensions) -> Postgres + pgvector (Neon), company/year/page metadata per chunk -> hybrid retrieval: vector search + Postgres full-text keyword search, merged with Reciprocal Rank Fusion, generic query expansion for report terminology (e.g. revenue -> net operating income) -> cross-company questions retrieve separately per company so one company's chunks cannot crowd out another's -> cited answering (gpt-4o-mini, temperature 0) constrained to retrieved chunks only -> FastAPI API + static frontend, deployed on Render.

Corpus: HSBC 2024 (2,711 chunks), Shell 2024 full Annual Report and Form 20-F (2,600 chunks), AstraZeneca 2024 (1,373 chunks).

## Evaluation

Retrieval and answering are measured separately.

- Retrieval: 10/10 expected figures in top 10 chunks across the three companies
- Answering: 10/10 single-company questions exact with citations, including HSBC revenue definition, Shell Adjusted Earnings qualifier, and AstraZeneca Reported vs Core EPS
- Cross-company: HSBC vs Shell revenue and three-way revenue exact with definitions distinguished; Shell vs AstraZeneca dividend comparison correct; HSBC vs BP (not ingested) refused
- Guardrails: buy-advice and price-prediction questions refused before the model is called; disclaimer on every answer

### Debugging story: the stemming bug

Hybrid retrieval passed HSBC evals while the keyword half was silently broken. Postgres english text search stems words when indexing (revenue -> revenu, dividend -> divid), but the query used a raw `::tsquery` cast, which does not stem, so keyword terms never matched indexed lexemes. Vector search carried HSBC and masked it. Shell revenue exposed it: the exact answer chunk existed in the database but ranked outside the top 100. Fixing stemming with `to_tsquery('english', ...)`, stripping company/year tokens from keyword terms (they are SQL filters, not search terms), and widening answer context after finding a correct chunk ranked 9th against a top-8 cutoff took the system to 10/10 across all three companies.

## Guardrails

- Pre-model refusal list for buy/sell and price-prediction questions: deterministic, no token cost
- System prompt: answer only from retrieved chunks, cite every figure, keep currency and qualifiers (Adjusted, Core, Reported, special dividend), refuse if uncovered, disclaimer on every answer
- Temperature 0 to reduce randomness; citations and evals verify correctness, temperature alone does not guarantee it
- Per-IP rate limiting on /ask and an OpenAI spend cap for the public demo
- Markdown answers rendered with marked and sanitised with DOMPurify; model output is treated as untrusted input

## Known limitations

- 2024 reports only; 2020-2023 ingestion is planned for trend questions
- Company detection for cross-company questions uses a known-company list and query cleaning. Scalable paths are a database company registry or LLM query decomposition
- Query expansion is a generic terminology dictionary, not per-company. Reranking with a cross-encoder and multi-query retrieval are the measured next steps if retrieval quality needs to improve
- Table-heavy chunks embed weakly; contextual chunking with section headings would improve first-stage recall
- Dividend wording matters: Shell paid $1.376 during calendar 2024 and declared $1.39 for 2024; the system answers the question asked
- Free-tier hosting sleeps after idle; first request can take a minute

## Local setup

Requirements: Python 3, Docker for local Postgres/pgvector, OpenAI API key.

    cp .env.example .env   # add OPENAI_API_KEY and DATABASE_URL
    docker compose up -d
    pip install -r requirements.txt
    python -m app.ingest --company HSBC --year 2024 --path data/hsbc-2024.pdf
    python -m app.ingest --company Shell --year 2024 --path data/shell-2024.pdf
    python -m app.ingest --company AstraZeneca --year 2024 --path data/astrazeneca-2024.pdf
    uvicorn app.main:app --reload

Open http://127.0.0.1:8000/

Retrieval eval harness: `python -m app.retrieve`
Answer eval harness: `python -m app.answer`

## Sources

- HSBC Annual Report and Accounts 2024
- Shell Annual Report and Accounts and Form 20-F 2024 (original filing, not the Form 20-F/A amendment)
- AstraZeneca Annual Report 2024 (SEC EDGAR full report)

Citations use PDF page numbers.

## Stack

Python, FastAPI, Postgres, pgvector, OpenAI embeddings and chat models, LangChain, Render, Neon.
