# NYC DOB Construction Compliance Chatbot — Code Guide

This guide walks you through the entire codebase, explaining what each layer does, how the pieces connect, and the design decisions behind them. By the end you should be able to trace a user question from HTTP request to final response and know where to look when something breaks.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Directory Layout](#2-directory-layout)
3. [Setup and Configuration](#3-setup-and-configuration)
4. [Domain Models](#4-domain-models)
5. [Data Access Tools](#5-data-access-tools)
   - [Socrata Client](#51-socrata-client)
   - [Geocode](#52-geocode)
   - [Permits](#53-permits)
   - [Complaints](#54-complaints)
   - [Violations](#55-violations)
   - [After-Hours Variances](#56-after-hours-variances)
   - [Regulations](#57-regulations)
   - [Tool Wrappers](#58-tool-wrappers-for-langgraph)
6. [RAG Pipeline](#6-rag-pipeline)
   - [Document Loaders](#61-document-loaders)
   - [Chunking and Ingestion](#62-chunking-and-ingestion)
   - [Vector Store](#63-vector-store-chromadb)
7. [LangGraph Orchestration](#7-langgraph-orchestration)
   - [State](#71-state)
   - [Nodes](#72-nodes)
   - [Routing](#73-routing)
   - [Graph Assembly](#74-graph-assembly)
8. [API and CLI](#8-api-and-cli)
9. [Testing](#9-testing)
10. [Request Lifecycle — End to End](#10-request-lifecycle--end-to-end)
11. [Key Design Decisions](#11-key-design-decisions)
12. [Gotchas and Quirks](#12-gotchas-and-quirks)

---

## 1. Project Overview

This is a **citizen-facing chatbot** that answers questions about NYC construction activity: permits, complaints, violations, after-hours work, sidewalk sheds, and construction regulations. It combines:

- **Live data** from NYC Open Data (Socrata) APIs — queried on every request, not cached or synced.
- **Regulation search** over a ChromaDB vector store containing NYC construction codes, DOB guidance pages, and buildings bulletins.
- **Claude LLMs** for classification (Haiku) and reasoning (Sonnet), orchestrated as a LangGraph state machine with tool-calling.

The system is async end-to-end, from the FastAPI endpoint down to every HTTP call.

---

## 2. Directory Layout

```
construction-chatbot/
├── pyproject.toml                         # Dependencies, build config, pytest config
├── .env.example                           # Required environment variables template
├── scripts/
│   ├── cli.py                             # Interactive terminal REPL
│   └── ingest_rag.py                      # Builds the vector store from regulation sources
├── src/dob_chatbot/
│   ├── config.py                          # Pydantic Settings — all env vars in one place
│   ├── models.py                          # Domain models (Permit, Complaint, Violation, etc.)
│   ├── tools/
│   │   ├── __init__.py                    # LangChain @tool wrappers + ALL_TOOLS export
│   │   ├── socrata.py                     # Generic async SoQL client with retry
│   │   ├── geocode.py                     # Address → BIN/BBL via NYC GeoSearch
│   │   ├── permits.py                     # Permit lookup (BIS + DOB NOW)
│   │   ├── complaints.py                  # DOB complaints lookup
│   │   ├── violations.py                  # DOB + ECB violations lookup
│   │   ├── ahv.py                         # After-hours variance permits
│   │   └── regulations.py                 # Vector search over regulation corpus
│   ├── rag/
│   │   ├── loaders.py                     # HTML + PDF fetchers with source registry
│   │   ├── ingest.py                      # Load → chunk → embed → store pipeline
│   │   └── store.py                       # ChromaDB wrapper (RegulationStore)
│   ├── graph/
│   │   ├── state.py                       # AgentState TypedDict
│   │   ├── nodes.py                       # scope_gate, refuse, agent, synthesize
│   │   ├── routing.py                     # Conditional edge functions
│   │   └── build.py                       # Wires the graph and compiles it
│   ├── api/
│   │   ├── main.py                        # FastAPI app with /chat and /health
│   │   └── schemas.py                     # ChatRequest, ChatResponse, HealthResponse
│   └── prompts/
│       ├── scope_gate.txt                 # Classifier prompt
│       ├── agent_system.txt               # Agent system prompt with rules
│       └── synthesizer.txt                # Post-processing prompt (reference only)
├── tests/
│   ├── conftest.py                        # Marker registration, live test skip logic
│   ├── golden_queries.yaml                # 7 acceptance-test queries
│   ├── test_socrata.py                    # Socrata client unit + live tests
│   ├── test_geocode.py                    # Geocode unit + live tests
│   ├── test_permits.py                    # Permits unit + live tests
│   ├── test_complaints.py                 # Complaints unit + live tests
│   ├── test_violations.py                 # Violations unit + live tests
│   ├── test_ahv.py                        # AHV unit + live tests
│   ├── test_scope_gate.py                 # Scope gate live tests (needs Anthropic key)
│   └── test_graph_smoke.py                # Full graph smoke tests (needs all keys)
└── resources/
    └── vector-db-sources.md               # Links to all 15 vector DB sources
```

The project uses a **src layout** — application code lives under `src/dob_chatbot/` and is installed as a package via hatchling. This matters: you run `uv sync` (or `pip install -e .`) and imports resolve as `from dob_chatbot.tools.permits import get_permits`.

---

## 3. Setup and Configuration

### Environment Variables

All configuration is centralized in `src/dob_chatbot/config.py` through a Pydantic `Settings` class. It reads from a `.env` file or the environment.

```python
# config.py:6-53
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", ...)

    anthropic_api_key: str = ""     # Required — powers the LLM
    openai_api_key: str = ""        # Optional — for embeddings; falls back to local
    socrata_app_token: str = ""     # Optional — raises rate limits on NYC Open Data

    agent_model: str = "claude-sonnet-4-5"   # Main reasoning model
    gate_model: str = "claude-haiku-4-5"      # Cheap scope classifier
    embedding_model: str = "text-embedding-3-small"

    chroma_dir: str = "./.chroma"
    max_turns: int = 10             # Safety cap on agent↔tool loops
    socrata_max_concurrent: int = 5 # httpx connection pool limit
```

The seven Socrata dataset IDs are also stored here as defaults, verified against the live API during development. You should not need to change them unless NYC retires a dataset.

### Getting Started

```bash
cp .env.example .env
# Fill in ANTHROPIC_API_KEY (required)
# Optionally fill in OPENAI_API_KEY and SOCRATA_APP_TOKEN

uv sync                          # Install dependencies
uv run python scripts/ingest_rag.py  # Build the vector store (one-time)
uv run python scripts/cli.py         # Interactive chatbot
# or
uv run uvicorn dob_chatbot.api.main:app --reload  # HTTP API
```

---

## 4. Domain Models

`src/dob_chatbot/models.py` defines every data structure that flows through the system. All models are **Pydantic v2 BaseModel** with optional fields (most DOB data has gaps).

### The Models

| Model | Purpose | Key Fields |
|---|---|---|
| `Address` | Geocoding result | `bin`, `bbl`, `normalized`, lat/lon |
| `Permit` | Construction permit from BIS or DOB NOW | `permit_status`, `issuance_date`, `expiration_date`, `source` (enum) |
| `Complaint` | Citizen complaint | `complaint_number`, `complaint_category`, `status` |
| `Violation` | DOB-issued violation | `violation_number`, `violation_type`, `issue_date` |
| `ECBViolation` | Environmental Control Board violation | `penalty_imposed`, `balance_due`, `severity` |
| `AHVPermit` | After-hours variance permit | `variance_start` (datetime), `variance_end` (datetime) |
| `RegulationExcerpt` | RAG search result | `content`, `source_url`, `relevance_score` |
| `Citation` | Source reference in a response | `kind` (permit\|complaint\|...), `identifier`, `source_url` |

### Computed Properties

Two models have logic beyond data storage:

**`Permit.is_active`** (`models.py:67-74`) — A permit is active only if `permit_status` is `"ISSUED"` *and* the `expiration_date` has not passed. The tools layer uses this for filtering.

**`AHVPermit.covers_datetime(dt)`** (`models.py:155-161`) — Checks whether a specific datetime falls inside the variance window *and* the permit status is `"AHV PERMIT ISSUED"`. This is how the agent determines if after-hours work is authorized at a given time.

---

## 5. Data Access Tools

Every tool follows the same pattern: create a `SocrataClient`, query a dataset ID with SoQL, normalize the raw rows into Pydantic models. The normalization step is where all the dataset-specific quirks live.

### 5.1 Socrata Client

**File:** `src/dob_chatbot/tools/socrata.py`

This is the generic async HTTP client for NYC Open Data's SoQL API. Every tool that queries live data goes through this.

```
SocrataClient.query(dataset_id, where=..., select=..., order=..., limit=...)
    → _get_shared_client(app_token)   # returns module-level httpx.AsyncClient
    → _request_with_retry(client, url, params)
        → client.get(url, params=params)
        → retry on 429 / 5xx with backoff [1s, 2s, 4s]
        → raise immediately on 4xx (client errors)
    → returns list[dict]  (parsed JSON rows)
```

**Connection pooling:** Rather than creating a new `httpx.AsyncClient` per request, the module maintains a single shared client at `socrata.py:17-18`:

```python
_shared_client: httpx.AsyncClient | None = None
_shared_client_token: str | None = None
```

This client is lazily created on first use by `_get_shared_client()` (`socrata.py:21-47`). Connection concurrency is controlled by `httpx.Limits` — the `socrata_max_concurrent` setting (default 5) caps both total and keepalive connections. This is more efficient than a semaphore because httpx queues excess requests at the transport layer.

**Retry logic** (`socrata.py:94-140`): The `_request_with_retry` method loops up to 3 times. On HTTP 429 (rate-limited) or 5xx (server error), it sleeps with exponential backoff and retries. On 4xx client errors (bad query, not found), it raises immediately — there is no point retrying those. Network-level errors (`httpx.HTTPError` that is not `HTTPStatusError`) are also retried.

**App token:** If `SOCRATA_APP_TOKEN` is set, it is sent as the `X-App-Token` header on the shared client. Without it, Socrata imposes stricter rate limits but still works.

### 5.2 Geocode

**File:** `src/dob_chatbot/tools/geocode.py`

Translates a street address into a **BIN** (Building Identification Number) and **BBL** (Borough-Block-Lot). This is the first tool called in almost every query because all DOB datasets are keyed by BIN.

```python
async def geocode_address(address: str) -> Address | None
```

Uses the NYC GeoSearch API (`geosearch.planninglabs.nyc`), which requires no API key. Key behavior:

- **Ambiguity detection** (`geocode.py:43-56`): If GeoSearch returns multiple features with *different* BINs, the function returns `None` rather than guessing. The agent will then ask the user to be more specific.
- **Returns `None` on any failure** — network error, missing BIN, no results. The tool wrapper in `__init__.py` converts `None` into a text message telling the agent to ask for clarification.

### 5.3 Permits

**File:** `src/dob_chatbot/tools/permits.py`

Queries **two** datasets concurrently and merges the results:

| Dataset | ID | System | Field Differences |
|---|---|---|---|
| DOB Job Application Filings | `ipu4-2q9a` | Legacy BIS | Fields use `__` suffix: `bin__`, `job__`, `house__`. Dates in `MM/DD/YYYY` |
| DOB NOW: Build – Approved Permits | `rbx6-tga4` | DOB NOW | Standard field names. Dates in ISO 8601. Status is `"Permit Issued"` instead of `"ISSUED"` |

The `get_permits()` function (`permits.py:90-158`):

1. Builds separate SoQL `WHERE` clauses for each dataset (different field names).
2. Fires both queries concurrently with `asyncio.gather(..., return_exceptions=True)`.
3. Normalizes each result set through `_normalize_legacy()` or `_normalize_dobnow()`.
4. Optionally filters by `active_only` using `Permit.is_active`.
5. Sorts all permits together by `issuance_date` descending.

The normalization functions are where the field-mapping happens. For example, legacy BIS uses `bin__` while DOB NOW uses `bin`. DOB NOW says `"Permit Issued"` which gets normalized to `"ISSUED"` so the `is_active` check works uniformly (`permits.py:69`).

### 5.4 Complaints

**File:** `src/dob_chatbot/tools/complaints.py`

Straightforward single-dataset query against `eabe-havv`. Dates are in `MM/DD/YYYY` format. The `_normalize()` function (`complaints.py:27-39`) maps raw fields to the `Complaint` model.

### 5.5 Violations

**File:** `src/dob_chatbot/tools/violations.py`

Two separate functions for two separate datasets:

- `get_violations(bin)` — DOB-issued violations from `ibzj-phrd`
- `get_ecb_violations(bin)` — Environmental Control Board violations from `8vf4-ne9x`

DOB violations use `YYYYMMDD` date format (no separators), parsed by `_parse_yyyymmdd()` (`violations.py:15-23`) which takes only the first 8 characters.

ECB violations have a **typo in the source data**: the field is `penality_imposed` (note the extra "i"). The normalizer reads from the misspelled field and maps it to the correctly spelled `penalty_imposed` on the model (`violations.py:50`).

### 5.6 After-Hours Variances

**File:** `src/dob_chatbot/tools/ahv.py`

Queries dataset `g76y-dcqj`. AHV permits have datetime ranges (`variance_start_date_time`, `variance_end_date_time`) in ISO 8601 format.

The `on_date` filter (`ahv.py:59-65`) is worth understanding — it constructs a SoQL clause that checks for **overlap** between the variance window and the given date:

```python
where += (
    f" AND variance_start_date_time <= '{iso}T23:59:59.000'"
    f" AND variance_end_date_time >= '{iso}T00:00:00.000'"
)
```

This catches any AHV permit whose window touches any part of the requested date.

The field names from Socrata are inconsistent (e.g., `workpermitnumber`, `ahvpermitstatus`, `housenumber` — no underscores or mixed conventions), so the normalizer (`ahv.py:26-40`) maps each one explicitly.

### 5.7 Regulations

**File:** `src/dob_chatbot/tools/regulations.py`

A thin async wrapper around `RegulationStore.search()`. Takes a natural-language query, returns up to 5 `RegulationExcerpt` objects from the vector store. This is the only tool that does not hit a live Socrata API — it queries the local ChromaDB index.

### 5.8 Tool Wrappers for LangGraph

**File:** `src/dob_chatbot/tools/__init__.py`

LangGraph's `ToolNode` requires LangChain-compatible tools. This file wraps each raw async function with the `@tool` decorator, converting Pydantic models to JSON strings for the LLM to consume.

Each wrapper:
1. Calls the underlying function.
2. Converts the result to JSON via `model_dump_json()`.
3. Returns a text string (empty results get a descriptive "No X found for BIN Y" message).
4. Caps results at 20 items to stay within context limits.

The `ALL_TOOLS` list at the bottom (`__init__.py:101-109`) is the single export consumed by both the agent node (bound to the LLM) and the graph builder (passed to `ToolNode`).

---

## 6. RAG Pipeline

The RAG (Retrieval-Augmented Generation) system gives the agent access to NYC construction codes, DOB guidance pages, and buildings bulletins. This data is static (changes infrequently) and is ingested offline into a ChromaDB vector store.

### 6.1 Document Loaders

**File:** `src/dob_chatbot/rag/loaders.py`

Two loader functions, dispatched by source type:

**`load_html_page(url, title)`** (`loaders.py:42-107`):
- Fetches the page with a **browser User-Agent header** (`loaders.py:19-25`) — NYC.gov returns 403 without it.
- Parses with BeautifulSoup, looking for the main content area in order: `.about-description` > `<main>` > `#page-content` > `.content-area` > `<body>`.
- Splits into sections by heading tags (h1–h6) via `_extract_sections()`. Each section becomes a separate document.
- Fallback: if no sections found, uses all text as one document.

**`load_pdf(url, title)`** (`loaders.py:140-183`):
- Downloads the PDF, writes to a temp file, extracts text page-by-page with `pypdf.PdfReader`.
- Each page becomes a separate document with `"Page N"` as the section identifier.
- Pages with less than 30 characters of text are skipped (blank/image-only pages).
- The `cryptography` package is required because some DOB bulletins are encrypted PDFs.

**Source registry** (`loaders.py:191-270`):

The `SOURCES` list is a flat list of `(loader_func, url, title)` tuples defining all 15 sources to ingest:

- 1 PDF: NYC Construction Code Chapter 33 (137 pages)
- 9 HTML pages: DOB guidance on sidewalk sheds, AHVs, scaffolding, work site safety, etc.
- 5 PDFs: Buildings Bulletins (2022-007, 2022-009, 2023-006, 2024-007, 2025-005)

`load_all_sources()` (`loaders.py:273-283`) iterates this list, calling each loader and collecting all documents. Failures are logged but do not halt ingestion — if one source is temporarily down, the rest still get ingested.

### 6.2 Chunking and Ingestion

**File:** `src/dob_chatbot/rag/ingest.py`

The ingestion pipeline has three stages:

```
load_all_sources() → _chunk_documents() → RegulationStore.add_chunks()
```

**Chunking** (`ingest.py:23-42`): Uses LangChain's `RecursiveCharacterTextSplitter` with:
- `chunk_size = 3200` characters (~800 tokens at 4 chars/token)
- `chunk_overlap = 400` characters
- Separators: `["\n\n", "\n", ". ", " ", ""]`

When a document splits into multiple chunks, the section name gets a suffix like `"Page 5 (chunk 2/3)"` for traceability.

**`run_ingestion()`** (`ingest.py:45-75`): Orchestrates the pipeline and returns a summary dict with counts of raw docs, chunks, and what was stored. This is what `scripts/ingest_rag.py` calls.

Re-runs are **idempotent** — the store uses content-hash-based IDs, so re-ingesting the same documents is a no-op (upsert).

### 6.3 Vector Store (ChromaDB)

**File:** `src/dob_chatbot/rag/store.py`

`RegulationStore` wraps ChromaDB with three operations:

**`add_chunks(chunks)`** (`store.py:87-114`): Upserts chunks into the `dob_regulations` collection. Each chunk gets a deterministic ID via `chunk_id()` — a SHA256 hash of `"{source_url}::{first 200 chars of text}"`, truncated to 16 hex chars. This ensures the same content always gets the same ID, making re-ingestion safe.

**`search(query, k=5)`** (`store.py:116-145`): Runs a semantic search. ChromaDB returns L2 distances; these are converted to 0–1 relevance scores with `1.0 / (1.0 + distance)`. Results are returned as `RegulationExcerpt` objects.

**Embedding function selection** (`store.py:23-54`): The store picks embeddings based on what is available:
1. If `OPENAI_API_KEY` is set and the model name starts with `text-embedding-`, use OpenAI's `text-embedding-3-small`.
2. If no OpenAI key, fall back to ChromaDB's default embedding function (`all-MiniLM-L6-v2`, runs locally).
3. Otherwise, use an explicit SentenceTransformers model.

The vector index uses **HNSW** (Hierarchical Navigable Small World) — this is ChromaDB's default and only index type. The index files live in `.chroma/`.

---

## 7. LangGraph Orchestration

The core of the application is a **LangGraph state machine** that routes each user query through a series of nodes. This is not a simple chain — it is a graph with conditional branching and loops.

### 7.1 State

**File:** `src/dob_chatbot/graph/state.py`

```python
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]  # conversation history
    is_in_scope: bool | None          # set by scope_gate_node
    scope_reason: str | None          # why the scope gate classified this way
    citations: list[Citation]         # accumulated during tool calls
    turn_count: int                   # agent→tool loop counter
```

The `messages` field uses LangGraph's `add_messages` **reducer** — when a node returns `{"messages": [new_msg]}`, the new message is appended to the existing list rather than replacing it. This is how conversation history accumulates automatically.

### 7.2 Nodes

**File:** `src/dob_chatbot/graph/nodes.py`

There are four nodes:

#### scope_gate_node (`nodes.py:30-70`)

The first node every query hits. It uses Claude Haiku (the cheapest model) to classify whether the question is about NYC construction compliance or not.

- Loads the system prompt from `prompts/scope_gate.txt` which lists in-scope and out-of-scope examples.
- Sends only the **latest** `HumanMessage` — no history needed for classification.
- Expects strict JSON back: `{"in_scope": true/false, "reason": "..."}`.
- On parse failure, defaults to **refusing** (`in_scope = False`). False-positive refusals are recoverable (the user can rephrase); false-positive acceptances waste money.
- Sets `is_in_scope` and `scope_reason` on the state.

#### refuse_node (`nodes.py:78-96`)

A static node — no LLM call. Returns a canned message listing what the chatbot *can* help with. This keeps costs at zero for out-of-scope queries.

#### agent_node (`nodes.py:104-124`)

The main reasoning node. Uses Claude Sonnet with all seven tools bound.

- Loads the system prompt from `prompts/agent_system.txt` which contains 7 rules (always geocode first, cite everything, include "as of" dates, etc.).
- Prepends the system prompt to the full conversation history and invokes the LLM.
- The LLM may return a text response *or* one or more tool calls. If it returns tool calls, the routing function sends the state to the `tools` node, and after tool execution, control returns here.
- Increments `turn_count` on each invocation.

#### synthesize_node (`nodes.py:132-162`)

Light post-processing on the agent's final text response. Currently:
- Appends an `"as of [date]"` timestamp if the agent did not include one.

This node does **not** make an LLM call — it is string manipulation only. The `prompts/synthesizer.txt` file exists as a reference for what a full LLM synthesis pass would check, but it is not currently used to save latency and cost.

### 7.3 Routing

**File:** `src/dob_chatbot/graph/routing.py`

Two routing functions determine which edge to follow:

**`route_after_scope(state)`** (`routing.py:15-19`):
- Returns `"agent"` if `is_in_scope` is `True`.
- Returns `"refuse"` otherwise.

**`route_after_agent(state)`** (`routing.py:22-44`):
- Returns `"synthesize"` if `turn_count >= max_turns` (safety valve — prevents infinite loops).
- Returns `"tools"` if the last message has `tool_calls` (the LLM wants to call a tool).
- Returns `"synthesize"` otherwise (the LLM produced a final text response).

### 7.4 Graph Assembly

**File:** `src/dob_chatbot/graph/build.py`

`build_graph()` wires everything together:

```
START
  │
  ▼
scope_gate
  │
  ├─ (in_scope=true) ──► agent ◄──┐
  │                        │       │
  │                        ▼       │
  │                   [route_after_agent]
  │                     │       │
  │                     ▼       │
  │                   tools ────┘
  │                     │
  │              (no tool calls)
  │                     │
  │                     ▼
  │                 synthesize ──► END
  │
  └─ (in_scope=false) ──► refuse ──► END
```

The `tools` node is LangGraph's built-in `ToolNode(ALL_TOOLS)` — it executes whichever tools the agent requested and returns the results as `ToolMessage` objects, which get appended to `messages`.

The graph is compiled with `MemorySaver()` as the checkpointer. This stores conversation state in memory keyed by `thread_id`, enabling multi-turn conversations. Each invocation with the same `thread_id` picks up where the last one left off.

---

## 8. API and CLI

### FastAPI Application

**File:** `src/dob_chatbot/api/main.py`

Two endpoints:

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Returns `{"status": "ok"}` |
| `POST` | `/chat` | Takes `{"thread_id": "...", "message": "..."}`, returns response + citations |

The graph is created once (lazy singleton via `_get_graph()`) and shared across all requests. Each request invokes the graph with a fresh initial state, passing `thread_id` in the config for conversation continuity.

CORS is wide open (`allow_origins=["*"]`) — restrict this before production.

### Request/Response Schemas

**File:** `src/dob_chatbot/api/schemas.py`

```python
class ChatRequest(BaseModel):
    thread_id: str     # ties multi-turn messages together
    message: str       # the user's question

class ChatResponse(BaseModel):
    response: str      # the chatbot's answer (markdown)
    citations: list[Citation]   # permit #s, regulation URLs, etc.
    in_scope: bool     # whether the scope gate accepted the query
```

### CLI REPL

**File:** `scripts/cli.py`

An interactive terminal chatbot built with `rich`. It creates the graph once at startup and assigns a random `thread_id` (UUID). Each user input is run through the graph via `asyncio.run()`. The output is rendered as markdown with a citations table.

Run it with:
```bash
uv run python scripts/cli.py
```

### RAG Ingestion Script

**File:** `scripts/ingest_rag.py`

Runs the ingestion pipeline and prints a summary table. This is a **one-time operation** (or run it again when sources change — it is idempotent).

```bash
uv run python scripts/ingest_rag.py
```

---

## 9. Testing

### Test Structure

Tests live in `tests/` and use pytest with `pytest-asyncio` (mode `auto` — all async tests run automatically without needing `@pytest.mark.asyncio`).

There are two categories:

| Category | Marker | Requires | What They Test |
|---|---|---|---|
| **Unit tests** | (none) | Nothing | Mock all HTTP, test normalization, parsing, filtering logic |
| **Live tests** | `@pytest.mark.live` | `SOCRATA_APP_TOKEN` + `ANTHROPIC_API_KEY` | Hit real APIs, verify integration |

### conftest.py

`tests/conftest.py` automatically skips live tests when the required environment variables are not set. You do not need to remember any flags — just run `uv run pytest` and unit tests always work.

### Test Files

| File | Unit Tests | Live Tests | What's Covered |
|---|---|---|---|
| `test_socrata.py` | 8 | 2 | Query building, params, headers, retry on 429/500, error handling |
| `test_geocode.py` | 5 | 3 | Successful geocode, no results, ambiguity, API errors, missing BIN |
| `test_permits.py` | 7 | 1 | Merge both sources, date parsing, active-only filter, sorting |
| `test_complaints.py` | 4 | 1 | Normalization, date parsing, empty results, `since` filter |
| `test_violations.py` | 7 | 2 | DOB + ECB normalization, YYYYMMDD dates, penalty typo handling |
| `test_ahv.py` | 7 | 1 | Datetime parsing, `covers_datetime()`, `on_date` filter, field mapping |
| `test_scope_gate.py` | 0 | 10 | Scope classification accuracy (needs Anthropic key) |
| `test_graph_smoke.py` | 0 | 3 | Full end-to-end graph execution (needs all keys) |

### Mocking Pattern

All unit tests mock `httpx.AsyncClient.get` via monkeypatch. A shared helper creates properly formed mock responses:

```python
def _mock_response(status_code: int, **kwargs) -> httpx.Response:
    request = httpx.Request("GET", "https://test.example.com")
    return httpx.Response(status_code, request=request, **kwargs)
```

The `request` kwarg is required — without it, `raise_for_status()` throws a misleading error about no request instance.

The Socrata tests also use an autouse fixture to reset the module-level shared client between tests:

```python
@pytest.fixture(autouse=True)
def _reset_shared_client():
    socrata_mod._shared_client = None
    socrata_mod._shared_client_token = None
    yield
    socrata_mod._shared_client = None
    socrata_mod._shared_client_token = None
```

### Golden Queries

`tests/golden_queries.yaml` defines 7 acceptance test cases with expected behavior (which tools should be called, what the response should contain, scope classification). These are not yet wired into an automated test runner — they serve as a specification for manual testing and future automation.

### Running Tests

```bash
uv run pytest                      # All unit tests (38 pass, 10 live skipped)
uv run pytest -v                   # Verbose output
uv run pytest -m live              # Only live tests (needs API keys)
uv run pytest tests/test_permits.py  # Single file
```

---

## 10. Request Lifecycle — End to End

Here is what happens when a user sends `"Is there active construction at 350 5th Ave?"` to the `/chat` endpoint:

### 1. API Layer (`api/main.py:46-74`)

FastAPI deserializes the request into `ChatRequest`. The graph singleton is retrieved (or built on first call). The graph is invoked with an initial state:

```python
{
    "messages": [HumanMessage(content="Is there active construction at 350 5th Ave?")],
    "is_in_scope": None,
    "scope_reason": None,
    "citations": [],
    "turn_count": 0,
}
```

### 2. Scope Gate (`graph/nodes.py:30-70`)

Claude Haiku receives the question with the scope classification prompt. It returns:

```json
{"in_scope": true, "reason": "Question about active construction permits at a specific address."}
```

State is updated: `is_in_scope = True`.

### 3. Routing → Agent (`graph/routing.py:15-19`)

`route_after_scope` returns `"agent"` because `is_in_scope` is `True`.

### 4. Agent — First Turn (`graph/nodes.py:104-124`)

Claude Sonnet receives the system prompt + conversation history. Following the rules, it decides to geocode first:

```
tool_calls: [geocode_address(address="350 5th Avenue, Manhattan")]
```

### 5. Routing → Tools (`graph/routing.py:22-44`)

`route_after_agent` sees `tool_calls` on the last message, returns `"tools"`.

### 6. Tool Execution — Geocode (`tools/geocode.py:15-80`)

`ToolNode` executes `geocode_address`. The NYC GeoSearch API returns BIN `1015862` for the Empire State Building. The result is serialized to JSON and returned as a `ToolMessage`.

### 7. Agent — Second Turn

The agent now has the BIN. It requests permits:

```
tool_calls: [get_permits(bin="1015862", active_only=True)]
```

### 8. Tool Execution — Permits (`tools/permits.py:90-158`)

Two concurrent Socrata queries fire (BIS + DOB NOW). Results are normalized, filtered by `is_active`, sorted, and returned as JSON.

### 9. Agent — Third Turn

With permit data in hand, the agent composes a natural-language response citing specific permit numbers and dates.

### 10. Routing → Synthesize

No more `tool_calls`. `route_after_agent` returns `"synthesize"`.

### 11. Synthesize (`graph/nodes.py:132-162`)

Appends `"Data retrieved as of 2025-05-27..."` if the agent did not include a date disclaimer.

### 12. Response Extraction (`api/main.py:61-74`)

The API layer walks the message list backward to find the last `AIMessage` with content and no tool calls. It packages the response text, citations, and scope flag into a `ChatResponse`.

---

## 11. Key Design Decisions

### Scope gate before the agent

Every query goes through a cheap Haiku call (~$0.001) before the expensive Sonnet agent. Out-of-scope queries (weather, taxes, general knowledge) get a static refusal with zero tool calls and zero Sonnet usage. This keeps costs proportional to useful work.

### Live API calls, no caching

Socrata data is queried live on every request. There is no daily sync, no database, no cache. This means responses always reflect the latest DOB data (updated daily by the city). The trade-off is latency — each tool call takes 200-800ms for the HTTP round-trip.

### Two permit datasets, merged

NYC maintains permits in two separate systems (legacy BIS and DOB NOW). The chatbot queries both concurrently and presents a unified view. This is necessary because recent permits may only be in DOB NOW while historical permits may only be in BIS.

### Idempotent RAG ingestion

The vector store uses content-hash-based IDs. You can run `ingest_rag.py` repeatedly without duplicating chunks. This makes it safe to re-ingest after adding new sources or if a previous run partially failed.

### Embedding fallback

If no OpenAI key is set, the system uses Chroma's built-in `all-MiniLM-L6-v2` model (runs locally, no API calls). Search quality is lower but the system is fully functional without any paid embedding service.

### Agent turn cap

`max_turns` (default 10) prevents the agent from looping infinitely between tool calls. If exceeded, the graph forces a transition to `synthesize` regardless of whether the agent wanted to make more tool calls.

---

## 12. Gotchas and Quirks

### Dataset field names are inconsistent

Each Socrata dataset has its own naming conventions:

| Dataset | BIN Field | Date Format | Status Value |
|---|---|---|---|
| Legacy BIS permits | `bin__` | `MM/DD/YYYY` | `"ISSUED"` |
| DOB NOW permits | `bin` | ISO 8601 | `"Permit Issued"` |
| Complaints | `bin` | `MM/DD/YYYY` | varies |
| DOB violations | `bin` | `YYYYMMDD` | varies |
| ECB violations | `bin` | `YYYYMMDD` | varies |
| AHV permits | `bin` | ISO 8601 datetime | `"AHV PERMIT ISSUED"` |

The normalizer in each tool module handles these differences. If you add a new dataset, expect to discover its own naming quirks.

### ECB violations `penality_imposed` typo

The ECB violations dataset has a typo in the column name: `penality_imposed` instead of `penalty_imposed`. The normalizer in `violations.py:50` reads from the misspelled field. If NYC ever fixes this, the normalizer will break silently (the field will be `None`).

### httpx.Response requires a `request` for `raise_for_status()`

When mocking httpx responses in tests, you must pass `request=httpx.Request("GET", url)`. Without it, `raise_for_status()` throws an error about no request instance being set, which looks like a bug in your code but is actually a missing mock setup.

### NYC.gov pages require a browser User-Agent

The HTML loaders in `loaders.py` send a Chrome User-Agent header. Without it, NYC.gov returns HTTP 403. If you add new HTML sources, this header is already applied.

### Encrypted PDFs need `cryptography`

Some DOB buildings bulletins are encrypted PDFs. `pypdf` can read them but requires the `cryptography` package to be installed.

### The shared Socrata client is module-level global state

`socrata.py` uses module-level globals `_shared_client` and `_shared_client_token`. Tests must reset these between runs (the autouse fixture in `test_socrata.py` handles this). If you write new tests that use `SocrataClient`, either use the same fixture or reset the globals manually.

### ChromaDB index must match embedding function

If you ingest with OpenAI embeddings and then try to search with local embeddings (or vice versa), the results will be meaningless. The embedding dimensions and semantic space are different. If you switch embedding providers, delete `.chroma/` and re-ingest.

### `asyncio_mode = "auto"` in pyproject.toml

All async test functions run as coroutines automatically. You do not need `@pytest.mark.asyncio` on individual tests. This is set in `pyproject.toml:38`.

### The synthesizer prompt file is unused

`prompts/synthesizer.txt` exists but is not loaded by `synthesize_node()`. The node does lightweight string manipulation instead of making an LLM call. The prompt is there as documentation for what a full synthesis pass would do if you decide to enable one.
