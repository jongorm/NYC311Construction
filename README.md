# NYC DOB Construction Compliance Chatbot

A citizen-facing chatbot that answers questions about NYC construction projects and construction-site compliance, grounded in NYC Department of Buildings (DOB) Open Data.

## What it does

- Checks active construction permits at an address
- Reports how long construction has been going on
- Looks up permit expiration dates
- Checks after-hours work variances (are they allowed to work at night?)
- Answers questions about dumpsters, sidewalk sheds, and scaffolding
- Retrieves complaints and violations for a building
- Searches NYC construction codes and DOB regulations
- Tells you which agency to contact for issues

## Setup

```bash
# 1. Clone and enter the project
git clone <repo-url> && cd dob-chatbot

# 2. Copy env file and fill in your keys
cp .env.example .env

# 3. Install dependencies
uv sync

# 4. Build the regulations vector store
uv run python scripts/ingest_rag.py

# 5. Start the chatbot (pick one)
uv run python scripts/cli.py          # Interactive CLI
uv run uvicorn dob_chatbot.api.main:app  # HTTP API
```

## Required API Keys

| Key | Where to get it | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | [console.anthropic.com](https://console.anthropic.com) | LLM (agent + scope gate) |
| `OPENAI_API_KEY` | [platform.openai.com](https://platform.openai.com) | Embeddings only |
| `SOCRATA_APP_TOKEN` | [data.cityofnewyork.us](https://data.cityofnewyork.us) (free account) | NYC Open Data API |

## Architecture

```
User query
  -> Scope gate (Haiku — is this a construction question?)
      ├── Out of scope -> polite refusal
      └── In scope -> Agent (Sonnet, with tools)
            ├── geocode_address   -> NYC GeoSearch
            ├── get_permits       -> Socrata (legacy + DOB NOW)
            ├── get_complaints    -> Socrata
            ├── get_violations    -> Socrata (DOB + ECB)
            ├── get_ahv_permits   -> Socrata
            └── search_regulations -> ChromaDB vector store
          -> Synthesize with citations -> Response
```

## Data Sources

All structured data comes from [NYC Open Data](https://data.cityofnewyork.us) via the Socrata API:

- DOB Permit Issuance (`ipu4-2q9a`)
- DOB NOW: Build Approved Permits (`rbx6-tga4`)
- DOB Complaints Received (`eabe-havv`)
- DOB Violations (`ibzj-phrd`)
- DOB ECB Violations (`8vf4-ne9x`)
- DOB After Hour Variance Permits (`g76y-dcqj`)

Regulation text is chunked and embedded from official NYC.gov pages and the NYC Construction Code.

## Running Tests

```bash
# Unit tests (no API keys needed)
uv run pytest

# Include live API tests
SOCRATA_APP_TOKEN=your_token uv run pytest -m live
```

## Tech Stack

Python 3.11+ | LangGraph | LangChain | Anthropic Claude | ChromaDB | FastAPI | httpx | Pydantic v2
