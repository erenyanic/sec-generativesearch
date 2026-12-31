# SEC-GenerativeSearch

A **security-first Retrieval-Augmented Generation (RAG) system** for SEC filings (10-K, 10-Q, 8-K, and their amended variants). It fetches filings from EDGAR, embeds them locally, retrieves the passages most relevant to your question, and then asks a large language model to write a grounded answer with inline citations back to the source text.

This is a **generative** system: a language model writes the answer. That answer is assembled from the actual filing excerpts the retriever found, and every claim carries a `[N]` citation you can trace back to a specific chunk — but the wording is generated, not quoted verbatim.

> Looking for pure vector similarity search with **no** language model in the loop? That is a different project — [SEC-SemanticSearch](https://github.com/ErenYanic/SEC-SemanticSearch) — which returns raw filing excerpts and never calls an LLM.

---

## Where your data goes (read this first)

Because an LLM generates the answer, **this system is not fully local by default.** Where each step sends your data:

- **Generation goes to an LLM — remote by default.** To answer a question, the system sends your question text **and the retrieved filing excerpts** to whichever LLM provider you configure. By default that is a remote bring-your-own-key vendor (OpenAI, Anthropic, Gemini, Mistral, DeepSeek, Grok, Qwen, Kimi, MiniMax, MiMo, Z.ai, or OpenRouter), and **that provider sees your prompts**. A **self-hosted `local_llm`** option (Ollama / llama.cpp-server / vLLM / LM Studio) lets you point generation at a model server **you** run — loopback by default — so the prompt need not reach any third party. Even then the prompt is still transmitted over the wire to that endpoint: *"local" means a server you control, not that nothing ever leaves the process.*
- **Retrieval is local by default.** The default embedder (`google/embeddinggemma-300m`, 768-dim) runs on your own machine, so the *retrieval* step — embedding your query and the filing chunks — does not call out to a third party. That keeps the LLM provider as the only external service in the default configuration. It does not by itself make the pipeline private: with a remote LLM the prompt still leaves your machine at generation time. Pairing local retrieval with a loopback `local_llm` endpoint keeps the prompt on your own host.
- **A hosted embedder is opt-in and widens the exposure.** If you set `EMBEDDING_PROVIDER=openai|gemini|mistral|qwen`, every query and every filing chunk is also sent to that embedding API. Only do this when that exposure is acceptable.
- **Filings are public.** The filing text itself is public SEC data. What is sensitive is the *pattern* of your activity — which companies, when, and what you asked — which is exactly what reaches the LLM provider.

What the project protects: your searches and single questions are never stored, chats are stored encrypted by your browser so that only you can open them again (the server keeps only their dates, number and size readable), provider API keys are encrypted client-side (the server never sees your password or key-encryption key), and the database can be encrypted at rest. See [Security design](#security-design) below.

---

## How it works

```text
Fetch (edgartools) → Parse (doc2dict) → Chunk (sentence splitter)
        ↓                    ↓                    ↓
  FilingIdentifier      list[Segment]        list[Chunk]
        ↓
Embed (local model)  →  Store (ChromaDB + PostgreSQL)  →  Retrieve  →  Generate (LLM provider)
        ↓                        ↓                        ↓              ↓
 np.ndarray(768)        sec_filings collection      RetrievalResult   GenerationResult
                        + metadata registry         + Citation[]      + Citation[]
```

Filings are fetched from SEC EDGAR, parsed into structured sections, split into chunks at sentence boundaries (chunks never cross section boundaries, which keeps citations accurate), and embedded locally into 768-dimensional vectors stored in ChromaDB. A registry in PostgreSQL tracks metadata, duplicates, and retention. At query time the question is embedded with the same model, the most relevant chunks are retrieved, and those chunks — wrapped in untrusted-content delimiters — are handed to your chosen LLM, which writes the answer and cites the chunks it used.

---

## Features

- **Grounded answers with citations** — answers are generated only from retrieved filing chunks; every `[N]` marker resolves to a specific chunk, and citations pointing at chunks that were not retrieved are dropped, never fabricated.
- **Bring-your-own-key (BYOK)** — twelve hosted providers via their first-party SDKs (no aggregator middleware), plus a keyless self-hosted **`local_llm`** endpoint (Ollama / llama.cpp-server / vLLM / LM Studio); supply your own key — or none, for `local_llm` — per session, per user, or per operator.
- **Local-by-default retrieval** — the on-device embedder keeps the retrieval step off the network, so the LLM provider is the *only* third party in the default configuration (and a loopback `local_llm` endpoint removes even that).
- **Streaming chat** — interactive RAG chat over a corpus with cancellable, citation-aware streaming in both CLI and web UI; the web UI keeps your conversations, encrypted, until you delete them; prior-turn filing chunks never re-enter a later prompt.
- **Three deployment profiles** — Local (single user), Team (shared server), Cloud (internet-facing), each with hardened defaults.
- **Full web UI** — Next.js 16 + React 19 SPA with strict per-request CSP nonce, Trusted Types, and a per-user encrypted vault for provider keys.
- **Security-first throughout** — two-tier API keys, per-session EDGAR identity, column-encrypted stored provider keys, rate limits per account, content-free logs and metrics, and a large dedicated security-regression suite.

---

## Requirements

- Python 3.13 or later
- [`uv`](https://docs.astral.sh/uv/) package manager (recommended)
- Node 22 LTS + pnpm 11.2.2 (web frontend only)
- PostgreSQL 18 or 19 (the Compose stack runs its own; see "Deployment scenarios")
- A CUDA-capable NVIDIA GPU is recommended for the local embedder (CPU works, slower; BF16 is applied automatically on CUDA)

---

## Installation

```bash
# Clone
git clone https://github.com/ErenYanic/SEC-GenerativeSearch.git
cd SEC-GenerativeSearch

# Create and activate a virtual environment
uv venv .venv --python 3.13
source .venv/bin/activate

# Install the hash-pinned locks: the versions the API image ships and CI tests.
# CPU torch shown; for a GPU use https://download.pytorch.org/whl/cu126.
uv pip install --no-deps "torch==2.14.1" --index-url https://download.pytorch.org/whl/cpu
uv pip install --require-hashes --no-deps -r deploy/requirements.txt
uv pip install --require-hashes --no-deps -r deploy/requirements-dev.txt
uv pip install --no-deps -e .
python tests/locked_env.py check
```

For a quick install with your own choice of extras and unpinned versions, use the table below.

### Optional extras

| Extra                | Installs                         | When to use                                                          |
| -------------------- | -------------------------------- | -------------------------------------------------------------------- |
| `[local-embeddings]` | `sentence-transformers`, `torch` | The default on-device embedder. Needed for the local retrieval path. |
| `[metrics]`          | `prometheus-client`              | The `GET /api/metrics` OpenMetrics endpoint, for an admin or an access token. |

```bash
# Everything, newest versions (not the tested set)
uv pip install -e ".[dev,test,local-embeddings,metrics]"
```

---

## Configuration

Copy the template and fill in the essentials:

```bash
cp .env.example .env
```

The SEC requires an identifying name and email in the User-Agent of every EDGAR request, and you must point the system at an LLM provider for generation to work.

**Minimum for local CLI use:**

| Variable                 | Description                                             |
| ------------------------ | ------------------------------------------------------- |
| `EDGAR_IDENTITY_NAME`    | Your name (sent to SEC EDGAR)                           |
| `EDGAR_IDENTITY_EMAIL`   | Your email (sent to SEC EDGAR)                          |
| `LLM_DEFAULT_PROVIDER`   | The provider used to generate answers, e.g. `anthropic` |
| `<PROVIDER>_API_KEY`     | The matching key, e.g. `ANTHROPIC_API_KEY`              |
| `DB_HOST`, `DB_PASSWORD_FILE` | PostgreSQL's host, and the file holding the app role's password |

Every command that reads or writes filings needs PostgreSQL at this release's schema version: run `deploy/postgres/roles.sql` once on the database as a superuser (it creates the three roles; set their passwords), then `sec-rag migrate` as the owner role (below). `provider set` also needs `DB_COLUMN_MASTER_KEY_FILE`: a file of 64 hexadecimal characters (`openssl rand -hex 32`) that encrypts the stored keys. Keep a copy apart from any database backup; without it the stored keys cannot be read.

**Commonly adjusted optional variables:**

| Variable                      | Default | Description                                                                                             |
| ----------------------------- | ------- | ------------------------------------------------------------------------------------------------------- |
| `EMBEDDING_PROVIDER`          | `local` | `local` keeps retrieval on-device; `openai`/`gemini`/`mistral`/`qwen` send queries + chunks to that API |
| `DB_DEPLOYMENT_PROFILE`       | `local` | `local`, `team`, or `cloud` — fills in hardened per-profile defaults                                    |
| `DB_COLUMN_MASTER_KEY_FILE`   | unset   | The column master key's file; the API refuses to start without it                                       |
| `DB_MAX_FILINGS`              | `2500`  | Corpus ceiling                                                                                          |
| `API_AUTH_PEPPER_FILE`        | unset   | A secret file; signing in needs it, and the API refuses every request without an account                |
| `API_EDGAR_SESSION_REQUIRED`  | `false` | Require per-session EDGAR identity (recommended for shared servers)                                     |
| `LOG_REDACT_QUERIES`          | `false` | Hash query text, tickers and accession numbers before they reach the logs                               |

A `.env` for local use is as short as:

```env
EDGAR_IDENTITY_NAME=Your Name
EDGAR_IDENTITY_EMAIL=your@email.com
LLM_DEFAULT_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
DB_DEPLOYMENT_PROFILE=local
```

See [`.env.example`](.env.example) for every variable with descriptions.

---

## Quick start

### 1. Start the API

```bash
uvicorn sec_generative_search.api.app:create_app --factory --reload --host 127.0.0.1 --port 8000
```

Every route except the health check and signing in needs an account. Create the first one, an admin, on the server; the command prints a one-time link to choose a password (it needs the web UI, step 3):

```bash
sec-rag account first-admin <username> --url http://localhost:3000
```

### 2. Ingest a filing and ask a question (CLI)

```bash
sec-rag ingest add AAPL --form 10-K --count 1
sec-rag rag query "What were Apple's main risk factors?"
```

### 3. Start the web UI

```bash
cd frontend
corepack enable && corepack prepare --activate   # one-off
pnpm install
pnpm dev                                          # webpack dev server on :3000
```

Open the link from step 1, choose a password, then sign in at `http://localhost:3000`. `pnpm dev` forwards `/api/` to `http://127.0.0.1:8000`; set `SEC_API_BASE_URL` if the API runs elsewhere. The Compose stack below needs neither: its nginx does this.

---

## CLI

The `sec-rag` command covers every operator workflow.

```bash
# Ingest filings
sec-rag ingest add AAPL --form 10-K --count 3
sec-rag ingest batch tickers.txt --form 10-Q

# Manage the corpus
sec-rag account first-admin <username>   # the first admin's one-time enrolment link; refused once an admin exists
sec-rag account unlock <username>        # end a lock after too many failed sign-ins; changes nothing else
sec-rag account recover <username>       # unlock one account and set its password again (empties its vault)
sec-rag manage list
sec-rag manage status
sec-rag manage remove AAPL
sec-rag manage clear -y          # deletes every filing without asking; run it while no ingest is active

# Semantic search (retrieval only, no LLM call)
sec-rag search "capital expenditure trends" --ticker AAPL

# RAG — one-shot generation
sec-rag rag query "What were Apple's main risk factors in 2024?"

# RAG — interactive chat (cancellable streaming; cancelled turns are not kept)
sec-rag rag chat

# Provider management (keys are prompted, never passed as a flag)
sec-rag provider list
sec-rag provider validate anthropic
sec-rag provider set anthropic

# Database schema: apply new migrations, as the owner role (the Compose stack runs it on every start)
DB_HOST=<server> DB_ROLE=sec_gs_owner DB_PASSWORD_FILE=<owner's password file> sec-rag migrate

# Evaluation, reindex
sec-rag evaluate retrieval --cases tests/fixtures/retrieval_eval_cases.json
sec-rag manage reindex            # re-embed the corpus under a new model
```

Add `--output json` to `search`, `rag query`, `manage list`, `manage status`, `provider list`, `provider validate`, and `evaluate retrieval` for machine-readable output. Evaluation and search JSON are content-free: case IDs and numeric metrics only, never query, chunk, or answer text.

> **The CLI is an operator-on-host tool.** It bypasses every API control (auth keys, rate limits, per-session EDGAR identity, log redaction). Do not hand CLI access to team users on a shared or public deployment.

---

## Web application

A full SPA built with FastAPI (backend) and Next.js 16 + React 19 (frontend).

- **Dashboard** — corpus overview: filing count, chunk count, form-type breakdown, ticker table.
- **Search** — retrieval-only semantic search with filters and expandable, copyable results.
- **Ingest** — tag-style ticker input, real-time WebSocket progress per filing, cancel and recovery.
- **RAG / Chat** — two-step *plan → answer* flow with citation chips and cancellable streaming.
- **Provider settings** — manage your own LLM keys, encrypted in a per-user vault the server cannot read.
- **Filings** — filterable, paginated table; admins delete one filing or the rows they tick.
- **Account** — change your password.
- **Admin** — for admins: invite people, change roles, unlock, disable or delete accounts, issue password reset links; make and revoke access tokens for machines.

The pages and the API share one origin: nginx sends `/api/` to the API and everything else to the Next.js server, which only serves pages. The browser holds an `HttpOnly`/`Secure`/`SameSite=Strict` session cookie and no other credential. A signed-in admin can fetch the API's OpenAPI description from `/api/openapi.json`; there are no interactive docs pages.

---

## LLM providers

Twelve hosted providers, each via its first-party SDK, plus a self-hosted `local_llm` endpoint. Supply a key and the system uses that provider's default model unless you pick another. Current defaults, as defined in `src/sec_generative_search/providers/`:

| Provider   | Default chat model            | Embedding (if used)          |
| ---------- | ----------------------------- | ---------------------------- |
| OpenAI     | `gpt-6-luna`                  | `text-embedding-3-small`     |
| Anthropic  | `claude-haiku-5-5`            | —                            |
| Gemini     | `gemini-3.8-flash`            | `gemini-embedding-2`         |
| Mistral    | `mistral-large-4`             | `codestral-embed`            |
| DeepSeek   | `deepseek-flash`              | —                            |
| Grok       | `grok-4.7`                    | —                            |
| Qwen       | `qwen3.8-flash`               | `qwen3.7-text-embedding`     |
| Kimi       | `kimi-k3.1-pro`               | —                            |
| MiniMax    | `MiniMax-M3.1-Flash`          | —                            |
| MiMo       | `mimo-v2.6-pro`               | —                            |
| Z.ai       | `glm-5.3-flash`               | —                            |
| OpenRouter | `qwen/qwen3.6-plus`           | — (accepts any model slug)   |
| Local LLM  | `llama3.2` (any slug)         | — (self-hosted)              |
| Local      | — (no LLM; embedding only)    | `google/embeddinggemma-300m` |

`local_llm` targets a self-hosted OpenAI-wire server (`LOCAL_LLM_BASE_URL`, loopback by default; see [Configuration](#configuration)). Keys are never accepted via URL parameters or shell flags. Provide them through an environment variable, the `sec-rag provider set` prompt, or the SPA Provider Settings page (encrypted in the per-user vault).

---

## Deployment scenarios

| Scenario      | Who it is for             | Auth                          | At rest            | EDGAR identity              |
| ------------- | ------------------------- | ----------------------------- | ------------------ | --------------------------- |
| **A — Local** | Single user, own machine  | personal account              | stored keys column-encrypted; disk encryption | env var                     |
| **B — Team**  | Small team, shared server | personal accounts with roles  | stored keys column-encrypted; disk encryption | per-session, per-user vault |
| **C — Cloud** | Internet-facing           | personal accounts with roles  | stored keys column-encrypted; disk encryption | per-session, per-user vault |

The repo ships a digest-pinned API image (`deploy/Dockerfile.api`), a stateless frontend image (`deploy/Dockerfile.frontend`), and a portable Compose + nginx stack.

> **HTTPS is mandatory for Scenarios B and C.** Without TLS, session cookies, provider keys, per-session EDGAR credentials, and queries cross the network in plaintext. The `api` service must run as **exactly one replica** — task IDs are minted in process.

Local quick run (the API needs PostgreSQL and its secret files, so it runs as the Compose stack):

```bash
deploy/create-secrets.sh
docker compose -f deploy/docker-compose.yml up -d --build
```

The image ships CUDA torch because the on-device embedder is meant to run on a GPU; the stack reserves one NVIDIA GPU, which needs the NVIDIA Container Toolkit. For a CPU-only host, add `-f deploy/docker-compose.cpu.yml` (CPU torch, no reservation); embedding on a CPU is slow. `HF_TOKEN` is needed because the default embedding model is gated.

The Compose stack reads its secrets from files in `deploy/secrets/` (git-ignored). `deploy/create-secrets.sh` creates them with random values and never changes an existing one: `db_column_master_key` (it encrypts the stored provider keys and part of every sign-in: keep a copy apart from database backups), `api_auth_pepper` (the operations guide says how to replace it), and one password per PostgreSQL role (`db_owner_password`, `db_app_password`, `db_maintenance_password`). The header of [`deploy/docker-compose.yml`](deploy/docker-compose.yml) lists the rest of what it needs, and the label SELinux hosts need with Podman. PostgreSQL publishes no port and sits on a network that only the API and the `migrate` job join. On every start the `migrate` job applies any new schema migrations, as the role that owns the database, and exits; then the API starts. The API connects as a role that can read and write rows but not change the schema, and refuses to start when the schema is at another version than the release expects, or without the column master key. Only the API holds that key; the `migrate` job never does.

All deployment artefacts live under [`deploy/`](deploy/): the two Dockerfiles, the API image's hash-pinned dependency lock (`requirements.txt`) and the test and lint tools' lock (`requirements-dev.txt`), both recompiled with `compile-locks.sh` whenever `pyproject.toml` dependencies change, the Compose + nginx stack (`docker-compose.yml`, `nginx/`), the PostgreSQL role script (`postgres/`), and the Grafana dashboard (`grafana/`).

---

## Security design

| Control                                                                       | What it closes                                                                                       |
| ----------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| A role for every route, read from the database on every request               | No account, no data; deleting filings and managing users need an admin, and a demotion counts at once. |
| Rows belong to the account                                                    | One person cannot read or cancel another's ingest tasks, or reach their vault or chats; admins see all tasks. |
| Offboarding: an admin disables or deletes an account                          | Disabling ends every session at once and can be undone; deleting removes the vault, every copy of its key and the chats. |
| Access tokens for machines: one permission each, stored as a hash, revocable   | A monitoring server reads the metrics and nothing else; a copy of the token table opens nothing.     |
| No shared key: a personal account, or a machine's token, is the only way in    | Access ends with the account; an action has a person or a token behind it.                           |
| Per-user vault under a random data key (AES-256-GCM), encrypted in the browser | The server stores only the encrypted vault and locked copies of its key; it never sees the password.  |
| Vault unlock split between browser and session                                | Neither the browser's copy nor the session table opens a vault alone; ending the session ends it.    |
| Stored provider keys and password-locked vault keys column-encrypted (AES-256-GCM, envelope keys) | A dump, backup or SQL read without the master-key file yields no provider key and no way to test passwords. |
| Chats encrypted in the browser under the person's data key, each turn bound to its place | A dump, backup or SQL read shows when somebody chatted and how much, never what; a turn moved or altered does not open. |
| Searches and single questions never stored                                    | No on-disk record of what you looked for outside a chat.                                             |
| `sanitize_retrieved_context()` + `<UNTRUSTED_FILING_CONTEXT>` delimiters      | Defence-in-depth against prompt injection carried inside filing text.                                |
| Citation integrity                                                            | Every citation must resolve to a retrieved chunk; unknown indices are dropped, never invented.       |
| Per-request CSP nonce + Trusted Types; nothing stored in the browser but one locked key copy | XSS-to-key-exfiltration in the browser tier.                                          |
| Per-session EDGAR identity                                                    | Prevents shared-identity rate-limit collapse in multi-tenant deployments.                            |
| Server-side sessions, stored as hashes; cross-site origin check                | A copy of the session table signs nobody in; another site cannot act with a signed-in browser.       |
| Content-free correlation IDs and metric labels                                | Ticker, query, and `session_id` never reach a log aggregator or metrics axis.                        |

**Limitations.** None of this protects the prompt once it reaches the LLM provider — that is inherent to remote generation. Column encryption protects the stored provider keys in a stolen database or backup, not on a compromised host, where the master-key file sits and the key is in memory; the other tables rely on the server's disk encryption, an install requirement. The vault stays open in a signed-in browser until sign-out, so whoever uses that browser, or a malicious extension in it, can read it and the chats. While a question is answered, the server and the LLM provider see it, with the earlier turns sent along. HTTPS and host security are prerequisites, not features.

---

## Testing

```bash
# Backend — default suite (load tests deselected via addopts)
.venv/bin/python -m pytest
.venv/bin/python -m pytest -n auto          # same suite across all cores (pytest-xdist; what CI runs)

# Backend — opt-in load / throughput suite
.venv/bin/python -m pytest -m load

# Backend — the suite on PostgreSQL: the store, user-tier and integration tests need psql and a
# throwaway server (they create and drop databases and roles on it). CI runs the whole suite
# this way on 18 and 19; without the flag those tests skip.
docker run -d --name sec-gs-test-postgres -p 127.0.0.1:55432:5432 \
  -e POSTGRES_PASSWORD=throwaway postgres:18.7-bookworm
SEC_GS_TEST_POSTGRES=1 PGHOST=localhost PGPORT=55432 PGUSER=postgres PGPASSWORD=throwaway \
  .venv/bin/python -m pytest -n auto
# The outage test stops and starts that server, so it runs alone (CI runs it after the suite).
# With Podman, also set SEC_GS_TEST_CONTAINER_TOOL=podman.
SEC_GS_TEST_POSTGRES=1 SEC_GS_TEST_POSTGRES_CONTAINER=sec-gs-test-postgres \
  PGHOST=localhost PGPORT=55432 PGUSER=postgres PGPASSWORD=throwaway \
  .venv/bin/python -m pytest tests/database/test_postgres_outage.py -k stopped
docker stop sec-gs-test-postgres && docker rm sec-gs-test-postgres

# Lint and format
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .

# Type check (strict on the security-critical modules; configuration in pyproject.toml)
.venv/bin/python -m mypy

# Frontend
cd frontend
pnpm test        # Vitest
pnpm lint
pnpm typecheck
pnpm build
pnpm audit:ci
cd ..

# After a change to the API: refresh the tracked schema and the frontend's types (CI fails while either is stale)
.venv/bin/python tests/openapi_schema.py write
(cd frontend && pnpm generate:api-types)

# End-to-end — the Compose stack on a CPU with the real embedding model, and a browser (needs Docker).
# HF_TOKEN_FILE names a file holding a Hugging Face token; fetch-model deletes that file.
export E2E_DIR="$(mktemp -d)" E2E_HF_HOME="$(mktemp -d)"
tests/e2e/stack.sh build
HF_TOKEN_FILE=/path/to/a/copy/token tests/e2e/stack.sh fetch-model
tests/e2e/stack.sh up
tests/e2e/stack.sh test
tests/e2e/stack.sh down
```

**Backend:** 3137 tests, of which 1415 are security-regression locks (`@pytest.mark.security`), and 581 more that need PostgreSQL, 469 of them security locks. **Frontend:** 395 tests across security and functional trees. A security-tree failure is a release blocker.

---

## Project structure

```text
SEC-GenerativeSearch/
├── pyproject.toml                       # Package config, dependencies, CLI entry point (sec-rag)
├── .env.example                         # Environment variable template
├── deploy/                              # Dockerfiles, Compose + nginx, PostgreSQL roles, Grafana dashboard
├── src/sec_generative_search/
│   ├── config/                          # Pydantic settings, deployment profiles, constants
│   ├── core/                            # Types, exceptions, security primitives, logging, metrics, resilience
│   ├── pipeline/                        # Fetch, parse, chunk, embed, orchestrate
│   ├── database/                        # ChromaDB client, PostgreSQL pool, migrations, registry, users, column-encrypted keys
│   ├── providers/                       # Embedder + 13 LLM providers (incl. self-hosted local_llm), factory, registry
│   ├── retrieval/                       # RetrievalService
│   ├── rag/                             # RAG orchestrator, prompts, citations, evaluation
│   ├── search/                          # Search facade + evaluation
│   ├── cli/                             # Typer CLI (ingest, search, manage, rag, provider, evaluate)
│   └── api/                             # FastAPI backend (routes, schemas, middleware, tasks, WebSocket)
├── frontend/                            # Next.js 16 + React 19 SPA
└── tests/                               # unit / integration / api / load (mirrors src/ layout)
```

---

## Technology stack

| Component        | Library                                                                           | Purpose                                   |
| ---------------- | --------------------------------------------------------------------------------- | ----------------------------------------- |
| Filing retrieval | [edgartools](https://github.com/dgunning/edgartools)                              | SEC EDGAR API wrapper                     |
| HTML parsing     | [doc2dict](https://github.com/john-friedman/doc2dict)                             | Structured document extraction            |
| Local embeddings | [sentence-transformers](https://sbert.net/)                                       | `google/embeddinggemma-300m` (768-dim)    |
| Vector database  | [ChromaDB](https://www.trychroma.com/)                                            | Persistent local store, cosine similarity |
| Database server  | [PostgreSQL](https://www.postgresql.org/) 18 / 19 + [psycopg](https://www.psycopg.org/) | Registry, task history, users, stored keys |
| LLM providers    | `openai`, `anthropic`, `google-genai` (+ OpenAI-compatible vendors)               | Answer generation                         |
| REST API         | [FastAPI](https://fastapi.tiangolo.com/)                                          | Backend with WebSocket + SSE streaming    |
| Frontend         | [Next.js](https://nextjs.org/) 16 + [React](https://react.dev/) 19                | App Router, Tailwind CSS, React Query     |
| CLI              | [Typer](https://typer.tiangolo.com/) + [Rich](https://rich.readthedocs.io/)       | Formatted CLI output                      |
| Configuration    | [pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/) | Environment-based config                  |

---

## Licensing & usage

**SEC-GenerativeSearch** is licensed under the **Business Source License 1.1 (BSL 1.1)**. The goal is to keep the code open for developers, students, and researchers to study the RAG architecture, chunking, and security design, while protecting it against unauthorized commercial exploitation and competing hosted offerings.

**Free & open** — personal and academic projects, non-commercial research, and temporary internal evaluation (including running the full stack locally to assess fit).

**Requires a commercial licence** — production deployment in a company's operations or data pipelines, and offering the software to third parties as a hosted service, API, or search platform.

**Future open-source conversion:** every release automatically transitions to the **Apache License 2.0** four years after its release date.

For commercial licensing enquiries, contact me directly.
