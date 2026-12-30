"""FastAPI application factory and lifespan.

What this file owns:

        - Build the FastAPI ``app`` instance via :func:`create_app`.
        - Initialise singletons in :func:`lifespan`: ``MetadataRegistry``,
            ``ChromaDBClient``, the embedder, ``FilingStore``,
            ``RetrievalService``, the session store, the rate-limit
            counters, and the optional ``EncryptedCredentialStore``.
        - Wire the middleware stack and the structured-error handlers.
        - Mount the API routes exposed by this application module.
        - Serve the OpenAPI schema to admins; there are no docs pages.

Notes for the lifespan:

    - The embedder is constructed eagerly at startup using the
    *administrative* default-env-var resolver. A startup failure here
    is the right behaviour: a deployment that cannot embed will not
    serve correct retrievals; refuse early.
    - The API refuses to start without PostgreSQL (``DB_HOST``) at this
      release's schema version, or without the column master key
      (``DB_COLUMN_MASTER_KEY_FILE``); there is no SQLite and no plaintext
      fallback.
    - ``EncryptedCredentialStore`` is optional and gated by
      ``DB_PERSIST_PROVIDER_CREDENTIALS``.  When disabled, the resolver
      chain falls through to the session store and the admin-env
      fallback, which is the documented Scenario-A behaviour.
    - ``app.state`` is a Starlette-supplied attribute namespace; we
      attach typed names that ``api.dependencies`` reads back.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from sec_generative_search import __version__
from sec_generative_search.api.dependencies import enforce_route_role
from sec_generative_search.api.errors import install_error_handlers
from sec_generative_search.api.limits import (
    AccountLimitMiddleware,
    AddressLimitMiddleware,
    SessionLookupMiddleware,
    run_check,
)
from sec_generative_search.api.middleware import (
    ContentSizeLimitMiddleware,
    CorrelationIdMiddleware,
    CrashMiddleware,
    OriginCheckMiddleware,
    SecurityHeadersMiddleware,
)
from sec_generative_search.api.routes.auth import router as auth_router
from sec_generative_search.api.routes.catalogue import router as catalogue_router
from sec_generative_search.api.routes.chats import router as chats_router
from sec_generative_search.api.routes.demo import router as demo_router
from sec_generative_search.api.routes.filings import router as filings_router
from sec_generative_search.api.routes.health import router as health_router
from sec_generative_search.api.routes.ingest import router as ingest_router
from sec_generative_search.api.routes.metrics import router as metrics_router
from sec_generative_search.api.routes.provider_health import router as provider_health_router
from sec_generative_search.api.routes.providers import router as providers_router
from sec_generative_search.api.routes.rag import router as rag_router
from sec_generative_search.api.routes.resources import router as resources_router
from sec_generative_search.api.routes.search import router as search_router
from sec_generative_search.api.routes.session import router as session_router
from sec_generative_search.api.routes.status import router as status_router
from sec_generative_search.api.routes.tokens import router as tokens_router
from sec_generative_search.api.routes.users import router as users_router
from sec_generative_search.api.tasks import TaskManager, run_retention_eviction_safe
from sec_generative_search.api.websocket import router as websocket_router
from sec_generative_search.config.settings import get_settings
from sec_generative_search.core.edgar_identity import InMemorySessionEdgarIdentityStore
from sec_generative_search.core.exceptions import (
    ConfigurationError,
    DatabaseError,
    DatabaseUnavailableError,
)
from sec_generative_search.core.logging import get_logger
from sec_generative_search.core.security import ChatHistoryMode
from sec_generative_search.core.types import EmbedderStamp
from sec_generative_search.core.vault_formats import load_recovery_public_key
from sec_generative_search.database import ChromaDBClient, FilingStore, MetadataRegistry
from sec_generative_search.database.chats import ChatStore
from sec_generative_search.database.column_keys import process_key_ring
from sec_generative_search.database.credentials import EncryptedCredentialStore
from sec_generative_search.database.machine_tokens import MachineTokenStore
from sec_generative_search.database.postgres import (
    API_POOL_SIZE,
    REQUEST_LIMITS,
    close_process_pool,
    process_pool,
)
from sec_generative_search.database.rate_counters import RateCounterStore
from sec_generative_search.database.sessions import SessionStore
from sec_generative_search.database.users import UserStore
from sec_generative_search.pipeline.fetch import FilingFetcher
from sec_generative_search.pipeline.orchestrator import PipelineOrchestrator
from sec_generative_search.providers.factory import build_embedder
from sec_generative_search.providers.registry import ProviderRegistry
from sec_generative_search.search import RetrievalService

__all__ = ["app", "create_app", "lifespan"]


logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------


async def _warm_embedder(embedder: object, model_name: str) -> None:
    """Load the embedder's model now, failing the boot if it cannot load.

    Duck-typed on ``warm_up`` (never ``isinstance``), mirroring the
    ``maybe_unload`` seam.  Settings already reject the flag for hosted
    embedders, so a hosted provider is never called at boot.  The load
    runs in a worker thread to keep the loop free.

    An operator who asked for readiness-before-traffic gets a refusal,
    not a silent fallback to the first-request download.  This module's
    log line and the raised message carry the model slug and exception
    *type* only — never the exception text.  The cause stays chained so
    the boot traceback keeps the loader's diagnosis (no request data
    exists at boot).
    """
    warm_up = getattr(embedder, "warm_up", None)
    if not callable(warm_up):
        return
    logger.info("Embedder warm-up: loading model=%s before accepting traffic", model_name)
    try:
        await asyncio.to_thread(warm_up)
    except Exception as exc:
        logger.error(
            "Embedder warm-up failed (model=%s): %s",
            model_name,
            type(exc).__name__,
        )
        raise ConfigurationError(
            "EMBEDDING_WARM_ON_BOOT=true but the embedding model could not be loaded.",
            details=(
                "Check HF_TOKEN (the default model is gated), outbound access to "
                "huggingface.co or a pre-populated HF_HOME cache, the "
                "[local-embeddings] extra, and — with EMBEDDING_DEVICE=cuda — that "
                "a usable GPU is visible to the process (NVIDIA driver + container "
                "toolkit, a CUDA torch build)."
            ),
        ) from exc


# How often old rate-limit windows and expired sessions are deleted.
_CLEAN_UP_SECONDS = 60


async def _clean_up(counters: RateCounterStore, sessions: SessionStore, chats: ChatStore) -> None:
    """Delete old rate-limit windows (D25), expired sessions (D8) and the chats of
    passwords that nobody remembered in time, once a minute.

    An outage skips a turn; the rows wait for the next one.
    """
    while True:
        await asyncio.sleep(_CLEAN_UP_SECONDS)
        try:
            await run_check(counters.clean_up)
            await run_check(sessions.delete_expired)
            await run_check(chats.delete_expired)
        except DatabaseError as exc:
            logger.warning("Old counters, sessions or chats were not deleted: %s", exc.details)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Boot every singleton, expose them on ``app.state``, and tear down.

    Order is load-bearing:

    0. The organisation's public recovery key, if one is configured.
    1. Embedder — fails early on missing admin env var; optionally
       warmed (``EMBEDDING_WARM_ON_BOOT``), failing the boot on error.
    2. ``EmbedderStamp`` from the registry — the storage seal.
    3. ``ChromaDBClient`` — opens (or creates) the sealed collection.
    3b. The process's PostgreSQL pool: refuses to start without ``DB_HOST``,
       when the server is unreachable, when the role is not the app role,
       or when the schema is not at this release's version.
    3c. The column-encryption key ring: refuses to start without the column
       master key file, or when it cannot open the stored data keys.
    4. ``MetadataRegistry`` — on the pool.
    5. ``FilingStore`` — coordinator over ChromaDB and the registry.
    6. ``RetrievalService`` — pre-built single-query primitive.
    7. ``SessionStore`` — server-side sessions, on the pool — with
       ``MachineTokenStore``, machines' access tokens, and
       ``RateCounterStore``, the rate-limit counters.
    8. ``EncryptedCredentialStore`` — optional, gated by settings.
    9. ``UserStore`` — the user tier, on the pool.
    10. ``ChatStore`` — the chat history, on the pool.
    """
    settings = get_settings()
    logger.info("SEC-GenerativeSearch API starting up (v%s)", __version__)

    # 0. The organisation's public recovery key, if configured: refuses to start on
    # a file that is not one, above all on a private key.
    recovery_key_file = settings.api.recovery_public_key_file
    recovery_public_key = (
        load_recovery_public_key(Path(recovery_key_file)) if recovery_key_file else None
    )

    # 1. Embedder — administrative selection, default-env resolver only.
    embedder = build_embedder(settings.embedding)

    # 1b. Optional warm-up (``EMBEDDING_WARM_ON_BOOT``, local-only).  Runs
    # before uvicorn binds, so a cold weight download finishes before the
    # startup probe can pass instead of stalling the first user request.
    if settings.embedding.warm_on_boot:
        await _warm_embedder(embedder, settings.embedding.model_name)

    # 2. Stamp via the registry — single source of truth for dimension.
    dimension = ProviderRegistry.get_dimension(
        settings.embedding.provider,
        settings.embedding.model_name,
    )
    stamp = EmbedderStamp(
        provider=settings.embedding.provider,
        model=settings.embedding.model_name,
        dimension=dimension,
    )

    # 3-5. Storage chain.
    chroma = ChromaDBClient(stamp)
    postgres = await asyncio.to_thread(
        process_pool,
        settings.database,
        application_name="sec-gs-api",
        max_size=API_POOL_SIZE,
        limits=REQUEST_LIMITS,
    )
    try:
        key_ring = await asyncio.to_thread(process_key_ring, postgres, settings.database)
    except BaseException:
        close_process_pool()
        raise
    registry = MetadataRegistry(postgres)
    filing_store = FilingStore(chroma, registry)

    # 6. Retrieval — pre-built; provider-neutral by design.
    retrieval_service = RetrievalService(embedder=embedder, chroma_client=chroma)

    # 7. Server-side sessions, on the pool (D2).
    session_store = SessionStore(registry)

    # 7. Machines' access tokens, on the pool (D45).
    machine_tokens = MachineTokenStore(registry)

    # 7a. The rate-limit counters, on the pool (D25).
    rate_counters = RateCounterStore(registry)

    # 7b. The EDGAR identity of each session, in memory until step 4 (D128).
    edgar_identity_store = InMemorySessionEdgarIdentityStore()

    # 8. Optional stored-credential store, column-encrypted under the key
    # ring opened above.
    encrypted_store: EncryptedCredentialStore | None = None
    if settings.database.persist_provider_credentials:
        try:
            encrypted_store = EncryptedCredentialStore(registry, key_ring=key_ring)
        except Exception:  # pragma: no cover - defensive log
            logger.exception(
                "Encrypted credential store failed to initialise — "
                "continuing without persistent credential tier."
            )
            encrypted_store = None

    # 9. UserStore.  The API has already refused to start without the
    # column master key; the store itself refuses on the
    # pepper-required-when-non-empty contract. When construction refuses
    # (users are enrolled but the pepper is unset), startup logs the
    # error and the API keeps running with the user tier off: every
    # user-tier route then answers 503 ``user_tier_disabled``.
    user_store: UserStore | None = None
    try:
        user_store = UserStore(registry, key_ring=key_ring)
    except DatabaseUnavailableError:
        # An outage now must not turn sign-in off until the next restart (D74).
        close_process_pool()
        raise
    except Exception:
        logger.exception(
            "UserStore failed to initialise — user-tier auth surface will not be available."
        )
        user_store = None

    # 10. Everybody's chat history, encrypted by their browsers (D10).
    chat_store = ChatStore(registry)

    # Background ingestion TaskManager. The fetcher / orchestrator chain
    # is built fresh per app — both are stateless apart from the
    # process-global ``edgar.set_identity`` mutation, which the manager
    # re-applies under its own lock before every EDGAR call cluster. The
    # embedder is the same singleton attached above, so a successful boot
    # here also proves the GPU/local-extras gating already passed.
    fetcher = FilingFetcher()
    pipeline_orchestrator = PipelineOrchestrator(embedder=embedder)
    task_manager = TaskManager(
        filing_store=filing_store,
        registry=registry,
        fetcher=fetcher,
        orchestrator=pipeline_orchestrator,
        # Thread the embedder reference through so the worker's
        # post-task cleanup and the lazy-eviction sweep can fire the
        # idle-unload hook. Hosted embedders no-op via duck-typing in
        # the manager, which keeps the optional local-embeddings
        # import path out of the app wiring.
        embedder=embedder,
    )
    # The running asyncio loop is what ``_push`` uses to bridge the sync
    # worker thread to the per-task message queue. Capture it once here;
    # ``set_event_loop`` is the only public seam for the bind.
    task_manager.set_event_loop(asyncio.get_running_loop())

    # Expose every singleton on ``app.state``.
    app.state.settings = settings
    app.state.embedder = embedder
    app.state.chroma = chroma
    app.state.postgres = postgres
    app.state.registry = registry
    app.state.filing_store = filing_store
    app.state.retrieval_service = retrieval_service
    app.state.session_store = session_store
    app.state.machine_tokens = machine_tokens
    app.state.rate_counters = rate_counters
    app.state.edgar_identity_store = edgar_identity_store
    app.state.encrypted_credential_store = encrypted_store
    app.state.user_store = user_store
    app.state.chat_store = chat_store
    app.state.recovery_public_key = recovery_public_key
    # Until step 3's settings hold the admin's choice (D134).
    app.state.chat_history_mode = ChatHistoryMode.PRIVATE
    app.state.task_manager = task_manager

    logger.info(
        "API ready: embedder=%s/%s, dim=%d, encrypted_store=%s, user_store=%s",
        stamp.provider,
        stamp.model,
        stamp.dimension,
        "yes" if encrypted_store is not None else "no",
        "yes" if user_store is not None else "no",
    )

    # One-shot startup retention sweep. Best-effort: a failure inside
    # the helper is logged and swallowed so a transient backend hiccup
    # never blocks the API from coming up. The helper short-circuits
    # when ``DB_RETENTION_MAX_AGE_DAYS=0`` (Scenario A default).
    run_retention_eviction_safe(
        filing_store,
        settings.database.retention_max_age_days,
        context_label="startup",
    )

    clean_up = asyncio.create_task(_clean_up(rate_counters, session_store, chat_store))
    try:
        yield
    finally:
        logger.info("SEC-GenerativeSearch API shutting down.")
        clean_up.cancel()
        with suppress(asyncio.CancelledError):
            await clean_up
        # Stop accepting new tasks and cancel any in-flight duration
        # timers before the registry connection closes.  Existing
        # daemon worker threads will reach their own teardown when the
        # interpreter exits — that is the documented behaviour.
        task_manager.shutdown()
        # Every store shares the process's pool; it closes once, here.
        close_process_pool()


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    """Build and configure the ASGI application.

    The factory is the single seam every entry point goes through —
    uvicorn, the test client, and downstream embedders that wrap the
    app.  Settings are resolved here, not in module-level code, so a
    test fixture that patches the environment before calling
    :func:`create_app` gets fresh wiring.
    """
    settings = get_settings()

    app = FastAPI(
        title="SEC-GenerativeSearch API",
        description=(
            "REST API for retrieval-augmented generation over SEC filings. "
            "Health, status, session, provider validation, and retrieval routes."
        ),
        version=__version__,
        # FastAPI adds its own schema and docs routes past the role gate, and the docs
        # pages load scripts from a CDN that our content policy refuses. The schema
        # has a route of its own below.
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
        # Rule A: every route's role, from the route policy table.
        dependencies=[Depends(enforce_route_role)],
    )

    install_error_handlers(app)

    # ------------------------------------------------------------------
    # Middleware stack — read top-to-bottom as outermost-to-innermost.
    # ASGI middleware is applied LIFO: the *last* ``add_middleware``
    # call is the *first* to see an inbound request. Every layer is
    # pure ASGI (no ``BaseHTTPMiddleware`` task-group / memory-stream
    # hop remains).
    #
    # The order is D25's: cheap refusals first, and each check before what it
    # protects (outer → inner):
    #
    #   1. CORSMiddleware            — answers a preflight without the app.
    #   2. CorrelationIdMiddleware   — binds the request ID before anything logs,
    #                                  so every refusal below carries it.
    #   3. SecurityHeadersMiddleware — on every response, refusals included; also
    #                                  the one-shot plain-HTTP warning.
    #      CrashMiddleware           — an unexpected exception becomes the
    #                                  generic 500 here, inside the two above.
    #   4. ContentSizeLimitMiddleware — costs nothing, so it comes first.
    #   5. AddressLimitMiddleware    — routes used before sign-in only.
    #   6. SessionLookupMiddleware   — who is signed in, or which machine's
    #                                  token this is, from PostgreSQL.
    #   7. OriginCheckMiddleware     — another site's request that changes data;
    #                                  it uses up nothing of the account's limits.
    #   8. AccountLimitMiddleware    — needs the account or token that 6 found.
    #
    # The role gate is a dependency of every route, after all of them.
    # ------------------------------------------------------------------
    limits = {
        "search": settings.api.rate_limit_search,
        "ingest": settings.api.rate_limit_ingest,
        "delete": settings.api.rate_limit_delete,
        "general": settings.api.rate_limit_general,
        "rag": settings.api.rate_limit_rag,
        "validate": settings.api.rate_limit_validate,
        "session": settings.api.rate_limit_session,
        "login": settings.api.rate_limit_login,
    }
    app.add_middleware(AccountLimitMiddleware, limits=limits)
    app.add_middleware(OriginCheckMiddleware)
    app.add_middleware(SessionLookupMiddleware)
    app.add_middleware(AddressLimitMiddleware, limits=limits)
    app.add_middleware(ContentSizeLimitMiddleware)
    app.add_middleware(CrashMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(CorrelationIdMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=[
            "Content-Type",
            "X-Edgar-Name",
            "X-Edgar-Email",
        ],
    )

    # ------------------------------------------------------------------
    # Routers
    # ------------------------------------------------------------------
    app.include_router(health_router, prefix="/api", tags=["meta"])
    app.include_router(status_router, prefix="/api/status", tags=["status"])
    app.include_router(session_router, prefix="/api", tags=["session"])
    app.include_router(auth_router, prefix="/api", tags=["auth"])
    app.include_router(users_router, prefix="/api/admin", tags=["admin-users"])
    app.include_router(tokens_router, prefix="/api/admin", tags=["admin-tokens"])
    app.include_router(demo_router, prefix="/api/admin", tags=["admin-demo"])
    app.include_router(providers_router, prefix="/api/providers", tags=["providers"])
    app.include_router(provider_health_router, prefix="/api/providers", tags=["providers"])
    app.include_router(catalogue_router, prefix="/api/providers", tags=["providers"])
    app.include_router(filings_router, prefix="/api/filings", tags=["filings"])
    app.include_router(search_router, prefix="/api/search", tags=["search"])
    app.include_router(rag_router, prefix="/api/rag", tags=["rag"])
    app.include_router(chats_router, prefix="/api/chats", tags=["chats"])
    app.include_router(ingest_router, prefix="/api/ingest", tags=["ingest"])
    app.include_router(resources_router, prefix="/api/resources", tags=["resources"])
    app.include_router(metrics_router, prefix="/api/metrics", tags=["metrics"])
    # WebSocket router is mounted at the root — the path itself
    # (``/ws/ingest/{task_id}``) carries the namespace.  Browser
    # ``WebSocket`` constructors cannot supply custom headers, so the
    # route owns its own origin + session + ownership handshake; the
    # HTTP middleware stack is bypassed for upgrades.
    app.include_router(websocket_router, tags=["ingest"])

    @app.get("/api/openapi.json", include_in_schema=False)
    def openapi_schema() -> JSONResponse:
        """The API's description, for admins (the route policy table)."""
        return JSONResponse(app.openapi())

    return app


# ---------------------------------------------------------------------------
# Module-level ASGI app (used by uvicorn and the FastAPI test client).
# Cheap at import time: only the FastAPI instance + middleware + routes
# are wired here; storage / embedder / credential-store construction
# happens inside ``lifespan`` when uvicorn enters the lifespan context.
# ---------------------------------------------------------------------------


app = create_app()
