"""Configuration management using Pydantic Settings v2.

Hierarchical settings pattern: each domain area is a separate nested
``BaseSettings`` subclass with its own ``env_prefix``.  The root
``Settings`` class composes them all and provides a singleton accessor.

Environment variable mapping (examples):
    EDGAR_IDENTITY_NAME     -> settings.edgar.identity_name
    EMBEDDING_MODEL_NAME    -> settings.embedding.model_name
    LLM_DEFAULT_PROVIDER    -> settings.llm.default_provider
    PROVIDER_TIMEOUT         -> settings.provider.timeout
    RAG_CONTEXT_TOKEN_BUDGET -> settings.rag.context_token_budget
    DB_ENCRYPTION_KEY       -> settings.database.encryption_key
    API_KEY                 -> settings.api.key

Defaults, environment prefixes, bounds and cross-checks come from the
settings catalogue (:mod:`config.settings_catalogue`, D108).  Each model's
last validator, ``_validate_from_catalogue``, validates it from there; the
validators left here resolve values (secret files, profile defaults, empty
strings) or check form (paths, URLs, the CORS wildcard).
"""

import os
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from sec_generative_search.config import settings_catalogue as cat
from sec_generative_search.config.settings_catalogue import provider_key, validate_section
from sec_generative_search.core.types import DeploymentProfile

# Load .env into os.environ BEFORE nested BaseSettings classes are
# instantiated as default values in the Settings class body.  Without
# this, EdgarSettings() (which has required fields and no defaults)
# fails because it only searches os.environ — it has no env_file of
# its own.
load_dotenv()


class EdgarSettings(BaseSettings):
    """SEC EDGAR API credentials.

    In web deployments (Scenarios B/C) where ``EDGAR_SESSION_REQUIRED=true``,
    ``identity_name`` and ``identity_email`` may be unset — each user provides
    their own credentials per session via HTTP headers.  The CLI still requires
    them.

    EDGAR rate limiting is handled by edgartools internally (``pyrate_limiter``
    token bucket at 9 req/s by default, configurable via the
    ``EDGAR_RATE_LIMIT_PER_SEC`` env var that edgartools reads directly).
    """

    identity_name: str | None = cat.EDGAR_IDENTITY_NAME.default
    identity_email: str | None = cat.EDGAR_IDENTITY_EMAIL.default

    model_config = SettingsConfigDict(
        env_prefix=cat.SECTION_PREFIX["edgar"], hide_input_in_errors=True
    )

    @model_validator(mode="after")
    def _validate_from_catalogue(self) -> "EdgarSettings":
        """Bounds and cross-checks from the settings catalogue; the last validator."""
        validate_section("edgar", self)
        return self


class EmbeddingSettings(BaseSettings):
    """Embedding model configuration.

    ``provider`` selects the embedding backend; the catalogue checks it
    against :class:`~sec_generative_search.providers.registry.ProviderRegistry`
    so typos surface at settings load rather than at first embed call.  The
    local-only knobs (``device``, ``batch_size``, ``idle_timeout_minutes``,
    ``warm_on_boot``) have no meaning for hosted providers; the catalogue's
    ``embedding-local-only-knobs`` cross-check refuses non-default values
    whenever ``provider != "local"``.

    Credentials never live here — :mod:`sec_generative_search.providers.factory`
    resolves them at construction time via an injected ``api_key_resolver``.
    """

    provider: str = cat.EMBEDDING_PROVIDER.default
    model_name: str = cat.EMBEDDING_MODEL_NAME.default
    device: str = cat.EMBEDDING_DEVICE.default  # "cuda", "cpu", or "auto"
    batch_size: int = cat.EMBEDDING_BATCH_SIZE.default
    # 0 = disabled; auto-unload model after idle
    idle_timeout_minutes: int = cat.EMBEDDING_IDLE_TIMEOUT_MINUTES.default
    # Load the local model inside the API lifespan, before the server binds,
    # so a cold download happens before the startup probe passes rather than
    # inside the first user request.  Fail-fast on error.  Local-only.
    warm_on_boot: bool = cat.EMBEDDING_WARM_ON_BOOT.default

    model_config = SettingsConfigDict(
        env_prefix=cat.SECTION_PREFIX["embedding"], hide_input_in_errors=True
    )

    @model_validator(mode="after")
    def _validate_from_catalogue(self) -> "EmbeddingSettings":
        """Bounds and cross-checks from the settings catalogue; the last validator."""
        validate_section("embedding", self)
        return self


class ChunkingSettings(BaseSettings):
    """Text chunking configuration.

    ``token_limit`` is the target chunk size; ``tolerance`` is the
    bidirectional (``±``) band around that target inside which the
    chunker is free to cut at a sentence boundary.  Concretely, chunks
    are expected to land in ``[token_limit - tolerance,
    token_limit + tolerance]`` whenever the sentence structure permits;
    the active-centring cut in :class:`TextChunker` prefers boundaries
    near ``token_limit`` rather than dragging on to the upper edge.
    """

    token_limit: int = cat.CHUNKING_TOKEN_LIMIT.default
    tolerance: int = cat.CHUNKING_TOLERANCE.default

    model_config = SettingsConfigDict(
        env_prefix=cat.SECTION_PREFIX["chunking"], hide_input_in_errors=True
    )

    @model_validator(mode="after")
    def _validate_from_catalogue(self) -> "ChunkingSettings":
        """Bounds and cross-checks from the settings catalogue; the last validator."""
        validate_section("chunking", self)
        return self


def resolve_secret_from_value_or_file(
    value: str | None,
    file_path: str | None,
    *,
    value_env_name: str,
    file_env_name: str,
) -> str | None:
    """Resolve a secret from a direct value or a file path.

    Enforces mutual exclusion between the two sources and validates the
    file when ``file_path`` is used. Returns the resolved secret, or
    ``None`` if neither source is set. The env-var names are passed
    explicitly so error messages name the operator-facing knob rather
    than the internal field.

    This is the single canonical secret-file resolver. Besides the
    encryption key and auth pepper wrappers below, it backs the
    admin-default provider-key ``*_FILE`` indirection consumed by
    :func:`sec_generative_search.providers.factory.default_api_key_resolver`,
    so a Secret-Manager file mount works for provider keys exactly as it
    does for the SQLCipher key and the pepper.
    """
    if value and file_path:
        raise ValueError(
            f"{value_env_name} and {file_env_name} are mutually exclusive. Set only one."
        )

    if value:
        return value

    if file_path:
        path = Path(file_path)
        # The messages name the variable, never the path (SV-F12).
        if not path.exists():
            raise ValueError(f"{file_env_name} names a file that does not exist.")
        if not path.is_file():
            raise ValueError(f"{file_env_name} names a path that is not a file.")
        content = path.read_text().strip()
        if not content:
            raise ValueError(f"{file_env_name} names an empty file.")
        return content

    return None


def resolve_encryption_key_from_values(key: str | None, key_file: str | None) -> str | None:
    """Resolve an encryption key from a direct value or file path.

    Enforces mutual exclusion between the two sources and validates the
    file when ``key_file`` is used. Returns the resolved key string, or
    ``None`` if neither source is set.

    Used by both ``DatabaseSettings`` (Pydantic validation) and
    ``MetadataRegistry`` (runtime resolution without re-instantiating
    settings).
    """
    return resolve_secret_from_value_or_file(
        key,
        key_file,
        value_env_name="DB_ENCRYPTION_KEY",
        file_env_name="DB_ENCRYPTION_KEY_FILE",
    )


def resolve_runtime_encryption_key(default_key: str | None) -> str | None:
    """Resolve the current SQLCipher key from env vars without revalidating paths.

    MetadataRegistry supports tests that override database paths with temporary
    directories outside the project root. Re-instantiating DatabaseSettings()
    would re-run path validation and fail those tests. For the registry we only
    need the encryption key fields, so resolve them directly from the current
    process environment and fall back to the already-loaded settings value.
    """
    env_key = os.environ.get("DB_ENCRYPTION_KEY")
    env_key_file = os.environ.get("DB_ENCRYPTION_KEY_FILE")

    # If either env var is set, resolve from them (ignoring default_key).
    if env_key or env_key_file:
        return resolve_encryption_key_from_values(env_key, env_key_file)

    return default_key


def read_provider_default_key(provider: str) -> str | None:
    """Read the provider's admin-default credential from the environment.

    The variable comes from the catalogue's ``PROVIDER_KEYS``; an unknown
    provider has none and returns ``None``.  The inline ``{KEY}`` and the
    ``{KEY}_FILE`` path are mutually exclusive, and an empty string counts as
    unset, so a blank ``OPENAI_API_KEY=`` never enables a zero-length
    credential.  :func:`providers.factory.default_api_key_resolver` delegates
    here.
    """
    entry = provider_key(provider)
    if entry is None:
        return None
    return resolve_secret_from_value_or_file(
        os.environ.get(entry.key) or None,
        os.environ.get(entry.file_key) or None,
        value_env_name=entry.key,
        file_env_name=entry.file_key,
    )


def resolve_auth_pepper_from_values(
    pepper: str | None,
    pepper_file: str | None,
) -> str | None:
    """Resolve the HMAC auth pepper from a direct value or file path.

    Mirrors :func:`resolve_encryption_key_from_values` byte-for-byte —
    the pepper for ``auth_hash`` shares the deployment story of the
    SQLCipher key: an env-var inline in Scenario A, a file mount in
    Scenario B/C secrets managers. The two sources are mutually
    exclusive.

    Returns ``None`` when neither source is set; the runtime caller
    (``UserStore`` construction) is responsible for refusing to operate
    a non-empty ``users`` table with a missing pepper.
    """
    return resolve_secret_from_value_or_file(
        pepper,
        pepper_file,
        value_env_name="API_AUTH_PEPPER",
        file_env_name="API_AUTH_PEPPER_FILE",
    )


_DEPLOYMENT_PROFILE_DEFAULTS: dict[str, tuple[int, int]] = {
    DeploymentProfile.LOCAL.value: (2500, 0),
    DeploymentProfile.TEAM.value: (10000, 90),
    DeploymentProfile.CLOUD.value: (10000, 30),
}
"""Profile → (max_filings, retention_max_age_days) defaults.

Local matches the historical static defaults (2500 filings, no
time-based eviction) so an existing operator who never sets
``DB_DEPLOYMENT_PROFILE`` sees zero behavioural change.  Team and cloud
ship eviction enabled by default — operators who want eviction off can
override with ``DB_RETENTION_MAX_AGE_DAYS=0``.  Both knobs are
individually overridable; the profile only fills *unset* fields.
"""


_DEPLOYMENT_PROFILE_PERSIST_CREDENTIALS: dict[str, bool] = {
    DeploymentProfile.LOCAL.value: False,
    DeploymentProfile.TEAM.value: True,
    DeploymentProfile.CLOUD.value: True,
}
"""Profile → default for ``persist_provider_credentials``.

Local profile defaults to *off* — single-user dev rarely benefits from
the encrypted credential table and most local installs do not configure
SQLCipher.  Team / cloud default to *on* because the table is the
ergonomic seam that lets returning users avoid re-entering keys; both
profiles already require SQLCipher for the rest of the metadata
registry, so the requirement adds no new operational burden.

Persistence enabled without SQLCipher is rejected at settings load (see
``DatabaseSettings._validate_credential_persistence``) — the contract is
that a stored provider key is *always* encrypted at rest.
"""


class DatabaseSettings(BaseSettings):
    """Database configuration.

    ``deployment_profile`` selects between local / team / cloud
    presets that drive the default ceilings on filing count and
    retention age.  Explicit env vars (``DB_MAX_FILINGS``,
    ``DB_RETENTION_MAX_AGE_DAYS``) always win — the profile only
    fills in fields the operator did not set.
    """

    # Profile names are checked by the catalogue (case preserved verbatim).
    deployment_profile: str = cat.DB_DEPLOYMENT_PROFILE.default
    chroma_path: str = cat.DB_CHROMA_PATH.default
    metadata_db_path: str = cat.DB_METADATA_DB_PATH.default

    # PostgreSQL, read by :func:`database.postgres.open_pool`.  No host = no
    # connection.  ``role`` is the app role, which reads and writes rows only.
    # The password has no value field: its file is read when the pool opens.
    host: str | None = cat.DB_HOST.default
    port: int = cat.DB_PORT.default
    name: str = cat.DB_NAME.default
    role: str = cat.DB_ROLE.default
    password_file: str | None = cat.DB_PASSWORD_FILE.default

    max_filings: int = cat.DB_MAX_FILINGS.default

    # Time-based retention.  ``0`` disables eviction; the value is the
    # ``ingested_at`` cutoff applied by ``MetadataRegistry.list_expired_filings``
    # and ``FilingStore.evict_expired``.  Defaults are profile-driven; see
    # ``_DEPLOYMENT_PROFILE_DEFAULTS``.  The catalogue refuses a negative
    # value, which would invert the WHERE clause and delete recent filings.
    retention_max_age_days: int = cat.DB_RETENTION_MAX_AGE_DAYS.default

    # SQLCipher encryption key; unset = plain sqlite3 (local dev).
    encryption_key: str | None = cat.DB_ENCRYPTION_KEY.default

    # Path to a file containing the SQLCipher encryption key (e.g. Docker
    # secrets at ``/run/secrets/db_encryption_key``). Mutually exclusive with
    # ``encryption_key``. Preferred in production — file contents are not
    # visible in ``/proc/<pid>/environ``.
    encryption_key_file: str | None = cat.DB_ENCRYPTION_KEY_FILE.default

    # Task history privacy settings.
    # 0 = keep indefinitely
    task_history_retention_days: int = cat.DB_TASK_HISTORY_RETENTION_DAYS.default
    task_history_persist_tickers: bool = cat.DB_TASK_HISTORY_PERSIST_TICKERS.default

    # Provider-credential persistence.
    #
    # When ``True``, ``EncryptedCredentialStore`` may persist user-supplied
    # provider API keys into the SQLCipher-encrypted ``provider_credentials``
    # table.  When ``False``, the encrypted store refuses to construct and
    # the resolver chain falls back to in-memory + admin-env only.  The
    # default is profile-driven (local=False, team/cloud=True).  Persistence
    # without SQLCipher is rejected at load by the catalogue's
    # ``persisted-credentials-need-sqlcipher`` cross-check — a stored
    # provider key must always be encrypted at rest.
    persist_provider_credentials: bool | None = cat.DB_PERSIST_PROVIDER_CREDENTIALS.default

    model_config = SettingsConfigDict(
        env_prefix=cat.SECTION_PREFIX["database"], hide_input_in_errors=True
    )

    @model_validator(mode="after")
    def _apply_profile_defaults(self) -> "DatabaseSettings":
        """Fill ``max_filings`` / ``retention_max_age_days`` from the profile.

        Runs only against fields the operator did not set explicitly
        (probed via ``model_fields_set``).  Pydantic-settings includes
        env-var sourced values in that set, so an explicit
        ``DB_MAX_FILINGS=20000`` always wins over the profile baseline.

        Local profile preserves the historical static defaults; the
        method is a no-op for ``LOCAL`` operators who never opt in.
        """
        defaults = _DEPLOYMENT_PROFILE_DEFAULTS.get(self.deployment_profile)
        if defaults is None:
            # An unknown profile: the catalogue validator, which runs last,
            # refuses it.  Also defensive against future enum additions
            # without table updates.
            return self

        default_max, default_retention = defaults
        if "max_filings" not in self.model_fields_set:
            self.max_filings = default_max
        if "retention_max_age_days" not in self.model_fields_set:
            self.retention_max_age_days = default_retention

        # Credential-persistence default is also profile-driven.  ``None``
        # is the sentinel for "operator did not set it" — Pydantic's
        # ``model_fields_set`` treats env-supplied values as set, so the
        # ``None`` check covers both "absent from env" and "absent from
        # constructor kwargs".  An explicit ``DB_PERSIST_PROVIDER_CREDENTIALS=true``
        # always wins.
        if self.persist_provider_credentials is None:
            self.persist_provider_credentials = _DEPLOYMENT_PROFILE_PERSIST_CREDENTIALS.get(
                self.deployment_profile, False
            )
        return self

    @model_validator(mode="after")
    def _resolve_encryption_key(self) -> "DatabaseSettings":
        """Resolve ``encryption_key`` from ``encryption_key_file`` if set.

        Delegates to :func:`resolve_encryption_key_from_values` for the
        actual validation and file reading. See that function's docstring
        for the mutual-exclusion and file-validation rules.
        """
        self.encryption_key = resolve_encryption_key_from_values(
            self.encryption_key, self.encryption_key_file
        )
        return self

    @model_validator(mode="after")
    def _validate_paths(self) -> "DatabaseSettings":
        """Validate that database paths resolve within the working directory.

        Prevents path traversal attacks where an attacker controls environment
        variables (e.g. ``DB_METADATA_DB_PATH=../../sensitive/data.sqlite``)
        to write files outside the project directory.

        Checks:
        - Resolved path must be relative to ``Path.cwd()``.
        - No symlinks in any lexical parent directory.  The walk is
          intentionally done over the *lexical* (non-resolved) path — a
          post-``resolve()`` walk never sees symlinks because they have
          already been followed, which would silently pass a symlink
          whose target happens to live inside cwd.
        """
        base_dir = Path.cwd().resolve()
        for field_name in ("chroma_path", "metadata_db_path"):
            raw_value = getattr(self, field_name)
            lexical = Path(raw_value).absolute()
            resolved = Path(raw_value).resolve()
            # The messages name the variable, never a path (SV-F12).
            env_name = f"{cat.SECTION_PREFIX['database']}{field_name.upper()}"

            # Check the resolved path stays within the working directory.
            if not resolved.is_relative_to(base_dir):
                raise ValueError(
                    f"{env_name} resolves outside the project directory. "
                    f"Use a relative path within the project directory."
                )

            # Walk up the lexical path and refuse if any existing parent
            # is a symlink.  Stops at cwd once it is reached.
            check = lexical
            while check != check.parent:  # stop at filesystem root
                if check.exists() and check.is_symlink():
                    raise ValueError(
                        f"{env_name} passes through a symlink. Symlinks are "
                        f"not permitted in database paths for security."
                    )
                if check == base_dir:
                    break
                check = check.parent

        return self

    @model_validator(mode="after")
    def _validate_from_catalogue(self) -> "DatabaseSettings":
        """Bounds and cross-checks from the settings catalogue; the last validator.

        Last, so the ``persisted-credentials-need-sqlcipher`` cross-check
        sees the key that :meth:`_resolve_encryption_key` read from
        ``DB_ENCRYPTION_KEY_FILE``: an operator who uses the file form is
        not falsely refused.
        """
        validate_section("database", self)
        return self


class LLMSettings(BaseSettings):
    """LLM model selection and generation defaults.

    These control which model is used and how it generates responses.
    Provider-level network policy (timeouts, retries) lives in
    ``ProviderSettings``; this class covers model behaviour.  The sampling
    temperature is not a setting: ``GenerationRequest.temperature`` (0.1)
    is the single source (an ``LLM_TEMPERATURE`` field existed but nothing
    read it — F35).
    """

    # provider key registered in ProviderRegistry
    default_provider: str = cat.LLM_DEFAULT_PROVIDER.default
    # None = use the provider's own default
    default_model: str | None = cat.LLM_DEFAULT_MODEL.default
    max_output_tokens: int = cat.LLM_MAX_OUTPUT_TOKENS.default

    model_config = SettingsConfigDict(
        env_prefix=cat.SECTION_PREFIX["llm"], hide_input_in_errors=True
    )

    @model_validator(mode="after")
    def _validate_from_catalogue(self) -> "LLMSettings":
        """Bounds and cross-checks from the settings catalogue; the last validator."""
        validate_section("llm", self)
        return self


class LocalLLMSettings(BaseSettings):
    """Self-hosted (local) LLM endpoint configuration.

    Backs the ``local_llm`` provider — a model server the operator runs
    themselves (Ollama by default, or llama.cpp-server / vLLM / LM Studio)
    that speaks the OpenAI Chat Completions wire protocol.  Unlike the
    hosted vendors, the endpoint URL is operator-owned infrastructure, so
    it is a *deployment* setting rather than a per-request / per-user one:
    it is read from here at provider construction, never through the
    credential resolver chain.

    Host policy (the load-bearing security control):

    - ``base_url`` scheme must be ``http`` or ``https``.  Plain ``http`` is
      deliberately permitted because a loopback endpoint carries no TLS and
      needs none — the traffic never leaves the host.
    - The host must be loopback (``127.0.0.0/8``, ``::1``, or the literal
      ``localhost``) unless ``allow_non_local`` is set.  Pointing the
      provider at a private IP, a hostname, or a public IP — anywhere the
      prompt (Tier-3 data) would leave the machine — is an explicit,
      operator-acknowledged decision guarded by
      ``LOCAL_LLM_ALLOW_NON_LOCAL=true``.

    Validation runs at settings load so a misconfiguration fails fast,
    before the app can serve a request against an unintended endpoint.  The
    form check (scheme, host present) is :meth:`_validate_base_url_form`;
    the loopback rule is the catalogue's
    ``local-llm-loopback-unless-opted-in`` cross-check.  The provider
    additionally re-reads these settings standalone at construction and
    fails *closed* to the loopback default, so even a torn-down config never
    silently sends the prompt off-box.
    """

    base_url: str = cat.LOCAL_LLM_BASE_URL.default
    default_model: str = cat.LOCAL_LLM_DEFAULT_MODEL.default
    allow_non_local: bool = cat.LOCAL_LLM_ALLOW_NON_LOCAL.default

    model_config = SettingsConfigDict(
        env_prefix=cat.SECTION_PREFIX["local_llm"], hide_input_in_errors=True
    )

    @model_validator(mode="after")
    def _validate_base_url_form(self) -> "LocalLLMSettings":
        """Require an ``http(s)`` scheme and a host on ``base_url``.

        The opt-in never relaxes this: it relaxes the host policy only,
        which the catalogue's loopback cross-check applies afterwards.  The
        messages never echo the URL, which can carry ``user:password@``
        (SV-F12).
        """
        parsed = urlparse(self.base_url)
        scheme = parsed.scheme.lower()
        if scheme not in ("http", "https"):
            raise ValueError("LOCAL_LLM_BASE_URL must use the http or https scheme.")
        host = parsed.hostname
        if not host:
            raise ValueError("LOCAL_LLM_BASE_URL must include a host.")
        return self

    @model_validator(mode="after")
    def _validate_from_catalogue(self) -> "LocalLLMSettings":
        """Bounds and cross-checks from the settings catalogue; the last validator."""
        validate_section("local_llm", self)
        return self


class ProviderSettings(BaseSettings):
    """Provider-level network and resilience policy.

    Applies to every hosted LLM/embedding SDK client (OpenAI, Anthropic,
    Gemini, the OpenAI-wire vendors, ``local_llm``).  ``providers/
    network_policy.py`` turns ``timeout`` / ``max_retries`` /
    ``retry_backoff_base`` into each client's SDK timeout and
    :class:`RetryPolicy`; the circuit-breaker knobs feed the passive health
    registry.  Every knob is bounded at load by the catalogue (fail-closed):
    a request thread waits up to ``timeout`` per attempt, so these bounds
    are also the ceiling on how long one call can hold an API worker thread.
    """

    # seconds per SDK attempt (1..300)
    timeout: int = cat.PROVIDER_TIMEOUT.default
    # Retries for embedders (shared by ingest and search).  Request-scoped
    # LLM calls and validation probes are capped at one retry
    # (INTERACTIVE_RETRY_POLICY): this knob can lower that, never raise it.
    max_retries: int = cat.PROVIDER_MAX_RETRIES.default  # 0..10
    # exponential backoff base (1.0..10.0)
    retry_backoff_base: float = cat.PROVIDER_RETRY_BACKOFF_BASE.default
    # consecutive failures before circuit opens
    circuit_breaker_threshold: int = cat.PROVIDER_CIRCUIT_BREAKER_THRESHOLD.default
    # seconds before half-open retry
    circuit_breaker_reset: int = cat.PROVIDER_CIRCUIT_BREAKER_RESET.default

    # --- Opt-in model-catalogue refresh seam ----------------------------
    #
    # Which built-in upstream source the refresh trigger fetches from.  The
    # refresh is never in the request path; it is driven by an explicit
    # operator trigger (CLI / admin route / external scheduler).
    # models_dev | litellm
    catalogue_refresh_source: str = cat.PROVIDER_CATALOGUE_REFRESH_SOURCE.default

    # Optional operator override of the source's pinned default URL.  Must be
    # https:// (re-checked at fetch time).  ``None`` = use the built-in pin.
    catalogue_refresh_url: str | None = cat.PROVIDER_CATALOGUE_REFRESH_URL.default

    # Where the additive, validated catalogue overlay is written.  Lives in
    # the data volume alongside the ChromaDB / SQLite stores; constrained to
    # the project directory (no traversal, no parent symlink) just like the
    # database paths.
    catalogue_overlay_path: str = cat.PROVIDER_CATALOGUE_OVERLAY_PATH.default

    model_config = SettingsConfigDict(
        env_prefix=cat.SECTION_PREFIX["provider"], hide_input_in_errors=True
    )

    @field_validator("catalogue_refresh_url")
    @classmethod
    def _validate_catalogue_url(cls, value: str | None) -> str | None:
        """Require any operator-supplied refresh URL to be https://.

        Defence in depth — :func:`providers.refresh.fetch_json` re-checks the
        scheme, but failing here surfaces a misconfiguration at load rather
        than only when a refresh is first triggered.
        """
        if value is None:
            return None
        if not value.lower().startswith("https://"):
            raise ValueError("PROVIDER_CATALOGUE_REFRESH_URL must be an https:// URL.")
        return value

    @model_validator(mode="after")
    def _validate_overlay_path(self) -> "ProviderSettings":
        """Constrain the overlay path to the project directory.

        Mirrors ``DatabaseSettings._validate_paths``: the resolved path must
        stay within ``cwd`` and no lexical parent may be a symlink, so an
        attacker-controlled env var cannot redirect the overlay write outside
        the data volume.  The walk is over the *lexical* path on purpose — a
        post-``resolve()`` walk would have already followed any symlink.
        """
        base_dir = Path.cwd().resolve()
        raw_value = self.catalogue_overlay_path
        lexical = Path(raw_value).absolute()
        resolved = Path(raw_value).resolve()

        # The messages name the variable, never a path (SV-F12).
        if not resolved.is_relative_to(base_dir):
            raise ValueError(
                "PROVIDER_CATALOGUE_OVERLAY_PATH resolves outside the project "
                "directory. Use a relative path within the project directory."
            )

        check = lexical
        while check != check.parent:
            if check.exists() and check.is_symlink():
                raise ValueError(
                    "PROVIDER_CATALOGUE_OVERLAY_PATH passes through a symlink. "
                    "Symlinks are not permitted for security."
                )
            if check == base_dir:
                break
            check = check.parent
        return self

    @model_validator(mode="after")
    def _validate_from_catalogue(self) -> "ProviderSettings":
        """Bounds and cross-checks from the settings catalogue; the last validator."""
        validate_section("provider", self)
        return self


class RAGSettings(BaseSettings):
    """RAG orchestration configuration.

    Controls how retrieval results are assembled into a prompt context
    and how the generation pipeline behaves.  ``SearchSettings`` covers
    the vector-search layer; this class covers the generation layer
    on top of it.
    """

    # max tokens allocated to retrieved context
    context_token_budget: int = cat.RAG_CONTEXT_TOKEN_BUDGET.default
    # refuse when context is insufficient
    refusal_enabled: bool = cat.RAG_REFUSAL_ENABLED.default
    # Sentence-level overlap between adjacent chunks (≈ 15 % of the
    # 1000-token default chunk size).  Carries the last whole sentence
    # of the previous chunk into the next so referent words like
    # "the Company" / "such filing" survive embedding boundaries.  See
    # :meth:`TextChunker._tail_for_overlap` for the boundary policy.
    chunk_overlap_tokens: int = cat.RAG_CHUNK_OVERLAP_TOKENS.default
    # session-scoped conversation memory (off by default)
    chat_history_enabled: bool = cat.RAG_CHAT_HISTORY_ENABLED.default
    # max turns retained in session memory
    chat_history_max_turns: int = cat.RAG_CHAT_HISTORY_MAX_TURNS.default

    # Operator override for the conversation-history slice of the four-way
    # context budget.  ``0`` means "use the default fraction of total
    # context window (15%)" — see :class:`ContextBudget` in
    # :mod:`sec_generative_search.rag.context`.  The catalogue refuses a
    # negative value, which would over-allocate the other slices.
    history_token_budget: int = cat.RAG_HISTORY_TOKEN_BUDGET.default

    # BCP-47 code (e.g. ``"en"``, ``"tr"``) or ``"auto"``.  ``"auto"``
    # makes the orchestrator answer in whatever language the
    # query-understanding step detected; an explicit BCP-47 code locks
    # the output language regardless of the input language.  Operators
    # set this once per deployment.
    output_language: str = cat.RAG_OUTPUT_LANGUAGE.default

    model_config = SettingsConfigDict(
        env_prefix=cat.SECTION_PREFIX["rag"], hide_input_in_errors=True
    )

    @model_validator(mode="after")
    def _validate_from_catalogue(self) -> "RAGSettings":
        """Bounds and cross-checks from the settings catalogue; the last validator."""
        validate_section("rag", self)
        return self


class SearchSettings(BaseSettings):
    """Vector search configuration (retrieval layer)."""

    top_k: int = cat.SEARCH_TOP_K.default
    min_similarity: float = cat.SEARCH_MIN_SIMILARITY.default

    # Diversity caps bound how many chunks sharing a ``section_path`` /
    # ``accession_number`` may appear in one result set, so a single
    # verbose section or filing cannot crowd out corpus coverage.
    # ``0`` disables a cap. These are the operator *defaults*;
    # :meth:`RetrievalService.retrieve` accepts a per-call override and
    # the ``POST /api/search`` wire re-bounds the untrusted per-request
    # value at ``<= 50``.  The catalogue refuses a negative cap.
    max_per_section: int = cat.SEARCH_MAX_PER_SECTION.default
    max_per_filing: int = cat.SEARCH_MAX_PER_FILING.default

    # Rerank over-fetch multiplier: when a reranker is bound, retrieval
    # fetches ``top_k * factor`` candidates so the reranker has a pool
    # to re-order, then slices back to ``top_k``. ``1`` disables
    # over-fetch. Inert until a concrete reranker is wired — no
    # reranker ships today — so this knob is forward-looking but
    # validated now (the catalogue refuses a factor below 1) so a
    # deployment can pre-set it.
    rerank_over_fetch_factor: int = cat.SEARCH_RERANK_OVER_FETCH_FACTOR.default

    model_config = SettingsConfigDict(
        env_prefix=cat.SECTION_PREFIX["search"], hide_input_in_errors=True
    )

    @model_validator(mode="after")
    def _validate_from_catalogue(self) -> "SearchSettings":
        """Bounds and cross-checks from the settings catalogue; the last validator."""
        validate_section("search", self)
        return self


class ApiSettings(BaseSettings):
    """API server configuration.

    The bind address and port are uvicorn's (``--host`` / ``--port`` on the
    command line, as ``Dockerfile.api`` passes them), not settings.
    """

    cors_origins: list[str] = list(cat.API_CORS_ORIGINS.default)
    key: str | None = cat.API_KEY.default  # API key; None = auth disabled (local dev)

    # Rate limiting (requests per minute; 0 = disabled)
    rate_limit_search: int = cat.API_RATE_LIMIT_SEARCH.default
    rate_limit_ingest: int = cat.API_RATE_LIMIT_INGEST.default
    rate_limit_delete: int = cat.API_RATE_LIMIT_DELETE.default
    rate_limit_general: int = cat.API_RATE_LIMIT_GENERAL.default
    rate_limit_rag: int = cat.API_RATE_LIMIT_RAG.default
    # Provider-validation rate limits: per-IP and per-session_id are
    # separate sliding windows, and both must allow.
    rate_limit_validate: int = cat.API_RATE_LIMIT_VALIDATE.default
    rate_limit_validate_per_session: int = cat.API_RATE_LIMIT_VALIDATE_PER_SESSION.default
    rate_limit_session: int = cat.API_RATE_LIMIT_SESSION.default
    # User-tier login rate limits. Same pattern as ``validate``:
    # per-IP + per-username sliding windows; both must allow the
    # request. ``login`` floors are aggressively low because the route
    # is the brute-force surface; tune higher only in closed-network
    # deployments. ``0`` disables (Scenario A).
    rate_limit_login: int = cat.API_RATE_LIMIT_LOGIN.default
    rate_limit_login_per_username: int = cat.API_RATE_LIMIT_LOGIN_PER_USERNAME.default

    # Admin key for destructive operations; unset = unrestricted (Scenario A).
    admin_key: str | None = cat.API_ADMIN_KEY.default

    # HMAC pepper for the ``auth_hash`` column. Mutually exclusive with
    # ``auth_pepper_file``. Settings load coerces empty string to
    # ``None`` (same pattern as the API keys); the runtime ``UserStore``
    # refuses to operate a non-empty ``users`` table when both sources
    # are unset. The pepper turns a leaked ``auth_hash`` column into a
    # useless artefact for offline attack — without the
    # pepper, ``HMAC(pepper, auth_proof)`` collapses to ``SHA256``-shaped
    # output an attacker could brute-force from a stolen DB.
    auth_pepper: str | None = cat.API_AUTH_PEPPER.default
    auth_pepper_file: str | None = cat.API_AUTH_PEPPER_FILE.default

    # Per-session EDGAR credentials requirement.
    edgar_session_required: bool = cat.API_EDGAR_SESSION_REQUIRED.default

    # Sliding TTL for the server-minted ``session_id`` cookie.  Mirrors
    # the in-memory credential-store default; lowering this reduces the
    # window in which a stolen cookie can resolve user-supplied keys.
    session_ttl_seconds: int = cat.API_SESSION_TTL_SECONDS.default  # one hour

    # Demo mode — FIFO eviction, nightly reset banner, "clear all" disabled.
    demo_mode: bool = cat.API_DEMO_MODE.default
    demo_eviction_buffer: int = cat.API_DEMO_EVICTION_BUFFER.default

    # Bearer token for ``POST /api/admin/demo-reset`` (F27): the scheduled
    # demo-corpus reset runs INSIDE the API — the single writer of the
    # SQLite / ChromaDB files — instead of a second process on the shared
    # volume.  Deliberately not ``API_KEY`` / ``API_ADMIN_KEY``: the caller
    # (Cloud Scheduler) must hold a secret that can do nothing but this reset.
    # Mutually exclusive with ``demo_reset_token_file``; only valid with
    # ``demo_mode`` (the catalogue refuses it otherwise).  Unset = the route answers
    # 401 to everyone.
    demo_reset_token: str | None = cat.API_DEMO_RESET_TOKEN.default
    demo_reset_token_file: str | None = cat.API_DEMO_RESET_TOKEN_FILE.default

    # Task queue size (maximum concurrent + pending ingest tasks).
    max_task_queue_size: int = cat.API_MAX_TASK_QUEUE_SIZE.default

    # Abuse prevention caps (0 = unlimited/disabled).
    max_tickers_per_request: int = cat.API_MAX_TICKERS_PER_REQUEST.default
    max_filings_per_request: int = cat.API_MAX_FILINGS_PER_REQUEST.default
    max_task_duration_minutes: int = cat.API_MAX_TASK_DURATION_MINUTES.default

    @field_validator("key", "admin_key", "auth_pepper", "demo_reset_token", mode="before")
    @classmethod
    def _empty_str_to_none(cls, v: str | None) -> str | None:
        return v or None

    @model_validator(mode="after")
    def _reject_wildcard_cors_origin(self) -> "ApiSettings":
        """Refuse a wildcard entry in ``cors_origins``.

        Starlette's ``CORSMiddleware`` special-cases ``allow_origins=["*"]``
        when ``allow_credentials=True`` (which ``create_app`` always sets):
        instead of emitting a literal ``*``, it reflects the requesting
        ``Origin`` back and sets ``Access-Control-Allow-Credentials:
        true``, so **any** site could read credentialed cross-origin
        responses.  The shipped default is safe — this guard is here so
        the "just make it work" wildcard fails at load rather than
        silently widening the browser trust boundary.

        Unconditional, not gated on whether auth is enabled: the same
        list is the WebSocket ``Origin`` allow-list
        (``api/websocket.py::_is_origin_allowed``), where auth-
        conditionality would be meaningless — and a wildcard there never
        matches a real origin anyway, so it can only ever misconfigure.

        Matched per entry against the stripped value: a whitespace-padded
        ``" * "`` is refused too, while an origin that merely *contains*
        a star is left alone (this is not a substring ban).  A bare
        ``API_CORS_ORIGINS=*`` never reaches this validator — the env
        source decodes ``list[str]`` as JSON and raises before validation
        — but that path is fail-closed as well.
        """
        if any(origin.strip() == "*" for origin in self.cors_origins):
            raise ValueError(
                "API_CORS_ORIGINS must not contain '*' — the API is served with "
                "allow_credentials=True, under which a wildcard makes Starlette "
                "reflect any requesting Origin. List your exact origins instead, "
                "e.g. API_CORS_ORIGINS='[\"https://app.example.com\"]'."
            )
        return self

    @model_validator(mode="after")
    def _resolve_auth_pepper(self) -> "ApiSettings":
        """Resolve ``auth_pepper`` from ``auth_pepper_file`` if set.

        Mutual-exclusion + file validation lives in
        :func:`resolve_auth_pepper_from_values`. Runs unconditionally —
        an unset pair simply leaves ``auth_pepper`` as ``None``; the
        runtime ``UserStore`` is the load-bearing refuser when the
        ``users`` table needs the pepper.
        """
        self.auth_pepper = resolve_auth_pepper_from_values(self.auth_pepper, self.auth_pepper_file)
        return self

    @model_validator(mode="after")
    def _resolve_demo_reset_token(self) -> "ApiSettings":
        """Resolve the demo-reset token from its value or its file.

        Fail-closed at load, from the catalogue, after this resolution: a
        token shorter than the catalogue's bound, or one configured while
        ``API_DEMO_MODE`` is off (the route wipes the corpus — it exists
        only for a public demo), refuses the boot.  The refusal names the
        variable, never the value.
        """
        self.demo_reset_token = resolve_secret_from_value_or_file(
            self.demo_reset_token,
            self.demo_reset_token_file,
            value_env_name="API_DEMO_RESET_TOKEN",
            file_env_name="API_DEMO_RESET_TOKEN_FILE",
        )
        return self

    @model_validator(mode="after")
    def _validate_from_catalogue(self) -> "ApiSettings":
        """Bounds and cross-checks from the settings catalogue; the last validator."""
        validate_section("api", self)
        return self

    model_config = SettingsConfigDict(
        env_prefix=cat.SECTION_PREFIX["api"], hide_input_in_errors=True
    )


class Settings(BaseSettings):
    """Root settings class combining all sections.

    Logging is configured from ``os.environ`` by :mod:`core.logging`
    (``LOG_LEVEL`` / ``LOG_FORMAT`` / ``LOG_REDACT_QUERIES`` /
    ``LOG_FILE_*``), deliberately not through this model; the Hugging Face
    token is read as ``HF_TOKEN[_FILE]`` by the provider factory.

    Nested fields use ``Field(default_factory=..., validate_default=False)``
    rather than a cached default instance.  ``validate_default=False``
    matters (SV-F11): pydantic-settings validates defaults, and pydantic
    re-runs a model's ``after`` validators when an instance is validated
    again, so the root would run every nested resolver a second time; the
    second run sees a secret already read from its ``*_FILE`` *and* the file
    path, and refuses them as mutually exclusive.  Each nested model is
    validated once, by its factory.  Each ``Settings()`` call rebuilds the
    nested models so they observe the *current* ``os.environ`` —
    important for ``reload_settings()`` and for tests that mutate the
    environment between assertions.  ``load_dotenv()`` still fires at
    module top so ``.env`` is in ``os.environ`` before any factory call.
    """

    edgar: EdgarSettings = Field(default_factory=EdgarSettings, validate_default=False)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings, validate_default=False)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings, validate_default=False)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings, validate_default=False)
    llm: LLMSettings = Field(default_factory=LLMSettings, validate_default=False)
    local_llm: LocalLLMSettings = Field(default_factory=LocalLLMSettings, validate_default=False)
    provider: ProviderSettings = Field(default_factory=ProviderSettings, validate_default=False)
    rag: RAGSettings = Field(default_factory=RAGSettings, validate_default=False)
    search: SearchSettings = Field(default_factory=SearchSettings, validate_default=False)
    api: ApiSettings = Field(default_factory=ApiSettings, validate_default=False)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # Ignore prefixed env vars handled by nested classes
        # Every settings model hides its input from validation errors: pydantic
        # would otherwise render the configured values — API / admin keys, the
        # pepper, the SQLCipher key, the EDGAR identity — in full or as a tail
        # into the boot error, i.e. into the container log.
        hide_input_in_errors=True,
    )


_settings_instance: Settings | None = None


def get_settings() -> Settings:
    """Return the global Settings instance (singleton pattern)."""
    global _settings_instance
    if _settings_instance is None:
        _settings_instance = Settings()
    return _settings_instance


def reload_settings() -> Settings:
    """Reload settings from environment (mainly for testing)."""
    global _settings_instance
    _settings_instance = Settings()
    return _settings_instance
