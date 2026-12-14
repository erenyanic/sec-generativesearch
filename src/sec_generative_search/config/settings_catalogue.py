"""The settings catalogue (D108): one declarative list of every setting.

Each entry declares its key, type, default, bounds, scope (installation or
person), layer (terminal file, browser policy or required wizard step), who
may change it, when a change takes effect, whether it is secret, and the
cross-checks that tie it to other keys.  :mod:`config.settings` takes its
defaults and environment prefixes from here, and every settings model ends
with a validator that calls :func:`validate_section`, so the terminal
settings are validated from this catalogue at start.

A refusal names the key and the bound, or quotes the cross-check's rule
text; it never carries a configured value.

Step 0 (WI-0.7) holds today's terminal settings and the provider-key
variables only.  Step 3 (WI-3.5) adds the browser entries, validation on
save, the generated configuration reference, the support bundle's redaction
list and the ledger entries.

This module reads no environment and imports nothing from
:mod:`config.settings`; the settings models import it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from ipaddress import ip_address
from typing import Final
from urllib.parse import urlparse

from sec_generative_search.core.types import DeploymentProfile


class Scope(StrEnum):
    """Whose setting it is."""

    INSTALLATION = "installation"
    PERSON = "person"


class Layer(StrEnum):
    """Where the setting is set (D48's split)."""

    TERMINAL = "terminal"  # a file or environment variable on the host
    BROWSER = "browser"  # browser policy, stored in PostgreSQL (step 3)
    WIZARD = "wizard"  # a required step of the first-login wizard (step 3)


class ChangedBy(StrEnum):
    """Who may change the setting."""

    ADMIN = "admin"
    PERSON = "person"


class TakesEffect(StrEnum):
    """When a changed value takes effect."""

    AT_ONCE = "at_once"
    RESTART = "restart"
    NEW_GENERATION = "new_generation"  # a new embedding generation
    REINGEST = "reingest"  # filings ingested after the change


class Kind(StrEnum):
    """The value's type."""

    INT = "int"
    FLOAT = "float"
    BOOL = "bool"
    STR = "str"
    OPTIONAL_STR = "str | None"
    OPTIONAL_BOOL = "bool | None"
    STR_LIST = "list[str]"


class CatalogueRefusalError(ValueError):
    """A value outside its bounds, or a failed cross-check.

    The message is the bound or the rule's text, never a configured value.
    Raised inside a pydantic validator it surfaces as a ``ValidationError``.
    """


@dataclass(frozen=True, kw_only=True)
class Bounds:
    """The values an entry accepts.  ``None`` values are never bounded."""

    minimum: int | float | None = None
    maximum: int | float | None = None
    choices: tuple[str, ...] | None = None
    # Choices that come from elsewhere at validation time (the provider
    # registry); called lazily so this module imports no provider code.
    choices_from: Callable[[], frozenset[str]] | None = None
    min_length: int | None = None
    # Static guidance appended to the refusal.  Never a value.
    hint: str | None = None

    def allowed_choices(self) -> tuple[str, ...] | None:
        """The accepted values, sorted, or ``None`` when unrestricted."""
        if self.choices is not None:
            return tuple(sorted(self.choices))
        if self.choices_from is not None:
            return tuple(sorted(self.choices_from()))
        return None

    def refusal(self, key: str, value: object) -> str | None:
        """The refusal text when *value* is out of bounds, else ``None``."""
        if value is None:
            return None
        message: str | None = None
        allowed = self.allowed_choices()
        if allowed is not None and value not in allowed:
            message = f"{key} must be one of: {', '.join(allowed)}."
        elif isinstance(value, int | float) and not isinstance(value, bool):
            message = self._numeric_refusal(key, value)
        elif (
            self.min_length is not None and isinstance(value, str) and len(value) < self.min_length
        ):
            message = f"{key} must be at least {self.min_length} characters."
        if message is None:
            return None
        return f"{message} {self.hint}" if self.hint else message

    def _numeric_refusal(self, key: str, value: float) -> str | None:
        # ``not (value >= bound)`` also refuses NaN; ``isfinite`` refuses ±inf
        # when either bound is set.
        low_ok = self.minimum is None or value >= self.minimum
        high_ok = self.maximum is None or value <= self.maximum
        bounded = self.minimum is not None or self.maximum is not None
        if low_ok and high_ok and (not bounded or math.isfinite(value)):
            return None
        if self.minimum is not None and self.maximum is not None:
            return f"{key} must be between {self.minimum} and {self.maximum}."
        if self.minimum is not None:
            return f"{key} must be >= {self.minimum}."
        if self.maximum is not None:
            return f"{key} must be <= {self.maximum}."
        return None


@dataclass(frozen=True, kw_only=True)
class Setting[T]:
    """One catalogue entry, backed by a field of a settings model."""

    key: str
    section: str
    field: str
    kind: Kind
    default: T
    bounds: Bounds | None
    scope: Scope
    layer: Layer
    changed_by: ChangedBy
    takes_effect: TakesEffect
    secret: bool

    def refusal(self, value: object) -> str | None:
        """The bound refusal for *value*, or ``None`` when it is in bounds."""
        return self.bounds.refusal(self.key, value) if self.bounds else None


@dataclass(frozen=True, kw_only=True)
class CrossCheck:
    """A rule that ties keys of one section together.

    ``holds`` receives exactly the values of ``keys`` (by key) and returns
    whether the rule is met.  A failure refuses with ``rule``, verbatim.
    """

    rule_id: str
    section: str
    keys: tuple[str, ...]
    rule: str
    holds: Callable[[Mapping[str, object]], bool]


@dataclass(frozen=True, kw_only=True)
class ProviderKey:
    """A provider's admin-default credential variable.

    Read by :func:`config.settings.read_provider_default_key`, as ``key`` or
    as a file named by ``file_key``, never both.  Not a settings field.
    """

    provider: str
    key: str
    scope: Scope = Scope.INSTALLATION
    layer: Layer = Layer.TERMINAL
    changed_by: ChangedBy = ChangedBy.ADMIN
    takes_effect: TakesEffect = TakesEffect.RESTART
    secret: bool = True

    @property
    def file_key(self) -> str:
        """The variable that names a file holding the credential."""
        return f"{self.key}_FILE"


# ---------------------------------------------------------------------------
# Sections: the settings models and their environment prefixes
# ---------------------------------------------------------------------------

SECTION_PREFIX: Final[Mapping[str, str]] = {
    "edgar": "EDGAR_",
    "embedding": "EMBEDDING_",
    "chunking": "CHUNKING_",
    "database": "DB_",
    "llm": "LLM_",
    "local_llm": "LOCAL_LLM_",
    "provider": "PROVIDER_",
    "rag": "RAG_",
    "search": "SEARCH_",
    "api": "API_",
}

_ENTRIES: list[Setting[object]] = []


def _terminal[T](
    key: str,
    section: str,
    kind: Kind,
    default: T,
    *,
    bounds: Bounds | None = None,
    takes_effect: TakesEffect = TakesEffect.RESTART,
    secret: bool = False,
) -> Setting[T]:
    """Declare a terminal, installation-wide setting that an admin changes."""
    prefix = SECTION_PREFIX[section]
    if not key.startswith(prefix):
        raise RuntimeError(f"catalogue key {key} does not carry its section prefix {prefix}")
    if any(entry.key == key for entry in _ENTRIES):
        raise RuntimeError(f"catalogue key {key} is declared twice")
    entry = Setting(
        key=key,
        section=section,
        field=key.removeprefix(prefix).lower(),
        kind=kind,
        default=default,
        bounds=bounds,
        scope=Scope.INSTALLATION,
        layer=Layer.TERMINAL,
        changed_by=ChangedBy.ADMIN,
        takes_effect=takes_effect,
        secret=secret,
    )
    _ENTRIES.append(entry)
    return entry


def _embedding_provider_names() -> frozenset[str]:
    """Every name on the embedding surface, installed extras or not.

    ``include_unavailable=True``: a ``local`` setting must load before the
    ``[local-embeddings]`` extra is installed; the factory gives the install
    hint when an embedder is built.  Imported lazily, so the catalogue does
    not load every adapter.
    """
    from sec_generative_search.providers.registry import (
        ProviderRegistry,
        ProviderSurface,
    )

    return frozenset(
        entry.name
        for entry in ProviderRegistry.all_entries(
            ProviderSurface.EMBEDDING, include_unavailable=True
        )
    )


# ---------------------------------------------------------------------------
# Entries: today's terminal settings (step 0)
# ---------------------------------------------------------------------------

# EDGAR (the CLI's identity; web users send their own per session).  Secret:
# the EDGAR identity never appears in a log or the support bundle (rule C).
EDGAR_IDENTITY_NAME: Final = _terminal(
    "EDGAR_IDENTITY_NAME", "edgar", Kind.OPTIONAL_STR, None, secret=True
)
EDGAR_IDENTITY_EMAIL: Final = _terminal(
    "EDGAR_IDENTITY_EMAIL", "edgar", Kind.OPTIONAL_STR, None, secret=True
)

# Embedding
EMBEDDING_PROVIDER: Final = _terminal(
    "EMBEDDING_PROVIDER",
    "embedding",
    Kind.STR,
    "local",
    bounds=Bounds(choices_from=_embedding_provider_names),
    takes_effect=TakesEffect.NEW_GENERATION,
)
EMBEDDING_MODEL_NAME: Final = _terminal(
    "EMBEDDING_MODEL_NAME",
    "embedding",
    Kind.STR,
    "google/embeddinggemma-300m",
    takes_effect=TakesEffect.NEW_GENERATION,
)
EMBEDDING_DEVICE: Final = _terminal("EMBEDDING_DEVICE", "embedding", Kind.STR, "auto")
EMBEDDING_BATCH_SIZE: Final = _terminal("EMBEDDING_BATCH_SIZE", "embedding", Kind.INT, 32)
EMBEDDING_IDLE_TIMEOUT_MINUTES: Final = _terminal(
    "EMBEDDING_IDLE_TIMEOUT_MINUTES", "embedding", Kind.INT, 0
)
EMBEDDING_WARM_ON_BOOT: Final = _terminal("EMBEDDING_WARM_ON_BOOT", "embedding", Kind.BOOL, False)

# Chunking
CHUNKING_TOKEN_LIMIT: Final = _terminal(
    "CHUNKING_TOKEN_LIMIT", "chunking", Kind.INT, 1000, takes_effect=TakesEffect.REINGEST
)
CHUNKING_TOLERANCE: Final = _terminal(
    "CHUNKING_TOLERANCE", "chunking", Kind.INT, 150, takes_effect=TakesEffect.REINGEST
)

# Database
DB_DEPLOYMENT_PROFILE: Final = _terminal(
    "DB_DEPLOYMENT_PROFILE",
    "database",
    Kind.STR,
    DeploymentProfile.LOCAL.value,
    bounds=Bounds(choices=tuple(profile.value for profile in DeploymentProfile)),
)
DB_CHROMA_PATH: Final = _terminal("DB_CHROMA_PATH", "database", Kind.STR, "./data/chroma_db")
DB_METADATA_DB_PATH: Final = _terminal(
    "DB_METADATA_DB_PATH", "database", Kind.STR, "./data/metadata.sqlite"
)
# PostgreSQL (D69, D5).  Unset host: this process does not connect to it yet
# (until WI-1.4 moves the stores there).  The password is only ever a file.
DB_HOST: Final = _terminal("DB_HOST", "database", Kind.OPTIONAL_STR, None)
DB_PORT: Final = _terminal(
    "DB_PORT", "database", Kind.INT, 5432, bounds=Bounds(minimum=1, maximum=65535)
)
DB_NAME: Final = _terminal("DB_NAME", "database", Kind.STR, "sec_gs")
DB_ROLE: Final = _terminal("DB_ROLE", "database", Kind.STR, "sec_gs_app")
DB_PASSWORD_FILE: Final = _terminal("DB_PASSWORD_FILE", "database", Kind.OPTIONAL_STR, None)
# The static default; the deployment profile fills it when it is not set.
DB_MAX_FILINGS: Final = _terminal("DB_MAX_FILINGS", "database", Kind.INT, 2500)
DB_RETENTION_MAX_AGE_DAYS: Final = _terminal(
    "DB_RETENTION_MAX_AGE_DAYS",
    "database",
    Kind.INT,
    0,
    # A negative cutoff would invert the WHERE clause and delete recent filings.
    bounds=Bounds(minimum=0, hint="Use 0 to disable time-based eviction."),
)
DB_ENCRYPTION_KEY: Final = _terminal(
    "DB_ENCRYPTION_KEY", "database", Kind.OPTIONAL_STR, None, secret=True
)
DB_ENCRYPTION_KEY_FILE: Final = _terminal(
    "DB_ENCRYPTION_KEY_FILE", "database", Kind.OPTIONAL_STR, None
)
DB_TASK_HISTORY_RETENTION_DAYS: Final = _terminal(
    "DB_TASK_HISTORY_RETENTION_DAYS", "database", Kind.INT, 0
)
DB_TASK_HISTORY_PERSIST_TICKERS: Final = _terminal(
    "DB_TASK_HISTORY_PERSIST_TICKERS", "database", Kind.BOOL, False
)
# ``None`` means "not set": the deployment profile fills it (local off,
# team and cloud on).
DB_PERSIST_PROVIDER_CREDENTIALS: Final = _terminal(
    "DB_PERSIST_PROVIDER_CREDENTIALS", "database", Kind.OPTIONAL_BOOL, None
)

# LLM
LLM_DEFAULT_PROVIDER: Final = _terminal("LLM_DEFAULT_PROVIDER", "llm", Kind.STR, "openai")
LLM_DEFAULT_MODEL: Final = _terminal("LLM_DEFAULT_MODEL", "llm", Kind.OPTIONAL_STR, None)
LLM_MAX_OUTPUT_TOKENS: Final = _terminal("LLM_MAX_OUTPUT_TOKENS", "llm", Kind.INT, 2048)

# Local LLM
LOCAL_LLM_BASE_URL: Final = _terminal(
    "LOCAL_LLM_BASE_URL", "local_llm", Kind.STR, "http://127.0.0.1:11434/v1"
)
LOCAL_LLM_DEFAULT_MODEL: Final = _terminal(
    "LOCAL_LLM_DEFAULT_MODEL", "local_llm", Kind.STR, "llama3.2"
)
LOCAL_LLM_ALLOW_NON_LOCAL: Final = _terminal(
    "LOCAL_LLM_ALLOW_NON_LOCAL", "local_llm", Kind.BOOL, False
)

# Provider network policy and the model-catalogue refresh
PROVIDER_TIMEOUT: Final = _terminal(
    "PROVIDER_TIMEOUT",
    "provider",
    Kind.INT,
    60,
    # An LLM call may make two attempts under the 90 s retry deadline, so one
    # call can hold an API worker thread for about timeout + min(timeout, 90).
    bounds=Bounds(
        minimum=1,
        maximum=300,
        hint="It bounds how long one provider call can hold an API worker thread.",
    ),
)
PROVIDER_MAX_RETRIES: Final = _terminal(
    "PROVIDER_MAX_RETRIES", "provider", Kind.INT, 3, bounds=Bounds(minimum=0, maximum=10)
)
PROVIDER_RETRY_BACKOFF_BASE: Final = _terminal(
    "PROVIDER_RETRY_BACKOFF_BASE",
    "provider",
    Kind.FLOAT,
    2.0,
    # Below 1 the backoff would shrink per attempt.
    bounds=Bounds(minimum=1.0, maximum=10.0),
)
# The health registry builds its breaker lazily inside a request's path, so
# an invalid value must fail the boot instead.
PROVIDER_CIRCUIT_BREAKER_THRESHOLD: Final = _terminal(
    "PROVIDER_CIRCUIT_BREAKER_THRESHOLD", "provider", Kind.INT, 5, bounds=Bounds(minimum=1)
)
PROVIDER_CIRCUIT_BREAKER_RESET: Final = _terminal(
    "PROVIDER_CIRCUIT_BREAKER_RESET", "provider", Kind.INT, 60, bounds=Bounds(minimum=0)
)
PROVIDER_CATALOGUE_REFRESH_SOURCE: Final = _terminal(
    "PROVIDER_CATALOGUE_REFRESH_SOURCE",
    "provider",
    Kind.STR,
    "models_dev",
    bounds=Bounds(choices=("models_dev", "litellm")),
)
PROVIDER_CATALOGUE_REFRESH_URL: Final = _terminal(
    "PROVIDER_CATALOGUE_REFRESH_URL", "provider", Kind.OPTIONAL_STR, None
)
PROVIDER_CATALOGUE_OVERLAY_PATH: Final = _terminal(
    "PROVIDER_CATALOGUE_OVERLAY_PATH",
    "provider",
    Kind.STR,
    "./data/model_catalogue_overlay.json",
)

# RAG
RAG_CONTEXT_TOKEN_BUDGET: Final = _terminal("RAG_CONTEXT_TOKEN_BUDGET", "rag", Kind.INT, 6000)
RAG_REFUSAL_ENABLED: Final = _terminal("RAG_REFUSAL_ENABLED", "rag", Kind.BOOL, True)
RAG_CHUNK_OVERLAP_TOKENS: Final = _terminal(
    "RAG_CHUNK_OVERLAP_TOKENS", "rag", Kind.INT, 150, takes_effect=TakesEffect.REINGEST
)
RAG_CHAT_HISTORY_ENABLED: Final = _terminal("RAG_CHAT_HISTORY_ENABLED", "rag", Kind.BOOL, False)
RAG_CHAT_HISTORY_MAX_TURNS: Final = _terminal("RAG_CHAT_HISTORY_MAX_TURNS", "rag", Kind.INT, 10)
RAG_HISTORY_TOKEN_BUDGET: Final = _terminal(
    "RAG_HISTORY_TOKEN_BUDGET",
    "rag",
    Kind.INT,
    0,
    # A negative budget would over-allocate the other slices.
    bounds=Bounds(minimum=0, hint="Use 0 to fall back to the default fraction of total context."),
)
RAG_OUTPUT_LANGUAGE: Final = _terminal("RAG_OUTPUT_LANGUAGE", "rag", Kind.STR, "auto")

# Search
SEARCH_TOP_K: Final = _terminal("SEARCH_TOP_K", "search", Kind.INT, 5)
SEARCH_MIN_SIMILARITY: Final = _terminal("SEARCH_MIN_SIMILARITY", "search", Kind.FLOAT, 0.0)
SEARCH_MAX_PER_SECTION: Final = _terminal(
    "SEARCH_MAX_PER_SECTION",
    "search",
    Kind.INT,
    0,
    bounds=Bounds(minimum=0, hint="Use 0 to disable the cap."),
)
SEARCH_MAX_PER_FILING: Final = _terminal(
    "SEARCH_MAX_PER_FILING",
    "search",
    Kind.INT,
    0,
    bounds=Bounds(minimum=0, hint="Use 0 to disable the cap."),
)
SEARCH_RERANK_OVER_FETCH_FACTOR: Final = _terminal(
    "SEARCH_RERANK_OVER_FETCH_FACTOR",
    "search",
    Kind.INT,
    4,
    # A zero or negative multiplier would zero the candidate fetch.
    bounds=Bounds(minimum=1, hint="Use 1 to disable over-fetch."),
)

# API
API_CORS_ORIGINS: Final = _terminal(
    "API_CORS_ORIGINS", "api", Kind.STR_LIST, ("http://localhost:3000",)
)
API_KEY: Final = _terminal("API_KEY", "api", Kind.OPTIONAL_STR, None, secret=True)
API_RATE_LIMIT_SEARCH: Final = _terminal("API_RATE_LIMIT_SEARCH", "api", Kind.INT, 60)
API_RATE_LIMIT_INGEST: Final = _terminal("API_RATE_LIMIT_INGEST", "api", Kind.INT, 10)
API_RATE_LIMIT_DELETE: Final = _terminal("API_RATE_LIMIT_DELETE", "api", Kind.INT, 30)
API_RATE_LIMIT_GENERAL: Final = _terminal("API_RATE_LIMIT_GENERAL", "api", Kind.INT, 120)
API_RATE_LIMIT_RAG: Final = _terminal("API_RATE_LIMIT_RAG", "api", Kind.INT, 60)
API_RATE_LIMIT_VALIDATE: Final = _terminal("API_RATE_LIMIT_VALIDATE", "api", Kind.INT, 10)
API_RATE_LIMIT_VALIDATE_PER_SESSION: Final = _terminal(
    "API_RATE_LIMIT_VALIDATE_PER_SESSION", "api", Kind.INT, 5
)
API_RATE_LIMIT_SESSION: Final = _terminal("API_RATE_LIMIT_SESSION", "api", Kind.INT, 20)
API_RATE_LIMIT_LOGIN: Final = _terminal("API_RATE_LIMIT_LOGIN", "api", Kind.INT, 5)
API_RATE_LIMIT_LOGIN_PER_USERNAME: Final = _terminal(
    "API_RATE_LIMIT_LOGIN_PER_USERNAME", "api", Kind.INT, 3
)
API_ADMIN_KEY: Final = _terminal("API_ADMIN_KEY", "api", Kind.OPTIONAL_STR, None, secret=True)
API_AUTH_PEPPER: Final = _terminal("API_AUTH_PEPPER", "api", Kind.OPTIONAL_STR, None, secret=True)
API_AUTH_PEPPER_FILE: Final = _terminal("API_AUTH_PEPPER_FILE", "api", Kind.OPTIONAL_STR, None)
API_EDGAR_SESSION_REQUIRED: Final = _terminal("API_EDGAR_SESSION_REQUIRED", "api", Kind.BOOL, False)
API_SESSION_TTL_SECONDS: Final = _terminal("API_SESSION_TTL_SECONDS", "api", Kind.INT, 60 * 60)
API_DEMO_MODE: Final = _terminal("API_DEMO_MODE", "api", Kind.BOOL, False)
API_DEMO_EVICTION_BUFFER: Final = _terminal("API_DEMO_EVICTION_BUFFER", "api", Kind.INT, 500)
# ``secrets.token_urlsafe(24)`` is 32 characters (192 bits).
API_DEMO_RESET_TOKEN: Final = _terminal(
    "API_DEMO_RESET_TOKEN",
    "api",
    Kind.OPTIONAL_STR,
    None,
    bounds=Bounds(
        min_length=32,
        hint="Mint one with `python -c 'import secrets; print(secrets.token_urlsafe(32))'`.",
    ),
    secret=True,
)
API_DEMO_RESET_TOKEN_FILE: Final = _terminal(
    "API_DEMO_RESET_TOKEN_FILE", "api", Kind.OPTIONAL_STR, None
)
API_MAX_TASK_QUEUE_SIZE: Final = _terminal("API_MAX_TASK_QUEUE_SIZE", "api", Kind.INT, 5)
API_MAX_TICKERS_PER_REQUEST: Final = _terminal("API_MAX_TICKERS_PER_REQUEST", "api", Kind.INT, 0)
API_MAX_FILINGS_PER_REQUEST: Final = _terminal("API_MAX_FILINGS_PER_REQUEST", "api", Kind.INT, 0)
API_MAX_TASK_DURATION_MINUTES: Final = _terminal(
    "API_MAX_TASK_DURATION_MINUTES", "api", Kind.INT, 0
)

ENTRIES: Final[tuple[Setting[object], ...]] = tuple(_ENTRIES)
BY_KEY: Final[Mapping[str, Setting[object]]] = {entry.key: entry for entry in ENTRIES}


# ---------------------------------------------------------------------------
# Provider-key variables (read by config.settings.read_provider_default_key)
# ---------------------------------------------------------------------------

PROVIDER_KEYS: Final[tuple[ProviderKey, ...]] = (
    # Both surfaces.
    ProviderKey(provider="openai", key="OPENAI_API_KEY"),
    ProviderKey(provider="gemini", key="GEMINI_API_KEY"),
    ProviderKey(provider="mistral", key="MISTRAL_API_KEY"),
    ProviderKey(provider="qwen", key="DASHSCOPE_API_KEY"),
    # Embedding only: the Hugging Face token for gated local weights.
    ProviderKey(provider="local", key="HF_TOKEN"),
    # LLM only.
    ProviderKey(provider="anthropic", key="ANTHROPIC_API_KEY"),
    ProviderKey(provider="deepseek", key="DEEPSEEK_API_KEY"),
    ProviderKey(provider="kimi", key="MOONSHOT_API_KEY"),
    ProviderKey(provider="openrouter", key="OPENROUTER_API_KEY"),
    ProviderKey(provider="zai", key="ZAI_API_KEY"),
    ProviderKey(provider="grok", key="XAI_API_KEY"),
    ProviderKey(provider="minimax", key="MINIMAX_API_KEY"),
    ProviderKey(provider="mimo", key="MIMO_API_KEY"),
)


def provider_key(provider: str) -> ProviderKey | None:
    """The provider's credential variable, or ``None`` for an unknown name."""
    return next((entry for entry in PROVIDER_KEYS if entry.provider == provider), None)


# ---------------------------------------------------------------------------
# Cross-checks
# ---------------------------------------------------------------------------


def _is_loopback_host(host: str) -> bool:
    """Whether *host* is a loopback address or the literal ``localhost``.

    ``127.0.0.0/8``, ``::1``, and the case-insensitive name ``localhost``
    are loopback; every other IP or hostname (private, public, or
    DNS-resolvable) is not.  No DNS resolution is performed: the policy is
    purely lexical, so it cannot be subverted by a hosts-file entry that
    points a decoy name at a loopback address while the real traffic leaves
    the host.
    """
    if host.lower() == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        # A hostname, never treated as loopback: it needs the opt-in.
        return False


_LOCAL_ONLY_EMBEDDING_KEYS: Final = (
    EMBEDDING_DEVICE,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_IDLE_TIMEOUT_MINUTES,
    EMBEDDING_WARM_ON_BOOT,
)


def _local_only_knobs_hold(values: Mapping[str, object]) -> bool:
    if values[EMBEDDING_PROVIDER.key] == "local":
        return True
    return all(values[entry.key] == entry.default for entry in _LOCAL_ONLY_EMBEDDING_KEYS)


def _persisted_credentials_hold(values: Mapping[str, object]) -> bool:
    # DB_ENCRYPTION_KEY holds the resolved key, file form included: the
    # catalogue validator runs after ``_resolve_encryption_key``.
    return not values[DB_PERSIST_PROVIDER_CREDENTIALS.key] or bool(values[DB_ENCRYPTION_KEY.key])


def _postgres_password_holds(values: Mapping[str, object]) -> bool:
    return not values[DB_HOST.key] or bool(values[DB_PASSWORD_FILE.key])


def _loopback_holds(values: Mapping[str, object]) -> bool:
    if values[LOCAL_LLM_ALLOW_NON_LOCAL.key] is True:
        return True
    host = urlparse(str(values[LOCAL_LLM_BASE_URL.key])).hostname
    return host is not None and _is_loopback_host(host)


def _demo_token_holds(values: Mapping[str, object]) -> bool:
    return values[API_DEMO_RESET_TOKEN.key] is None or values[API_DEMO_MODE.key] is True


CROSS_CHECKS: Final[tuple[CrossCheck, ...]] = (
    CrossCheck(
        rule_id="embedding-local-only-knobs",
        section="embedding",
        keys=(EMBEDDING_PROVIDER.key, *(entry.key for entry in _LOCAL_ONLY_EMBEDDING_KEYS)),
        rule=(
            "EMBEDDING_DEVICE, EMBEDDING_BATCH_SIZE, EMBEDDING_IDLE_TIMEOUT_MINUTES and "
            "EMBEDDING_WARM_ON_BOOT apply only to EMBEDDING_PROVIDER=local: with a hosted "
            "provider leave them unset (warming a hosted embedder would make a keyed "
            "third-party call at every boot)."
        ),
        holds=_local_only_knobs_hold,
    ),
    CrossCheck(
        rule_id="persisted-credentials-need-sqlcipher",
        section="database",
        keys=(DB_PERSIST_PROVIDER_CREDENTIALS.key, DB_ENCRYPTION_KEY.key),
        rule=(
            "DB_PERSIST_PROVIDER_CREDENTIALS=true requires SQLCipher encryption. Configure "
            "DB_ENCRYPTION_KEY (or DB_ENCRYPTION_KEY_FILE), or set "
            "DB_PERSIST_PROVIDER_CREDENTIALS=false to disable the encrypted credential store."
        ),
        holds=_persisted_credentials_hold,
    ),
    CrossCheck(
        rule_id="postgres-host-needs-password-file",
        section="database",
        keys=(DB_HOST.key, DB_PASSWORD_FILE.key),
        rule=(
            "DB_HOST needs DB_PASSWORD_FILE: the PostgreSQL role's password is read from a "
            "file, never from a variable."
        ),
        holds=_postgres_password_holds,
    ),
    CrossCheck(
        rule_id="local-llm-loopback-unless-opted-in",
        section="local_llm",
        keys=(LOCAL_LLM_BASE_URL.key, LOCAL_LLM_ALLOW_NON_LOCAL.key),
        rule=(
            "LOCAL_LLM_BASE_URL must name a loopback host (127.0.0.0/8, ::1 or localhost) so "
            "the prompt never leaves the host. To target a non-local endpoint (a private or "
            "hosted server), set LOCAL_LLM_ALLOW_NON_LOCAL=true to acknowledge that prompts "
            "will be sent off-box."
        ),
        holds=_loopback_holds,
    ),
    CrossCheck(
        rule_id="demo-reset-token-needs-demo-mode",
        section="api",
        keys=(API_DEMO_RESET_TOKEN.key, API_DEMO_MODE.key),
        rule=(
            "API_DEMO_RESET_TOKEN (or API_DEMO_RESET_TOKEN_FILE) may be set only with "
            "API_DEMO_MODE=true: the demo reset route wipes the corpus and exists only for a "
            "demo deployment. Unset the token or enable demo mode."
        ),
        holds=_demo_token_holds,
    ),
)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def entries_for(section: str) -> tuple[Setting[object], ...]:
    """The section's entries, in declaration order."""
    if section not in SECTION_PREFIX:
        raise KeyError(section)
    return tuple(entry for entry in ENTRIES if entry.section == section)


def validate_section(section: str, model: object) -> None:
    """Refuse *model*'s values when one is out of bounds or a rule fails.

    Called by each settings model's last validator, so every value has been
    resolved (secret files read, profile defaults filled).  Bounds first,
    then cross-checks, in declaration order; the first failure refuses with
    a :class:`CatalogueRefusalError` that carries the bound or the rule's text.
    """
    entries = entries_for(section)
    for entry in entries:
        refusal = entry.refusal(getattr(model, entry.field))
        if refusal is not None:
            raise CatalogueRefusalError(refusal)
    for check in CROSS_CHECKS:
        if check.section != section:
            continue
        values = {key: getattr(model, BY_KEY[key].field) for key in check.keys}
        if not check.holds(values):
            raise CatalogueRefusalError(check.rule)
