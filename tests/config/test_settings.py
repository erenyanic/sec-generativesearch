"""Tests for hierarchical Pydantic Settings.

Covers the nested settings classes (LLMSettings, ProviderSettings,
RAGSettings) and the security-relevant behaviours of DatabaseSettings
(path traversal guard, encryption key resolution).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from sec_generative_search.config import settings_catalogue as cat
from sec_generative_search.config.settings import (
    ApiSettings,
    DatabaseSettings,
    EmbeddingSettings,
    LLMSettings,
    LocalLLMSettings,
    ProviderSettings,
    RAGSettings,
    SearchSettings,
    Settings,
    reload_settings,
    resolve_auth_pepper_from_values,
    resolve_encryption_key_from_values,
)

# ---------------------------------------------------------------------------
# LLMSettings
# ---------------------------------------------------------------------------


class TestLLMSettings:
    def test_defaults(self, clean_env: pytest.MonkeyPatch) -> None:
        s = LLMSettings()
        assert s.default_provider == "openai"
        assert s.default_model is None
        assert s.max_output_tokens == 2048

    def test_env_override(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("LLM_DEFAULT_PROVIDER", "anthropic")
        clean_env.setenv("LLM_DEFAULT_MODEL", "claude-sonnet-4")
        clean_env.setenv("LLM_MAX_OUTPUT_TOKENS", "4096")

        s = LLMSettings()
        assert s.default_provider == "anthropic"
        assert s.default_model == "claude-sonnet-4"
        assert s.max_output_tokens == 4096


# ---------------------------------------------------------------------------
# LocalLLMSettings — self-hosted LLM endpoint + loopback host policy
# ---------------------------------------------------------------------------


class TestLocalLLMSettings:
    def test_defaults(self, clean_env: pytest.MonkeyPatch) -> None:
        s = LocalLLMSettings()
        # Ships targeting a stock Ollama install on the loopback interface.
        assert s.base_url == "http://127.0.0.1:11434/v1"
        assert s.default_model == "llama3.2"
        # Non-local endpoints are opt-in only — the default keeps the prompt
        # on the host.
        assert s.allow_non_local is False

    def test_env_override(self, clean_env: pytest.MonkeyPatch) -> None:
        # Other backends (llama.cpp-server, vLLM, LM Studio) work by pointing
        # the base URL at their own loopback OpenAI-compatible port.
        clean_env.setenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:8080/v1")
        clean_env.setenv("LOCAL_LLM_DEFAULT_MODEL", "qwen2.5")

        s = LocalLLMSettings()
        assert s.base_url == "http://127.0.0.1:8080/v1"
        assert s.default_model == "qwen2.5"

    @pytest.mark.parametrize(
        "base_url",
        [
            "http://127.0.0.1:11434/v1",
            "http://127.5.5.5:11434/v1",  # anywhere in 127.0.0.0/8 is loopback
            "http://localhost:11434/v1",
            "http://[::1]:11434/v1",  # IPv6 loopback
            "https://127.0.0.1:11434/v1",  # https is also permitted
        ],
    )
    def test_loopback_hosts_accepted(self, clean_env: pytest.MonkeyPatch, base_url: str) -> None:
        clean_env.setenv("LOCAL_LLM_BASE_URL", base_url)
        assert LocalLLMSettings().base_url == base_url

    def test_http_scheme_permitted_for_loopback(self, clean_env: pytest.MonkeyPatch) -> None:
        # Plain http carries no TLS but needs none on loopback — the traffic
        # never leaves the host.  The project's usual https-only stance does
        # not apply to a self-hosted local endpoint.
        clean_env.setenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
        assert LocalLLMSettings().base_url.startswith("http://")

    def test_root_settings_composes_local_llm(self, clean_env: pytest.MonkeyPatch) -> None:
        s = Settings()
        assert isinstance(s.local_llm, LocalLLMSettings)
        assert s.local_llm.base_url == "http://127.0.0.1:11434/v1"


@pytest.mark.security
class TestLocalLLMHostPolicy:
    """The loopback host-policy guard is a security control.

    The base URL decides *where* the assembled prompt (Tier-3 data) is
    sent.  A misconfiguration that points the local provider at an off-box
    host must fail loudly at settings load unless the operator has
    explicitly opted in with ``LOCAL_LLM_ALLOW_NON_LOCAL=true``.
    """

    @pytest.mark.parametrize(
        "base_url",
        [
            "http://192.168.1.10:11434/v1",  # private LAN IP
            "http://10.0.0.5:11434/v1",  # private RFC1918 IP
            "http://203.0.113.7:11434/v1",  # public IP
            "http://ollama.internal:11434/v1",  # bare hostname
            "https://api.example.com/v1",  # public hostname
        ],
    )
    def test_non_local_host_rejected_without_opt_in(
        self, clean_env: pytest.MonkeyPatch, base_url: str
    ) -> None:
        clean_env.setenv("LOCAL_LLM_BASE_URL", base_url)
        with pytest.raises(ValidationError):
            LocalLLMSettings()

    @pytest.mark.parametrize(
        "base_url",
        [
            "http://192.168.1.10:11434/v1",
            "https://api.example.com/v1",
            "http://ollama.internal:11434/v1",
        ],
    )
    def test_non_local_host_accepted_with_opt_in(
        self, clean_env: pytest.MonkeyPatch, base_url: str
    ) -> None:
        clean_env.setenv("LOCAL_LLM_BASE_URL", base_url)
        clean_env.setenv("LOCAL_LLM_ALLOW_NON_LOCAL", "true")
        s = LocalLLMSettings()
        assert s.base_url == base_url
        assert s.allow_non_local is True

    @pytest.mark.parametrize(
        "base_url",
        [
            "ws://127.0.0.1:11434/v1",  # non-http scheme
            "ftp://127.0.0.1/v1",
            "file:///etc/passwd",
            "127.0.0.1:11434/v1",  # missing scheme entirely
            "://127.0.0.1/v1",
        ],
    )
    def test_non_http_scheme_rejected(self, clean_env: pytest.MonkeyPatch, base_url: str) -> None:
        clean_env.setenv("LOCAL_LLM_BASE_URL", base_url)
        with pytest.raises(ValidationError):
            LocalLLMSettings()

    def test_missing_host_rejected(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("LOCAL_LLM_BASE_URL", "http:///v1")
        with pytest.raises(ValidationError):
            LocalLLMSettings()

    def test_opt_in_relaxes_host_only_not_scheme(self, clean_env: pytest.MonkeyPatch) -> None:
        # The opt-in flag relaxes the *host* policy; a non-http(s) scheme is
        # still rejected regardless of the flag.
        clean_env.setenv("LOCAL_LLM_BASE_URL", "ftp://api.example.com/v1")
        clean_env.setenv("LOCAL_LLM_ALLOW_NON_LOCAL", "true")
        with pytest.raises(ValidationError):
            LocalLLMSettings()

    def test_root_settings_rejects_non_local_without_opt_in(
        self, clean_env: pytest.MonkeyPatch
    ) -> None:
        # The guard must bite through the full root-settings load path, not
        # only when the nested class is built in isolation.
        clean_env.setenv("LOCAL_LLM_BASE_URL", "http://203.0.113.7:11434/v1")
        with pytest.raises(ValidationError):
            Settings()


# ---------------------------------------------------------------------------
# ProviderSettings
# ---------------------------------------------------------------------------


class TestProviderSettings:
    def test_defaults(self, clean_env: pytest.MonkeyPatch) -> None:
        s = ProviderSettings()
        assert s.timeout == 60
        assert s.max_retries == 3
        assert s.retry_backoff_base == pytest.approx(2.0)
        assert s.circuit_breaker_threshold == 5
        assert s.circuit_breaker_reset == 60

    def test_env_override(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("PROVIDER_TIMEOUT", "30")
        clean_env.setenv("PROVIDER_MAX_RETRIES", "5")
        clean_env.setenv("PROVIDER_RETRY_BACKOFF_BASE", "1.5")

        s = ProviderSettings()
        assert s.timeout == 30
        assert s.max_retries == 5
        assert s.retry_backoff_base == pytest.approx(1.5)

    @pytest.mark.parametrize(
        ("value", "accepted"),
        [("1", True), ("300", True), ("0", False), ("-5", False), ("301", False)],
    )
    def test_timeout_bounds(
        self, clean_env: pytest.MonkeyPatch, value: str, accepted: bool
    ) -> None:
        clean_env.setenv("PROVIDER_TIMEOUT", value)
        if accepted:
            assert ProviderSettings().timeout == int(value)
        else:
            with pytest.raises(ValidationError, match="PROVIDER_TIMEOUT must be between 1 and 300"):
                ProviderSettings()

    @pytest.mark.parametrize(
        ("value", "accepted"), [("0", True), ("10", True), ("-1", False), ("11", False)]
    )
    def test_max_retries_bounds(
        self, clean_env: pytest.MonkeyPatch, value: str, accepted: bool
    ) -> None:
        clean_env.setenv("PROVIDER_MAX_RETRIES", value)
        if accepted:
            assert ProviderSettings().max_retries == int(value)
        else:
            with pytest.raises(ValidationError, match="PROVIDER_MAX_RETRIES must be between"):
                ProviderSettings()

    @pytest.mark.parametrize("value", ["0.5", "10.5", "nan", "inf", "-2"])
    def test_backoff_base_bounds(self, clean_env: pytest.MonkeyPatch, value: str) -> None:
        clean_env.setenv("PROVIDER_RETRY_BACKOFF_BASE", value)
        with pytest.raises(ValidationError, match="PROVIDER_RETRY_BACKOFF_BASE must be"):
            ProviderSettings()

    @pytest.mark.parametrize(
        ("env", "value"),
        [("PROVIDER_CIRCUIT_BREAKER_THRESHOLD", "0"), ("PROVIDER_CIRCUIT_BREAKER_RESET", "-1")],
    )
    def test_breaker_knobs_fail_at_load(
        self, clean_env: pytest.MonkeyPatch, env: str, value: str
    ) -> None:
        """The health registry builds its breaker lazily inside a request's
        success/failure path — an invalid value must fail the boot instead."""
        clean_env.setenv(env, value)
        with pytest.raises(ValidationError, match=env):
            ProviderSettings()


# ---------------------------------------------------------------------------
# RAGSettings
# ---------------------------------------------------------------------------


class TestRAGSettings:
    def test_defaults(self, clean_env: pytest.MonkeyPatch) -> None:
        s = RAGSettings()
        assert s.context_token_budget == 6000
        assert s.refusal_enabled is True
        assert s.chunk_overlap_tokens == 150
        # Chat history MUST default to off by default.
        assert s.chat_history_enabled is False
        assert s.chat_history_max_turns == 10

    def test_env_override(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("RAG_CONTEXT_TOKEN_BUDGET", "8000")
        clean_env.setenv("RAG_REFUSAL_ENABLED", "false")

        s = RAGSettings()
        assert s.context_token_budget == 8000
        assert s.refusal_enabled is False


# ---------------------------------------------------------------------------
# SearchSettings — retrieval-layer knobs.
# ---------------------------------------------------------------------------


class TestSearchSettings:
    def test_defaults(self, clean_env: pytest.MonkeyPatch) -> None:
        s = SearchSettings()
        assert s.top_k == 5
        assert s.min_similarity == 0.0
        # Diversity caps + over-fetch default to behaviour-preserving
        # values: caps disabled, factor 4.
        assert s.max_per_section == 0
        assert s.max_per_filing == 0
        assert s.rerank_over_fetch_factor == 4

    def test_env_override(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("SEARCH_TOP_K", "8")
        clean_env.setenv("SEARCH_MAX_PER_SECTION", "3")
        clean_env.setenv("SEARCH_MAX_PER_FILING", "2")
        clean_env.setenv("SEARCH_RERANK_OVER_FETCH_FACTOR", "6")

        s = SearchSettings()
        assert s.top_k == 8
        assert s.max_per_section == 3
        assert s.max_per_filing == 2
        assert s.rerank_over_fetch_factor == 6

    @pytest.mark.security
    def test_negative_diversity_cap_rejected(self, clean_env: pytest.MonkeyPatch) -> None:
        # A negative cap is a configuration error, not a sentinel — only
        # 0 (disabled) or a positive cap is permitted.
        clean_env.setenv("SEARCH_MAX_PER_SECTION", "-1")
        with pytest.raises(ValidationError, match="SEARCH_MAX_PER_SECTION"):
            SearchSettings()

        clean_env.delenv("SEARCH_MAX_PER_SECTION", raising=False)
        clean_env.setenv("SEARCH_MAX_PER_FILING", "-5")
        with pytest.raises(ValidationError, match="SEARCH_MAX_PER_FILING"):
            SearchSettings()

    @pytest.mark.security
    def test_over_fetch_factor_below_one_rejected(self, clean_env: pytest.MonkeyPatch) -> None:
        # A 0/negative multiplier would zero the candidate fetch and
        # starve retrieval. 1 is the floor (disables over-fetch).
        clean_env.setenv("SEARCH_RERANK_OVER_FETCH_FACTOR", "0")
        with pytest.raises(ValidationError, match=">= 1"):
            SearchSettings()


# ---------------------------------------------------------------------------
# EmbeddingSettings — provider validator + local-only knob guard
# ---------------------------------------------------------------------------


class TestEmbeddingSettingsDefaults:
    def test_defaults(self, clean_env: pytest.MonkeyPatch) -> None:
        s = EmbeddingSettings()
        # ``local`` is the default so an out-of-the-box install does not
        # require a hosted-provider credential to construct the settings.
        assert s.provider == "local"
        assert s.model_name == "google/embeddinggemma-300m"
        assert s.device == "auto"
        assert s.batch_size == 32
        assert s.idle_timeout_minutes == 0
        # Warm-up is opt-in: the default boot stays lazy (F25).
        assert s.warm_on_boot is False

    def test_env_override_hosted_provider(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("EMBEDDING_PROVIDER", "openai")
        clean_env.setenv("EMBEDDING_MODEL_NAME", "text-embedding-3-small")
        s = EmbeddingSettings()
        assert s.provider == "openai"
        assert s.model_name == "text-embedding-3-small"


class TestEmbeddingSettingsProviderValidator:
    """The ``provider`` field must refuse unknown registry names."""

    @pytest.mark.decision("D108")
    def test_unknown_provider_rejected(self, clean_env: pytest.MonkeyPatch) -> None:
        from sec_generative_search.providers.registry import ProviderRegistry, ProviderSurface

        clean_env.setenv("EMBEDDING_PROVIDER", "acme-corp")
        with pytest.raises(ValidationError) as exc_info:
            EmbeddingSettings()
        # The catalogue's refusal names the variable and the registry's
        # list, so a typo is fixable without hunting through docs; it never
        # echoes the configured value (D108).
        message = str(exc_info.value)
        assert "EMBEDDING_PROVIDER must be one of:" in message
        for entry in ProviderRegistry.all_entries(
            ProviderSurface.EMBEDDING, include_unavailable=True
        ):
            assert entry.name in message
        assert "acme-corp" not in message

    def test_empty_string_rejected(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("EMBEDDING_PROVIDER", "")
        with pytest.raises(ValidationError):
            EmbeddingSettings()

    def test_local_accepted_even_when_extra_missing(
        self,
        clean_env: pytest.MonkeyPatch,
    ) -> None:
        """``include_unavailable=True`` is what makes this work.

        A user may configure ``EMBEDDING_PROVIDER=local`` in ``.env``
        before installing ``[local-embeddings]``.  Settings load must
        still succeed — the factory surfaces a clear install hint when
        an embedder is actually built.
        """
        import importlib.util

        from sec_generative_search.providers.registry import ProviderRegistry

        real_find_spec = importlib.util.find_spec
        clean_env.setattr(
            importlib.util,
            "find_spec",
            lambda name, *a, **kw: (
                None if name == "sentence_transformers" else real_find_spec(name, *a, **kw)
            ),
        )
        ProviderRegistry._reset_availability_cache()

        clean_env.setenv("EMBEDDING_PROVIDER", "local")
        # No error — the validator accepts gated entries.
        s = EmbeddingSettings()
        assert s.provider == "local"

    def test_registry_is_the_source_of_truth(self, clean_env: pytest.MonkeyPatch) -> None:
        """Every registry-known embedding provider loads cleanly."""
        from sec_generative_search.providers.registry import (
            ProviderRegistry,
            ProviderSurface,
        )

        registered = {
            entry.name
            for entry in ProviderRegistry.all_entries(
                ProviderSurface.EMBEDDING, include_unavailable=True
            )
        }
        # A future new vendor must not require a manual test edit here —
        # the loop covers whatever the registry advertises.
        for name in registered:
            clean_env.setenv("EMBEDDING_PROVIDER", name)
            # Hosted providers need a compatible model slug; using the
            # provider's default removes the coupling with this test.
            clean_env.delenv("EMBEDDING_MODEL_NAME", raising=False)
            # For hosted providers we also need to use a valid model
            # from the provider's catalogue — use the local default for
            # 'local' and the registry-known default otherwise.
            cls = ProviderRegistry.all_entries(ProviderSurface.EMBEDDING, include_unavailable=True)
            model = next(
                (
                    e.provider_cls.default_model
                    for e in cls
                    if e.name == name and e.provider_cls.default_model
                ),
                None,
            )
            if model is not None:
                clean_env.setenv("EMBEDDING_MODEL_NAME", model)
            s = EmbeddingSettings()
            assert s.provider == name


_LOCAL_ONLY_RULE = next(
    check.rule for check in cat.CROSS_CHECKS if check.rule_id == "embedding-local-only-knobs"
)


class TestEmbeddingSettingsLocalOnlyKnobGuard:
    """Non-default local-only knobs must be rejected for hosted providers.

    The refusal is the catalogue's ``embedding-local-only-knobs`` rule text
    (D108): it names every local-only variable and carries no value.
    """

    def test_local_provider_accepts_local_knobs(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("EMBEDDING_PROVIDER", "local")
        clean_env.setenv("EMBEDDING_DEVICE", "cuda")
        clean_env.setenv("EMBEDDING_BATCH_SIZE", "64")
        clean_env.setenv("EMBEDDING_IDLE_TIMEOUT_MINUTES", "5")
        s = EmbeddingSettings()
        assert s.device == "cuda"
        assert s.batch_size == 64
        assert s.idle_timeout_minutes == 5

    def test_hosted_provider_rejects_device(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("EMBEDDING_PROVIDER", "openai")
        clean_env.setenv("EMBEDDING_MODEL_NAME", "text-embedding-3-small")
        clean_env.setenv("EMBEDDING_DEVICE", "cuda")
        with pytest.raises(ValidationError) as exc_info:
            EmbeddingSettings()
        assert _LOCAL_ONLY_RULE in str(exc_info.value)
        assert "cuda" not in str(exc_info.value)

    def test_hosted_provider_rejects_batch_size(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("EMBEDDING_PROVIDER", "openai")
        clean_env.setenv("EMBEDDING_MODEL_NAME", "text-embedding-3-small")
        clean_env.setenv("EMBEDDING_BATCH_SIZE", "128")
        with pytest.raises(ValidationError) as exc_info:
            EmbeddingSettings()
        assert _LOCAL_ONLY_RULE in str(exc_info.value)
        assert "128" not in str(exc_info.value)

    def test_hosted_provider_rejects_idle_timeout(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("EMBEDDING_PROVIDER", "openai")
        clean_env.setenv("EMBEDDING_MODEL_NAME", "text-embedding-3-small")
        clean_env.setenv("EMBEDDING_IDLE_TIMEOUT_MINUTES", "5")
        with pytest.raises(ValidationError) as exc_info:
            EmbeddingSettings()
        assert _LOCAL_ONLY_RULE in str(exc_info.value)

    def test_local_provider_accepts_warm_on_boot(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("EMBEDDING_PROVIDER", "local")
        clean_env.setenv("EMBEDDING_WARM_ON_BOOT", "true")
        assert EmbeddingSettings().warm_on_boot is True

    @pytest.mark.security
    @pytest.mark.decision("D108")
    def test_hosted_provider_rejects_warm_on_boot(self, clean_env: pytest.MonkeyPatch) -> None:
        """Warming a hosted embedder would be a keyed third-party call at
        every boot — refused at settings load, before any provider exists."""
        clean_env.setenv("EMBEDDING_PROVIDER", "openai")
        clean_env.setenv("EMBEDDING_MODEL_NAME", "text-embedding-3-small")
        clean_env.setenv("EMBEDDING_WARM_ON_BOOT", "true")
        with pytest.raises(ValidationError) as exc_info:
            EmbeddingSettings()
        assert _LOCAL_ONLY_RULE in str(exc_info.value)
        # Through the root load path too: the one the API lifespan calls.
        with pytest.raises(ValidationError) as exc_info:
            Settings()
        assert _LOCAL_ONLY_RULE in str(exc_info.value)

    @pytest.mark.decision("D108")
    def test_hosted_provider_refusal_quotes_the_rule_not_the_values(
        self, clean_env: pytest.MonkeyPatch
    ) -> None:
        """Several non-default knobs: one refusal, the rule's text, which
        names every local-only variable; none of the configured values."""
        clean_env.setenv("EMBEDDING_PROVIDER", "gemini")
        clean_env.setenv("EMBEDDING_MODEL_NAME", "text-embedding-004")
        clean_env.setenv("EMBEDDING_DEVICE", "cuda")
        clean_env.setenv("EMBEDDING_BATCH_SIZE", "128")
        clean_env.setenv("EMBEDDING_IDLE_TIMEOUT_MINUTES", "5")
        with pytest.raises(ValidationError) as exc_info:
            EmbeddingSettings()
        assert exc_info.value.error_count() == 1
        message = exc_info.value.errors()[0]["msg"]
        assert message == f"Value error, {_LOCAL_ONLY_RULE}"
        for key in (
            "EMBEDDING_DEVICE",
            "EMBEDDING_BATCH_SIZE",
            "EMBEDDING_IDLE_TIMEOUT_MINUTES",
            "EMBEDDING_WARM_ON_BOOT",
        ):
            assert key in message
        for value in ("cuda", "128", "gemini"):
            assert value not in str(exc_info.value)

    def test_hosted_provider_with_all_defaults_passes(self, clean_env: pytest.MonkeyPatch) -> None:
        """The guard only fires for *non-default* knobs."""
        clean_env.setenv("EMBEDDING_PROVIDER", "openai")
        clean_env.setenv("EMBEDDING_MODEL_NAME", "text-embedding-3-small")
        # device/batch_size/idle_timeout_minutes all left at defaults.
        s = EmbeddingSettings()
        assert s.provider == "openai"


@pytest.mark.security
class TestEmbeddingSettingsCredentialHygiene:
    """``EmbeddingSettings`` must never expose credential-shaped fields."""

    def test_no_credential_fields(self, clean_env: pytest.MonkeyPatch) -> None:
        # The same hint list the core-types security test uses — keep in
        # sync so a future rename can only widen the guard.
        bad = ("api_key", "secret", "password", "credential", "bearer", "auth_token")
        for name in EmbeddingSettings.model_fields:
            for hint in bad:
                assert hint not in name.lower(), (
                    f"EmbeddingSettings.{name} looks credential-bearing; "
                    f"credentials must not live on settings."
                )


# ---------------------------------------------------------------------------
# Settings composition
# ---------------------------------------------------------------------------


class TestSettingsComposition:
    def test_all_sections_present(self, clean_env: pytest.MonkeyPatch) -> None:
        s = reload_settings()
        # Existing sections (carried over)
        assert s.edgar is not None
        assert s.embedding is not None
        assert s.chunking is not None
        assert s.database is not None
        assert s.search is not None
        assert s.api is not None
        # New sections
        assert isinstance(s.llm, LLMSettings)
        assert isinstance(s.provider, ProviderSettings)
        assert isinstance(s.rag, RAGSettings)

    def test_singleton_returns_same_instance_until_reload(
        self,
        clean_env: pytest.MonkeyPatch,
    ) -> None:
        from sec_generative_search.config.settings import get_settings

        first = get_settings()
        second = get_settings()
        assert first is second

        reloaded = reload_settings()
        assert reloaded is not first


# ---------------------------------------------------------------------------
# DatabaseSettings security — path traversal + encryption key resolution
# ---------------------------------------------------------------------------


@pytest.mark.security
class TestDatabasePathSecurity:
    """Security: DB_*_PATH env vars must not escape the working directory."""

    def test_relative_path_inside_cwd_allowed(
        self,
        clean_env: pytest.MonkeyPatch,
    ) -> None:
        clean_env.setenv("DB_CHROMA_PATH", "./data/chroma_db")
        clean_env.setenv("DB_METADATA_DB_PATH", "./data/metadata.sqlite")
        # Should not raise.
        DatabaseSettings()

    def test_absolute_path_outside_cwd_rejected(
        self,
        clean_env: pytest.MonkeyPatch,
    ) -> None:
        clean_env.setenv("DB_CHROMA_PATH", "/tmp/escape_chroma")  # noqa: S108
        with pytest.raises(ValueError, match="outside the project directory"):
            DatabaseSettings()

    def test_relative_traversal_rejected(
        self,
        clean_env: pytest.MonkeyPatch,
    ) -> None:
        clean_env.setenv("DB_CHROMA_PATH", "../../../etc/sneaky_chroma")
        with pytest.raises(ValueError, match="outside the project directory"):
            DatabaseSettings()

    def test_symlink_in_path_rejected(
        self,
        clean_env: pytest.MonkeyPatch,
    ) -> None:
        """A symlink in the database path must be refused.

        We make the symlink target stay INSIDE cwd so the prior
        "outside project" check passes — isolating the symlink check
        as the one that fires.
        """
        cwd = Path.cwd()
        host_dir = cwd / "_test_symlink_host"
        real_target = cwd / "_test_symlink_target"
        host_dir.mkdir(exist_ok=True)
        real_target.mkdir(exist_ok=True)
        link = host_dir / "link"
        try:
            if link.exists() or link.is_symlink():
                link.unlink()
            link.symlink_to(real_target)

            clean_env.setenv("DB_CHROMA_PATH", str(link / "chroma_db"))
            with pytest.raises(ValueError, match="symlink"):
                DatabaseSettings()
        finally:
            if link.is_symlink():
                link.unlink()
            if host_dir.exists():
                host_dir.rmdir()
            if real_target.exists():
                real_target.rmdir()


class TestDatabaseDeploymentProfile:
    """Profile-driven defaults for ``max_filings`` and ``retention_max_age_days``.

    The contract: the deployment profile fills in unset fields from the
    profile-defaults table; explicit env vars always win.  Local
    profile preserves the historical static defaults so existing
    operators see zero behavioural change.
    """

    def test_local_default_preserves_historical_behaviour(
        self,
        clean_env: pytest.MonkeyPatch,
    ) -> None:
        s = DatabaseSettings()
        assert s.deployment_profile == "local"
        assert s.max_filings == 2500
        assert s.retention_max_age_days == 0

    def test_team_profile_supplies_defaults(
        self,
        clean_env: pytest.MonkeyPatch,
    ) -> None:
        clean_env.setenv("DB_DEPLOYMENT_PROFILE", "team")
        # Team default for credential persistence is True, which requires
        # SQLCipher.  Disable here so this test stays focused on
        # max_filings / retention defaults — the persistence default is
        # covered separately.
        clean_env.setenv("DB_PERSIST_PROVIDER_CREDENTIALS", "false")
        s = DatabaseSettings()
        assert s.deployment_profile == "team"
        assert s.max_filings == 10000
        assert s.retention_max_age_days == 90

    def test_cloud_profile_supplies_defaults(
        self,
        clean_env: pytest.MonkeyPatch,
    ) -> None:
        clean_env.setenv("DB_DEPLOYMENT_PROFILE", "cloud")
        clean_env.setenv("DB_PERSIST_PROVIDER_CREDENTIALS", "false")
        s = DatabaseSettings()
        assert s.deployment_profile == "cloud"
        assert s.max_filings == 10000
        assert s.retention_max_age_days == 30

    def test_explicit_max_filings_wins_over_profile(
        self,
        clean_env: pytest.MonkeyPatch,
    ) -> None:
        clean_env.setenv("DB_DEPLOYMENT_PROFILE", "team")
        clean_env.setenv("DB_PERSIST_PROVIDER_CREDENTIALS", "false")
        clean_env.setenv("DB_MAX_FILINGS", "20000")
        s = DatabaseSettings()
        assert s.max_filings == 20000
        # Retention still pulled from profile defaults — only the
        # explicitly-overridden field bypasses the profile.
        assert s.retention_max_age_days == 90

    def test_explicit_retention_zero_disables_eviction_in_team(
        self,
        clean_env: pytest.MonkeyPatch,
    ) -> None:
        """Operator opts a team-sized deployment out of eviction."""
        clean_env.setenv("DB_DEPLOYMENT_PROFILE", "team")
        clean_env.setenv("DB_PERSIST_PROVIDER_CREDENTIALS", "false")
        clean_env.setenv("DB_RETENTION_MAX_AGE_DAYS", "0")
        s = DatabaseSettings()
        assert s.retention_max_age_days == 0
        assert s.max_filings == 10000

    def test_explicit_retention_overrides_cloud_profile(
        self,
        clean_env: pytest.MonkeyPatch,
    ) -> None:
        clean_env.setenv("DB_DEPLOYMENT_PROFILE", "cloud")
        clean_env.setenv("DB_PERSIST_PROVIDER_CREDENTIALS", "false")
        clean_env.setenv("DB_RETENTION_MAX_AGE_DAYS", "7")
        s = DatabaseSettings()
        assert s.retention_max_age_days == 7

    def test_unknown_profile_rejected(
        self,
        clean_env: pytest.MonkeyPatch,
    ) -> None:
        clean_env.setenv("DB_DEPLOYMENT_PROFILE", "edge")
        with pytest.raises(ValidationError, match="DB_DEPLOYMENT_PROFILE"):
            DatabaseSettings()

    @pytest.mark.security
    def test_negative_retention_rejected(
        self,
        clean_env: pytest.MonkeyPatch,
    ) -> None:
        """Defence-in-depth: a negative cutoff would invert the WHERE clause
        and delete recent filings.  Rejected at settings load."""
        clean_env.setenv("DB_RETENTION_MAX_AGE_DAYS", "-1")
        with pytest.raises(ValidationError, match=">= 0"):
            DatabaseSettings()


class TestProviderCredentialPersistenceToggle:
    """``DB_PERSIST_PROVIDER_CREDENTIALS`` toggle behaviour."""

    def test_local_profile_defaults_to_off(self, clean_env: pytest.MonkeyPatch) -> None:
        s = DatabaseSettings()
        assert s.persist_provider_credentials is False

    def test_team_profile_defaults_to_on_with_sqlcipher(
        self,
        clean_env: pytest.MonkeyPatch,
    ) -> None:
        clean_env.setenv("DB_DEPLOYMENT_PROFILE", "team")
        clean_env.setenv("DB_ENCRYPTION_KEY", "team-key-not-a-secret")
        s = DatabaseSettings()
        assert s.persist_provider_credentials is True

    def test_cloud_profile_defaults_to_on_with_sqlcipher(
        self,
        clean_env: pytest.MonkeyPatch,
    ) -> None:
        clean_env.setenv("DB_DEPLOYMENT_PROFILE", "cloud")
        clean_env.setenv("DB_ENCRYPTION_KEY", "cloud-key-not-a-secret")
        s = DatabaseSettings()
        assert s.persist_provider_credentials is True

    def test_explicit_true_wins_over_local_default(
        self,
        clean_env: pytest.MonkeyPatch,
    ) -> None:
        clean_env.setenv("DB_PERSIST_PROVIDER_CREDENTIALS", "true")
        clean_env.setenv("DB_ENCRYPTION_KEY", "key-not-a-secret")
        s = DatabaseSettings()
        assert s.persist_provider_credentials is True

    def test_explicit_false_wins_over_team_default(
        self,
        clean_env: pytest.MonkeyPatch,
    ) -> None:
        """Operator opts a team deployment out of the encrypted store.

        For example, they may want in-memory-only sessions for stricter
        security.
        """
        clean_env.setenv("DB_DEPLOYMENT_PROFILE", "team")
        clean_env.setenv("DB_PERSIST_PROVIDER_CREDENTIALS", "false")
        s = DatabaseSettings()
        assert s.persist_provider_credentials is False

    @pytest.mark.security
    def test_persist_true_without_sqlcipher_rejected(
        self,
        clean_env: pytest.MonkeyPatch,
    ) -> None:
        """The encrypted store must never write to a plaintext SQLite
        file.  Settings load is the load-bearing refusal seam — without
        it, the operator could inadvertently store provider keys
        unencrypted."""
        clean_env.setenv("DB_PERSIST_PROVIDER_CREDENTIALS", "true")
        # No encryption key.
        with pytest.raises(ValidationError, match="requires SQLCipher"):
            DatabaseSettings()

    def test_persist_true_with_key_file_path_resolves(
        self,
        clean_env: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """The persistence guard must run *after* ``encryption_key`` has
        been resolved from ``encryption_key_file`` — otherwise an
        operator who configures only the file path would be falsely
        rejected.  Pin the validator ordering with a behavioural test."""
        key_file = tmp_path / "db.key"
        key_file.write_text("file-key-not-a-secret\n")
        clean_env.setenv("DB_PERSIST_PROVIDER_CREDENTIALS", "true")
        clean_env.setenv("DB_ENCRYPTION_KEY_FILE", str(key_file))
        s = DatabaseSettings()
        assert s.persist_provider_credentials is True
        assert s.encryption_key == "file-key-not-a-secret"


@pytest.mark.security
class TestEncryptionKeyResolution:
    """Security: DB_ENCRYPTION_KEY / DB_ENCRYPTION_KEY_FILE mutual exclusion
    and file validation — prevents silent misconfiguration of the at-rest
    encryption key.
    """

    def test_direct_key_used(self) -> None:
        assert resolve_encryption_key_from_values("secret", None) == "secret"

    def test_no_source_returns_none(self) -> None:
        assert resolve_encryption_key_from_values(None, None) is None

    def test_both_sources_is_error(self) -> None:
        with pytest.raises(ValueError, match="mutually exclusive"):
            resolve_encryption_key_from_values("secret", "/some/file")

    def test_key_file_read(self, tmp_path: Path) -> None:
        key_file = tmp_path / "db.key"
        key_file.write_text("my-secret-key\n")
        assert resolve_encryption_key_from_values(None, str(key_file)) == "my-secret-key"

    def test_key_file_missing_is_error(self, tmp_path: Path) -> None:
        missing = tmp_path / "nonexistent.key"
        with pytest.raises(ValueError, match="does not exist"):
            resolve_encryption_key_from_values(None, str(missing))

    def test_key_file_empty_is_error(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty.key"
        empty.write_text("")
        with pytest.raises(ValueError, match="empty"):
            resolve_encryption_key_from_values(None, str(empty))

    def test_key_file_is_directory_is_error(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="not a file"):
            resolve_encryption_key_from_values(None, str(tmp_path))


# ---------------------------------------------------------------------------
# ApiSettings — empty-string normalisation (security-adjacent)
# ---------------------------------------------------------------------------


@pytest.mark.security
class TestApiSettings:
    def test_empty_string_api_key_becomes_none(
        self,
        clean_env: pytest.MonkeyPatch,
    ) -> None:
        """An empty API_KEY must NOT accidentally enable a zero-length credential."""
        clean_env.setenv("API_KEY", "")
        s = Settings()
        assert s.api.key is None
        assert s.api.admin_key is None


@pytest.mark.security
class TestAuthPepperResolution:
    """Security: API_AUTH_PEPPER / API_AUTH_PEPPER_FILE mutual exclusion and
    file validation — mirrors the encryption-key contract byte-for-byte so
    the operator story (Scenario A inline / Scenario B+C file-mount) carries
    over without a second mental model.
    """

    def test_direct_pepper_used(self) -> None:
        assert resolve_auth_pepper_from_values("pepper-not-a-secret", None) == "pepper-not-a-secret"

    def test_no_source_returns_none(self) -> None:
        assert resolve_auth_pepper_from_values(None, None) is None

    def test_both_sources_is_error(self) -> None:
        with pytest.raises(ValueError, match="mutually exclusive"):
            resolve_auth_pepper_from_values("pepper-not-a-secret", "/some/file")

    def test_pepper_file_read(self, tmp_path: Path) -> None:
        pepper_file = tmp_path / "pepper.key"
        pepper_file.write_text("file-pepper-not-a-secret\n")
        assert resolve_auth_pepper_from_values(None, str(pepper_file)) == "file-pepper-not-a-secret"

    def test_pepper_file_missing_is_error(self, tmp_path: Path) -> None:
        missing = tmp_path / "nonexistent.key"
        with pytest.raises(ValueError, match="does not exist"):
            resolve_auth_pepper_from_values(None, str(missing))

    def test_pepper_file_empty_is_error(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty.key"
        empty.write_text("")
        with pytest.raises(ValueError, match="empty"):
            resolve_auth_pepper_from_values(None, str(empty))

    def test_pepper_file_is_directory_is_error(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="not a file"):
            resolve_auth_pepper_from_values(None, str(tmp_path))

    def test_empty_string_auth_pepper_becomes_none(
        self,
        clean_env: pytest.MonkeyPatch,
    ) -> None:
        """An empty API_AUTH_PEPPER must not authenticate the empty HMAC."""
        clean_env.setenv("API_AUTH_PEPPER", "")
        s = ApiSettings()
        assert s.auth_pepper is None

    def test_pepper_resolved_through_file_at_settings_load(
        self,
        clean_env: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """File-path indirection must surface the resolved pepper on the
        loaded ``ApiSettings`` so downstream callers (UserStore, auth
        routes) read it as a plain string."""
        pepper_file = tmp_path / "pepper.key"
        pepper_file.write_text("file-pepper-not-a-secret\n")
        clean_env.setenv("API_AUTH_PEPPER_FILE", str(pepper_file))
        s = ApiSettings()
        assert s.auth_pepper == "file-pepper-not-a-secret"

    def test_pepper_both_sources_rejected_at_settings_load(
        self,
        clean_env: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Operator setting both env vars must be a hard fail, not silently
        prefer one — same contract as DB_ENCRYPTION_KEY."""
        pepper_file = tmp_path / "pepper.key"
        pepper_file.write_text("file-pepper-not-a-secret\n")
        clean_env.setenv("API_AUTH_PEPPER", "inline-pepper-not-a-secret")
        clean_env.setenv("API_AUTH_PEPPER_FILE", str(pepper_file))
        with pytest.raises(ValidationError, match="mutually exclusive"):
            ApiSettings()


@pytest.mark.security
class TestCorsWildcardRejection:
    """Security (L2): ``API_CORS_ORIGINS`` must never carry ``*``.

    Starlette's ``CORSMiddleware`` treats ``allow_origins=["*"]`` with
    ``allow_credentials=True`` specially: it reflects the requesting
    ``Origin`` back and sets ``Access-Control-Allow-Credentials: true``,
    so any site could read credentialed cross-origin responses.  The
    shipped default is safe; the guard exists so an operator reaching
    for the "just make it work" wildcard fails at boot instead.

    The same list is the WebSocket ``Origin`` allow-list
    (``api/websocket.py::_is_origin_allowed``), so the rejection is
    unconditional rather than gated on whether auth is enabled.

    Note on env shapes: pydantic-settings decodes a ``list[str]`` field
    from JSON, so a bare ``API_CORS_ORIGINS=*`` never reaches the
    validator — it raises ``SettingsError`` at source-decode time, which
    is also fail-closed.  ``'["*"]'`` is the only shape that would
    otherwise produce a live wildcard, and that is what this guard
    catches.
    """

    def test_default_origins_are_not_wildcard(self, clean_env: pytest.MonkeyPatch) -> None:
        assert ApiSettings().cors_origins == ["http://localhost:3000"]

    def test_wildcard_only_list_rejected(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("API_CORS_ORIGINS", '["*"]')
        with pytest.raises(ValidationError, match="must not contain"):
            ApiSettings()

    def test_wildcard_alongside_real_origin_rejected(self, clean_env: pytest.MonkeyPatch) -> None:
        """A wildcard anywhere in the list is still a wildcard to Starlette."""
        clean_env.setenv("API_CORS_ORIGINS", '["https://app.example", "*"]')
        with pytest.raises(ValidationError, match="must not contain"):
            ApiSettings()

    def test_padded_wildcard_rejected(self, clean_env: pytest.MonkeyPatch) -> None:
        """Whitespace must not smuggle the entry past the guard."""
        clean_env.setenv("API_CORS_ORIGINS", '[" * "]')
        with pytest.raises(ValidationError, match="must not contain"):
            ApiSettings()

    def test_real_origins_still_load(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("API_CORS_ORIGINS", '["https://app.example", "https://ops.example"]')
        assert ApiSettings().cors_origins == ["https://app.example", "https://ops.example"]

    def test_origin_merely_containing_a_star_is_allowed(
        self, clean_env: pytest.MonkeyPatch
    ) -> None:
        """The guard matches the wildcard entry exactly — it is not a
        substring ban, which would reject legitimate (if unusual) values."""
        clean_env.setenv("API_CORS_ORIGINS", '["https://a*b.example"]')
        assert ApiSettings().cors_origins == ["https://a*b.example"]

    def test_root_settings_load_also_rejects(self, clean_env: pytest.MonkeyPatch) -> None:
        """The guard must fire through the nested ``Settings()`` path too —
        that is the one the API factory actually calls."""
        clean_env.setenv("API_CORS_ORIGINS", '["*"]')
        with pytest.raises(ValidationError, match="must not contain"):
            Settings()


# ---------------------------------------------------------------------------
# F35 — dead settings removed; every remaining field has a reader
# ---------------------------------------------------------------------------

_REMOVED_KNOBS = {
    "LLM_TEMPERATURE": "0.7",
    "LLM_STREAMING": "false",
    "PROVIDER_COST_TRACKING_ENABLED": "false",
    "RAG_CITATION_MODE": "footnote",
    "RAG_DEFAULT_ANSWER_MODE": "analytical",
    "HUGGING_FACE_TOKEN": "hf_not_read_anywhere",  # pragma: allowlist secret
    "API_HOST": "0.0.0.0",  # noqa: S104 - a value the settings must ignore
    "API_PORT": "9999",
}


class TestRemovedKnobsAreIgnored:
    """Deleting a field must not turn an operator's old ``.env`` line into a
    boot failure: the root model is ``extra="ignore"`` and nested models only
    read their declared fields.  The value must not land on the model."""

    def test_settings_still_load_with_removed_knobs_set(
        self, clean_env: pytest.MonkeyPatch
    ) -> None:
        for key, value in _REMOVED_KNOBS.items():
            clean_env.setenv(key, value)
        s = Settings()
        dumped = repr(s.model_dump())
        for value in ("hf_not_read_anywhere", "footnote", "analytical", "9999"):
            assert value not in dumped
        for gone in ("log_file", "hugging_face"):
            assert gone not in Settings.model_fields
        assert "temperature" not in LLMSettings.model_fields
        assert "streaming" not in LLMSettings.model_fields
        assert "cost_tracking_enabled" not in ProviderSettings.model_fields
        assert {"citation_mode", "default_answer_mode"}.isdisjoint(RAGSettings.model_fields)
        assert {"host", "port"}.isdisjoint(ApiSettings.model_fields)


# Fields read only inside ``config/`` itself: by a validator in
# ``settings.py``, or by a cross-check in the settings catalogue.
_READER_ALLOW_LIST = {
    ("database", "encryption_key_file"): "resolved into encryption_key by a validator",
    ("api", "auth_pepper_file"): "resolved into auth_pepper by a validator",
    ("local_llm", "allow_non_local"): "read by the catalogue's loopback cross-check",
    ("api", "demo_reset_token_file"): "resolved into demo_reset_token by a validator",
}


class TestEverySettingHasAReader:
    """F35 lock, extended to the settings catalogue (D108): a setting
    nothing reads is a decoy knob.

    The 2026-09-16 audit, and two addenda after it, each found fields that
    were validated and documented but read by nothing
    (``EMBEDDING_DEVICE``, ``PROVIDER_TIMEOUT``, ``HUGGING_FACE_TOKEN``, …).
    Every catalogue entry is a settings field and every settings field is a
    catalogue entry; each must be read through a settings object somewhere
    in ``src/`` outside ``config/`` (the catalogue's own cross-checks do not
    count), or be on the reviewed allow-list above.
    """

    @staticmethod
    def _source_lines() -> list[str]:
        root = Path(__file__).resolve().parents[2] / "src" / "sec_generative_search"
        lines: list[str] = []
        for path in root.rglob("*.py"):
            if path.parent.name == "config":
                continue
            lines.extend(path.read_text(encoding="utf-8").splitlines())
        return lines

    @pytest.mark.decision("D108")
    def test_catalogue_entries_are_exactly_the_settings_fields(self) -> None:
        fields: set[tuple[str, str]] = set()
        for section, info in Settings.model_fields.items():
            model = info.default_factory
            assert model is not None
            fields.update((section, field) for field in model.model_fields)
        entries = {(entry.section, entry.field) for entry in cat.ENTRIES}
        assert entries == fields
        # The catalogue key is the variable pydantic-settings reads.
        for entry in cat.ENTRIES:
            model = Settings.model_fields[entry.section].default_factory
            assert model is not None
            prefix = model.model_config.get("env_prefix", "")
            assert f"{prefix}{entry.field}".upper() == entry.key

    @pytest.mark.decision("D108")
    def test_every_field_is_read(self) -> None:
        import re

        lines = self._source_lines()
        unread: list[str] = []
        for entry in cat.ENTRIES:
            section, field = entry.section, entry.field
            if (section, field) in _READER_ALLOW_LIST:
                continue
            pattern = re.compile(
                rf"(\b{section}|_{section}_settings|{section}_settings|\bsettings|\bs|\bcfg)"
                rf"\.{field}\b|getattr\([^)]*[\"']{field}[\"']"
            )
            if not any(pattern.search(line) for line in lines):
                unread.append(entry.key)
        assert unread == [], f"catalogue entries with no reader in src/: {unread}"

    @pytest.mark.decision("D108")
    def test_allow_listed_fields_are_really_consumed_in_config(self) -> None:
        text = (
            Path(__file__).resolve().parents[2] / "src/sec_generative_search/config/settings.py"
        ).read_text(encoding="utf-8")
        cross_checked = {key for check in cat.CROSS_CHECKS for key in check.keys}
        for (section, field), _why in _READER_ALLOW_LIST.items():
            key = f"{cat.SECTION_PREFIX[section]}{field}".upper()
            consumed = text.count(f"self.{field}") + text.count(f'"{field}"')
            assert consumed >= 1 or key in cross_checked, field

    @pytest.mark.decision("D108")
    def test_every_provider_key_has_a_reader(self) -> None:
        """The provider-key variables are read through the catalogue only:
        ``read_provider_default_key`` has a caller outside ``config/``, and
        every variable belongs to a registered provider."""
        from sec_generative_search.providers.registry import ProviderRegistry

        assert any("read_provider_default_key(" in line for line in self._source_lines())
        registered = {
            entry.name for entry in ProviderRegistry.all_entries(include_unavailable=True)
        }
        assert {entry.provider for entry in cat.PROVIDER_KEYS} <= registered


# Variables .env.example may advertise that are read outside ``Settings``:
# ``core/logging.py`` reads LOG_* from os.environ by design, the factory reads
# HF_TOKEN[_FILE], and edgartools reads its own rate-limit variable.
_EXTERNAL_ENV_KNOBS = frozenset(
    {
        "LOG_LEVEL",
        "LOG_FORMAT",
        "LOG_REDACT_QUERIES",
        "LOG_FILE_PATH",
        "LOG_FILE_MAX_BYTES",
        "LOG_FILE_BACKUP_COUNT",
        "HF_TOKEN",
        "HF_TOKEN_FILE",
        "EDGAR_RATE_LIMIT_PER_SEC",
    }
)


def test_env_example_advertises_only_real_knobs() -> None:
    """F35: ``.env.example`` listed ``API_INGEST_COOLDOWN_SECONDS`` (never a
    setting) and ``API_HOST`` / ``API_PORT`` (read by nothing).  Every key it
    shows, commented or not, must be a settings env var or a named external."""
    import re

    real: set[str] = set()
    for info in Settings.model_fields.values():
        model = info.default_factory
        assert model is not None
        prefix = model.model_config.get("env_prefix", "")
        real.update(f"{prefix}{field}".upper() for field in model.model_fields)
    text = (Path(__file__).resolve().parents[2] / ".env.example").read_text(encoding="utf-8")
    advertised = set(re.findall(r"^#?\s*([A-Z][A-Z0-9_]+)=", text, re.MULTILINE))
    assert advertised, "no keys parsed from .env.example"
    assert sorted(advertised - real - _EXTERNAL_ENV_KNOBS) == []


@pytest.mark.security
class TestDemoResetToken:
    """F27: ``API_DEMO_RESET_TOKEN`` gates the in-API demo reset.  Fail-closed
    at load: never outside demo mode, never short, one source only — and no
    error message ever carries the value."""

    _TOKEN = "demo-reset-token-0123456789abcdefghij"  # pragma: allowlist secret

    def test_token_with_demo_mode_loads(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("API_DEMO_MODE", "true")
        clean_env.setenv("API_DEMO_RESET_TOKEN", self._TOKEN)
        assert ApiSettings().demo_reset_token == self._TOKEN

    def test_unset_and_empty_mean_disabled(self, clean_env: pytest.MonkeyPatch) -> None:
        assert ApiSettings().demo_reset_token is None
        clean_env.setenv("API_DEMO_RESET_TOKEN", "")
        assert ApiSettings().demo_reset_token is None

    def test_token_without_demo_mode_is_refused(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("API_DEMO_RESET_TOKEN", self._TOKEN)
        with pytest.raises(ValueError, match="API_DEMO_MODE") as excinfo:
            ApiSettings()
        assert self._TOKEN not in str(excinfo.value)

    def test_short_token_is_refused(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("API_DEMO_MODE", "true")
        clean_env.setenv("API_DEMO_RESET_TOKEN", "too-short-token")
        with pytest.raises(ValueError, match="at least 32") as excinfo:
            ApiSettings()
        assert "too-short-token" not in str(excinfo.value)

    def test_value_and_file_are_mutually_exclusive(
        self, clean_env: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        token_file = tmp_path / "token"
        token_file.write_text(self._TOKEN)
        clean_env.setenv("API_DEMO_MODE", "true")
        clean_env.setenv("API_DEMO_RESET_TOKEN", self._TOKEN)
        clean_env.setenv("API_DEMO_RESET_TOKEN_FILE", str(token_file))
        with pytest.raises(ValueError, match="mutually exclusive"):
            ApiSettings()

    def test_file_form_resolves(self, clean_env: pytest.MonkeyPatch, tmp_path: Path) -> None:
        token_file = tmp_path / "token"
        token_file.write_text(self._TOKEN + "\n")
        clean_env.setenv("API_DEMO_MODE", "true")
        clean_env.setenv("API_DEMO_RESET_TOKEN_FILE", str(token_file))
        assert ApiSettings().demo_reset_token == self._TOKEN


@pytest.mark.security
class TestValidationErrorsNeverEchoConfiguredValues:
    """A settings validation error is a boot failure, printed to the container
    log.  Pydantic renders the model input in it (``input_value={...}``) —
    in full for a small input, middle-truncated to its *tail* for a large one
    — so without ``hide_input_in_errors`` a misconfigured deployment wrote
    its API / admin keys, pepper or SQLCipher key into the log."""

    # Random-looking so no 5-character window can occur in an English error.
    _API_KEY = "Zq7rXv9Lm2Wn4Pk8Rt6Yh3Gd5Fs1Jb0Qc"  # pragma: allowlist secret
    _DB_KEY = "Hx4Tq9Vb2Nm7Kw3Rj8Pf5Ld1Gz6Yc0Sa"  # pragma: allowlist secret

    @staticmethod
    def _pieces(secret: str, size: int = 5) -> set[str]:
        return {secret[i : i + size] for i in range(len(secret) - size + 1)}

    def test_every_settings_model_hides_its_input(self) -> None:
        models = [Settings] + [
            info.default_factory
            for info in Settings.model_fields.values()
            if info.default_factory is not None
        ]
        assert len(models) >= 11
        for model in models:
            assert model.model_config.get("hide_input_in_errors") is True, model.__name__

    def test_api_error_carries_no_piece_of_a_key(self, clean_env: pytest.MonkeyPatch) -> None:
        clean_env.setenv("API_KEY", self._API_KEY)
        clean_env.setenv("API_CORS_ORIGINS", '["*"]')
        with pytest.raises(ValueError) as excinfo:
            ApiSettings()
        rendered = str(excinfo.value)
        assert "API_CORS_ORIGINS" in rendered  # the useful part survives
        assert not any(piece in rendered for piece in self._pieces(self._API_KEY))

    def test_database_error_carries_no_piece_of_the_key(
        self, clean_env: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # A model-level failure (key + key file both set) — the kind whose
        # error renders the whole input dict, key included.
        key_file = tmp_path / "db.key"
        key_file.write_text("unused-file-key-value")
        clean_env.setenv("DB_ENCRYPTION_KEY", self._DB_KEY)
        clean_env.setenv("DB_ENCRYPTION_KEY_FILE", str(key_file))
        with pytest.raises(ValueError, match="mutually exclusive") as excinfo:
            DatabaseSettings()
        assert not any(piece in str(excinfo.value) for piece in self._pieces(self._DB_KEY))

    # SV-F12: the validators that stay outside the catalogue name the
    # variable, never the URL or the path.
    _URL_PASSWORD = "Pq9xV4mT7kL2Rw8N"  # pragma: allowlist secret

    @pytest.mark.decision("D014", "D108")
    @pytest.mark.parametrize(
        "base_url",
        [
            "ftp://admin:Pq9xV4mT7kL2Rw8N@127.0.0.1/v1",  # pragma: allowlist secret
            "http://admin:Pq9xV4mT7kL2Rw8N@/v1",  # pragma: allowlist secret
        ],
    )
    def test_local_llm_url_error_carries_no_credential(
        self, clean_env: pytest.MonkeyPatch, base_url: str
    ) -> None:
        clean_env.setenv("LOCAL_LLM_BASE_URL", base_url)
        for build in (LocalLLMSettings, Settings):
            with pytest.raises(ValidationError) as excinfo:
                build()
            rendered = str(excinfo.value)
            assert "LOCAL_LLM_BASE_URL must" in rendered
            assert self._URL_PASSWORD not in rendered
            assert "admin" not in rendered

    @pytest.mark.decision("D014", "D108")
    @pytest.mark.parametrize(
        "env", ["DB_METADATA_DB_PATH", "DB_CHROMA_PATH", "PROVIDER_CATALOGUE_OVERLAY_PATH"]
    )
    def test_path_error_carries_no_path(self, clean_env: pytest.MonkeyPatch, env: str) -> None:
        clean_env.setenv(env, "/sv-f12-decoy-dir/outside/file")
        with pytest.raises(ValidationError) as excinfo:
            Settings()
        rendered = str(excinfo.value)
        assert f"{env} resolves outside the project directory" in rendered
        assert "sv-f12-decoy-dir" not in rendered

    @pytest.mark.decision("D014", "D108")
    def test_symlink_error_carries_no_path(
        self, clean_env: pytest.MonkeyPatch, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / "sv-f12-real").mkdir()
        (tmp_path / "sv-f12-link").symlink_to(tmp_path / "sv-f12-real")
        clean_env.setenv("DB_METADATA_DB_PATH", "sv-f12-link/metadata.sqlite")
        with pytest.raises(ValidationError) as excinfo:
            DatabaseSettings()
        rendered = str(excinfo.value)
        assert "DB_METADATA_DB_PATH passes through a symlink" in rendered
        assert "sv-f12-link" not in rendered

    @pytest.mark.decision("D014", "D108")
    def test_secret_file_errors_carry_no_path(
        self, clean_env: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        empty = tmp_path / "sv-f12-empty.key"
        empty.write_text("\n")
        for path in (tmp_path / "sv-f12-missing.key", tmp_path, empty):
            clean_env.setenv("DB_ENCRYPTION_KEY_FILE", str(path))
            with pytest.raises(ValidationError) as excinfo:
                DatabaseSettings()
            rendered = str(excinfo.value)
            assert "DB_ENCRYPTION_KEY_FILE " in rendered
            assert str(tmp_path) not in rendered


@pytest.mark.security
@pytest.mark.decision("D005", "D014")
class TestRootLoadAcceptsFileSecrets:
    """SV-F11: every secret is a file (D5, D14), so the root ``Settings()``,
    the load ``get_settings()`` runs at API and CLI start, must accept the
    ``*_FILE`` form.  The root used to re-validate each nested model, which
    re-ran its resolver on an already-resolved secret and refused it as
    "mutually exclusive" with its own file."""

    _DB_KEY = "Tn6Rv2Xq8Lm4Wk0Pz7Hc3Gb9Jd5Fs1Ya"  # pragma: allowlist secret
    _PEPPER = "Bq3Nz7Kx1Vm5Rt9Lc2Hw6Pj0Gd4Sf8Ye"  # pragma: allowlist secret
    _TOKEN = "root-load-demo-reset-token-0123456789abcdef"  # pragma: allowlist secret

    def _write(self, tmp_path: Path, name: str, value: str) -> str:
        path = tmp_path / name
        path.write_text(value + "\n")
        return str(path)

    def test_root_load_reads_every_file_secret(
        self, clean_env: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        clean_env.setenv("DB_ENCRYPTION_KEY_FILE", self._write(tmp_path, "db.key", self._DB_KEY))
        clean_env.setenv("API_AUTH_PEPPER_FILE", self._write(tmp_path, "pepper", self._PEPPER))
        clean_env.setenv("API_DEMO_MODE", "true")
        clean_env.setenv(
            "API_DEMO_RESET_TOKEN_FILE", self._write(tmp_path, "demo.token", self._TOKEN)
        )
        settings = reload_settings()
        assert settings.database.encryption_key == self._DB_KEY
        assert settings.api.auth_pepper == self._PEPPER
        assert settings.api.demo_reset_token == self._TOKEN

    @pytest.mark.parametrize(
        ("env", "name"),
        [("DB_ENCRYPTION_KEY_FILE", "db.key"), ("API_AUTH_PEPPER_FILE", "pepper")],
    )
    def test_each_file_secret_alone_loads_at_the_root(
        self, clean_env: pytest.MonkeyPatch, tmp_path: Path, env: str, name: str
    ) -> None:
        clean_env.setenv(env, self._write(tmp_path, name, self._DB_KEY))
        Settings()

    def test_value_and_file_together_are_still_refused_at_the_root(
        self, clean_env: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        clean_env.setenv("DB_ENCRYPTION_KEY", self._DB_KEY)
        clean_env.setenv("DB_ENCRYPTION_KEY_FILE", self._write(tmp_path, "db.key", self._DB_KEY))
        with pytest.raises(ValidationError, match="mutually exclusive"):
            Settings()

    def test_every_nested_section_is_validated_once_by_its_factory(self) -> None:
        for section, info in Settings.model_fields.items():
            assert info.default_factory is not None, section
            assert info.validate_default is False, section
