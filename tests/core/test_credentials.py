"""Tests for :mod:`sec_generative_search.core.credentials`.

Coverage:

- Resolver chain composition — first-hit-wins, ``None`` propagation,
  empty resolver list.
- ``encrypted_user_resolver`` — adapts the
  credential store to the ``ApiKeyResolver`` shape.
- ``validate_credential`` — happy path, ``ProviderAuthError`` collapses
  to ``False``, non-auth ``ProviderError`` propagates, type-checks
  ``surface``.
- Security: every credential touch surfaces only a masked tail in
  audit logs; raw key never appears in ``__repr__`` / exceptions /
  resolver outputs that should not return it.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest

from sec_generative_search.core.credentials import (
    chain_resolvers,
    encrypted_user_resolver,
    validate_credential,
)
from sec_generative_search.core.exceptions import (
    ProviderAuthError,
    ProviderRateLimitError,
)
from sec_generative_search.core.logging import configure_logging
from sec_generative_search.providers.registry import ProviderSurface

# ---------------------------------------------------------------------------
# Audit-log capture — the package logger has propagate=False so caplog (which
# attaches to root) misses it without this opt-in.
# ---------------------------------------------------------------------------


@pytest.fixture
def audit_caplog(
    caplog: pytest.LogCaptureFixture,
) -> Iterator[pytest.LogCaptureFixture]:
    """Yield a caplog with the package logger's propagate flag flipped on.

    ``configure_logging`` sets ``propagate = False`` on the package
    logger so production handlers (Rich console / RotatingFileHandler)
    are the single sink.  ``caplog`` attaches to root, so without
    flipping propagation here it never sees the audit records.  This
    mirrors the audit-log capture pattern used elsewhere in the test
    suite.

    ``configure_logging()`` is forced first so the flip is not silently
    undone: ``get_logger`` lazily configures logging on first use, and that
    call resets ``propagate = False``.  When the module-level
    ``_logging_configured`` flag is ``False`` at emit time (e.g. after
    ``tests/core/test_logging.py`` resets it in teardown), the lazy reconfigure
    fires *after* this fixture sets ``propagate = True`` and flips it back —
    the record then never reaches caplog.  Configuring up-front makes that lazy
    call an idempotent no-op.
    """
    configure_logging()
    pkg_logger = logging.getLogger("sec_generative_search")
    previous_propagate = pkg_logger.propagate
    pkg_logger.propagate = True
    caplog.set_level(logging.WARNING, logger="sec_generative_search.security.audit")
    try:
        yield caplog
    finally:
        pkg_logger.propagate = previous_propagate


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class _DictStore:
    """The smallest thing that satisfies the ``CredentialStore`` protocol."""

    def __init__(self) -> None:
        self._keys: dict[tuple[str, str], str] = {}

    def get(self, key_id: str, provider: str) -> str | None:
        return self._keys.get((key_id, provider))

    def set(self, key_id: str, provider: str, api_key: str) -> None:
        self._keys[key_id, provider] = api_key


# ---------------------------------------------------------------------------
# Resolver chain
# ---------------------------------------------------------------------------


class TestChainResolvers:
    def test_returns_first_hit(self) -> None:
        chain = chain_resolvers(
            lambda p: "from-A" if p == "openai" else None,
            lambda p: "from-B",  # would always answer if reached
        )
        assert chain("openai") == "from-A"  # A wins
        assert chain("gemini") == "from-B"  # falls through to B

    def test_empty_chain_returns_none(self) -> None:
        chain = chain_resolvers()
        assert chain("openai") is None

    def test_all_none_returns_none(self) -> None:
        chain = chain_resolvers(lambda _p: None, lambda _p: None)
        assert chain("openai") is None

    def test_does_not_skip_after_hit(self) -> None:
        """Once a resolver returns non-None the chain stops.  The next
        resolver MUST NOT be queried — otherwise an admin-env fallback
        would still observe a session-scoped lookup it has no business
        seeing."""
        b_called: list[str] = []

        def b(p: str) -> str | None:
            b_called.append(p)
            return None

        chain = chain_resolvers(lambda _p: "from-A", b)
        chain("openai")
        assert b_called == []


class TestEncryptedUserResolverAdapter:
    def test_resolves_from_store(self) -> None:
        store = _DictStore()
        store.set("user-1", "openai", "sk-1234567890ABCDEF")
        resolver = encrypted_user_resolver(store, "user-1")
        assert resolver("openai") == "sk-1234567890ABCDEF"

    def test_logs_audit_event_on_hit(
        self,
        audit_caplog: pytest.LogCaptureFixture,
    ) -> None:
        store = _DictStore()
        store.set("user-1", "openai", "sk-test-VWXYZ12345")
        resolver = encrypted_user_resolver(store, "user-1")
        audit_caplog.clear()
        resolver("openai")
        messages = [r.getMessage() for r in audit_caplog.records]
        assert any("resolver=encrypted_user" in m for m in messages)


# ---------------------------------------------------------------------------
# validate_credential
# ---------------------------------------------------------------------------


class _StubProvider:
    """Captures the key passed to validate_key and returns a configured verdict."""

    def __init__(self, *, raise_exc: Exception | None = None, ok: bool = True) -> None:
        self._exc = raise_exc
        self._ok = ok

    def validate_key(self) -> bool:
        if self._exc is not None:
            raise self._exc
        return self._ok


class TestValidateCredential:
    def test_returns_true_on_success(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from sec_generative_search.providers.registry import ProviderRegistry

        monkeypatch.setattr(
            ProviderRegistry,
            "validate_key",
            classmethod(lambda cls, name, surface, key, *, model=None: True),
        )
        assert validate_credential("openai", ProviderSurface.LLM, "sk-test-1234567890") is True

    def test_returns_false_on_provider_auth_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # ProviderRegistry.validate_key already collapses ProviderAuthError
        # to False internally, but validate_credential must mirror that
        # behaviour transparently.
        from sec_generative_search.providers.registry import ProviderRegistry

        monkeypatch.setattr(
            ProviderRegistry,
            "validate_key",
            classmethod(lambda cls, name, surface, key, *, model=None: False),
        )
        assert validate_credential("openai", ProviderSurface.LLM, "sk-bad-1234567890") is False

    def test_propagates_non_auth_provider_errors(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A rate-limit error is NOT a verdict on the key.  Reporting it
        as ``False`` would mislead the user into rotating a working key.
        """
        from sec_generative_search.providers.registry import ProviderRegistry

        def _raise(*_args: object, **_kw: object) -> bool:
            raise ProviderRateLimitError(
                "throttled",
                provider="openai",
            )

        monkeypatch.setattr(
            ProviderRegistry,
            "validate_key",
            classmethod(lambda cls, *a, **kw: _raise()),
        )
        with pytest.raises(ProviderRateLimitError):
            validate_credential("openai", ProviderSurface.LLM, "sk-test-1234567890")

    def test_rejects_non_provider_surface(self) -> None:
        with pytest.raises(TypeError, match="ProviderSurface"):
            validate_credential("openai", "llm", "sk-test-1234567890")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Security
# ---------------------------------------------------------------------------


@pytest.mark.security
class TestCredentialSecurity:
    """The raw credential MUST NOT leak through any observable surface."""

    def test_audit_log_never_carries_raw_key_on_resolve(
        self,
        audit_caplog: pytest.LogCaptureFixture,
    ) -> None:
        store = _DictStore()
        store.set("sess-1", "openai", "sk-veryunique-NEEDLE-12345")
        audit_caplog.clear()
        resolver = encrypted_user_resolver(store, "sess-1")
        resolver("openai")
        joined = "\n".join(r.getMessage() for r in audit_caplog.records)
        assert "sk-veryunique-NEEDLE-12345" not in joined
        assert "NEEDLE" not in joined

    def test_validate_credential_audit_does_not_carry_key(
        self,
        audit_caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from sec_generative_search.providers.registry import ProviderRegistry

        monkeypatch.setattr(
            ProviderRegistry,
            "validate_key",
            classmethod(lambda cls, *a, **kw: True),
        )
        audit_caplog.clear()
        validate_credential(
            "openai",
            ProviderSurface.LLM,
            "sk-test-NEEDLE-abcdefghij",
        )
        joined = "\n".join(r.getMessage() for r in audit_caplog.records)
        assert "sk-test-NEEDLE-abcdefghij" not in joined
        assert "NEEDLE" not in joined

    def test_validate_credential_error_audit_records_type_only(
        self,
        audit_caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from sec_generative_search.providers.registry import ProviderRegistry

        def _raise(*_a: object, **_kw: object) -> bool:
            raise ProviderRateLimitError("throttled", provider="openai")

        monkeypatch.setattr(
            ProviderRegistry,
            "validate_key",
            classmethod(lambda cls, *a, **kw: _raise()),
        )
        audit_caplog.clear()
        with pytest.raises(ProviderRateLimitError):
            validate_credential(
                "openai",
                ProviderSurface.LLM,
                "sk-test-NEEDLE-abcdefghij",
            )
        joined = "\n".join(r.getMessage() for r in audit_caplog.records)
        assert "sk-test-NEEDLE-abcdefghij" not in joined
        assert "credential_validate_error" in joined
        assert "ProviderRateLimitError" in joined

    def test_provider_auth_error_class_does_not_carry_key_in_message(
        self,
    ) -> None:
        """Smoke test: building a ProviderAuthError must never embed the
        key. The provider classes already guarantee this; assert it
        from the credential layer's perspective."""
        err = ProviderAuthError("invalid key", provider="openai")
        assert "sk-" not in str(err).lower()
